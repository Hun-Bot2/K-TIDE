import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from ktide.train.contrast import (
    Group,
    batch_plan,
    branch_sites,
    check_disjoint,
    load_groups,
    make_optimizer,
    objective,
    parse,
    replay_kl,
    save_snapshot,
    sequence_nll,
    sequences,
    stream_fp16,
    token_nll,
    training_loss,
    validate,
)


def sample(k, answer):
    return {
        "input_ids": [1, k, *answer],
        "labels": [-100, -100, *answer],
        "attention_mask": [1] * (2 + len(answer)),
    }


def pair(k):
    a, b = [5, 6, 2], [8, 2]
    return Group(str(k), str(k), [sample(k, a), sample(k + 1, b)], [sample(k, b), sample(k + 1, a)])


def tiny():
    return Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_hidden_layers=1,
            intermediate_size=32,
            max_position_embeddings=32,
            tie_word_embeddings=True,
        )
    )


def test_matching_with_replay():
    groups = [pair(4), Group("u", "u", [sample(9, [2])], []), pair(7)]
    seq, n, ix = sequences(groups, True)
    assert (n, ix) == (5, [0, 1, 3, 4])
    assert sequences(groups, False) == (seq[:n], n, [])
    for i, idx in enumerate(ix):
        assert seq[idx]["input_ids"][:2] == seq[n + i]["input_ids"][:2]
        assert seq[idx]["input_ids"][2:] != seq[n + i]["input_ids"][2:]
    assert batch_plan(groups, 2, 42) == batch_plan(groups, 2, 42)
    with pytest.raises(ValueError, match="family"):
        check_disjoint(groups, [pair(4)])
    with pytest.raises(ValueError, match="prompt"):
        check_disjoint(groups, [pair(8)])


def test_positive_only_and_direction():
    nll = torch.tensor([1.0, 2.0, 3.0, 4.0, 2.0], requires_grad=True)
    total, pos, gaps = objective(nll, 3, [0, 2], 0.1, 0.25)
    assert gaps.tolist() == [3.0, -1.0]
    assert pos.tolist() == [1.0, 2.0, 3.0]
    total.backward()
    assert nll.grad[1] == 1
    assert nll.grad[2] > 1 and nll.grad[4] < 0
    assert objective(nll, 3, [0, 2], 0, 0.25)[0].item() == 6
    with pytest.raises(ValueError):
        objective(nll, 4, [0, 2], 0.1, 0.25)


def test_shift_masks_projection_and_gradient():
    m = tiny()
    rows, n, ix = sequences([pair(3)], True)
    per = sequence_nll(m, rows, 0)
    naive = torch.stack(
        [
            m(input_ids=torch.tensor([r["input_ids"]]), labels=torch.tensor([r["labels"]])).loss
            for r in rows
        ]
    )
    torch.testing.assert_close(per, naive)
    loss = objective(per, n, ix, 0.1, 0.25)[0]
    loss.backward()
    assert torch.isfinite(m.model.embed_tokens.weight.grad).all()
    assert m.model.layers[0].mlp.down_proj.weight.grad.norm() > 0
    args = SimpleNamespace(device="cpu", temperature=0.25)
    d = validate(m, [pair(3), pair(5)], args, 0)
    assert d["ranking_n"] == 4 and d["families"] == 2


def test_branch_indices_ignore_prompt_and_singletons():
    short = sample(4, [5, 6, 2])
    long = sample(7, [5, 6, 9, 2])
    for k, val in (("input_ids", 12), ("attention_mask", 1), ("labels", -100)):
        long[k].insert(1, val)
    g = Group("a", "a", [short, long], [sample(4, [5, 6, 9, 2]), sample(7, [5, 6, 2])])
    single = Group("b", "b", [sample(3, [9, 2])], [])
    assert branch_sites([single, g, single, pair(7)]) == {1: 2, 2: 2, 4: 0, 5: 0}
    g.positives[1] = sample(9, [5, 6, 2])
    with pytest.raises(ValueError, match="no differing"):
        branch_sites([g])


@pytest.mark.parametrize("weight", [0, 0.1])
@pytest.mark.parametrize("fraction", [0, 0.15])
def test_branch_loss_and_gradient_keep_pair_weight(weight, fraction):
    m = tiny().eval()
    group = [pair(3), Group("b", "b", [sample(9, [6, 2])], [])]
    rows, n, ix = sequences(group, weight > 0)
    parts = token_nll(m, rows, 0)
    normal = torch.stack([v.mean() for v in parts])
    base, expected_nll, expected_gaps = objective(normal, n, ix, weight, 0.25)
    target = (
        base
        - normal[:2].sum()
        + sum((1 - fraction) * v.mean() + fraction * v[0] for v in parts[:2])
    )
    actual, pos, gaps, tokens, count = training_loss(m, group, 0, weight, 0.25, fraction)
    assert count == (2 if fraction else 0)
    assert tokens == sum(len(r["labels"]) for r in rows)
    torch.testing.assert_close(actual, target)
    torch.testing.assert_close(pos, expected_nll)
    torch.testing.assert_close(gaps, expected_gaps)
    param = m.get_input_embeddings().weight
    torch.testing.assert_close(
        torch.autograd.grad(actual, param)[0], torch.autograd.grad(target, param)[0]
    )


def test_prevent_unverified_swap_and_heldout_training(tmp_path):
    p = tmp_path / "q.jsonl"
    row = {
        "id": "a",
        "family": "f",
        "split": "train",
        "questions": ["a", "b"],
        "answers": ["c", "d"],
    }
    p.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="swap"):
        load_groups(p, None, "", 12, training=True)
    p.write_text(json.dumps(row | {"swap_valid": True, "split": "dev"}))
    with pytest.raises(ValueError, match="non-train"):
        load_groups(p, None, "", 12, training=True)


def test_answer_length_contract_and_replay_tag(tmp_path, monkeypatch):
    monkeypatch.setattr("ktide.train.contrast.encode", lambda *a: sample(3, [2]))
    p = tmp_path / "examples.jsonl"
    row = dict(id="i", family="j", questions=["x"], split="train", replay=True)
    p.write_text(json.dumps(dict(row, answers=["One. Two. Three."])))
    assert load_groups(p, None, "", 80, training=True)[0].replay
    p.write_text(json.dumps(dict(row, answers=[" ".join(["w"] * 40)])))
    assert load_groups(p, None, "", 80, training=True)
    p.write_text(json.dumps(dict(row, answers=[" ".join(["w"] * 41)])))
    with pytest.raises(ValueError, match="answer contract"):
        load_groups(p, None, "", 80, training=True)
    for flag, split in (("false", "train"), (True, "dev")):
        p.write_text(json.dumps(dict(row, answers=["a"], replay=flag, split=split)))
        with pytest.raises(ValueError, match="replay"):
            load_groups(p, None, "", 80, training=split == "train")


def test_kl_masks_teacher_error_and_normalizes_each_answer():
    ref = torch.tensor([[3.0, 1.0], [2.0, 0.0], [0.0, 2.0]], requires_grad=True)
    new = torch.zeros_like(ref, requires_grad=True)
    loss, kept = replay_kl(new, ref, torch.tensor([0, 1, 1]), [2, 1])
    p = ref.detach().softmax(-1)
    pieces = (p * (p.log() - new.detach().log_softmax(-1))).sum(-1)
    assert kept == 2
    torch.testing.assert_close(loss, pieces[0] / 2 + pieces[2])
    loss.backward()
    assert ref.grad is None
    torch.testing.assert_close(new.grad[1], torch.zeros(2))
    torch.testing.assert_close(new.grad[0], (0.5 - p[0]) / 2)
    torch.testing.assert_close(new.grad[2], 0.5 - p[2])


def test_replay_only_looks_at_flagged_positives(monkeypatch):
    calls = []

    class Toggle:
        active = True

        @contextmanager
        def disable_adapter(self):
            self.active = False
            try:
                yield
            finally:
                self.active = True

    adapter = Toggle()
    logits = torch.zeros((16, 16), requires_grad=True)

    def project(core, rows, _):
        idx = [[i for i in r["labels"] if i >= 0] for r in rows]
        targets = torch.tensor(sum(idx, []))
        calls.append((adapter.active, torch.is_grad_enabled(), len(rows)))
        base = torch.nn.functional.one_hot(targets, 16).float()
        return (logits[: len(targets)] if adapter.active else base), targets, list(map(len, idx))

    monkeypatch.setattr("ktide.train.contrast.assistant_logits", project)
    entries = [pair(4), Group("keep", "keep", [sample(8, [3, 2])], [], True)]
    stats = []
    new, *rest = training_loss(
        None, entries, 0, 0.1, 0.25, 0.15, adapter=adapter, replay_weight=0.8, replay_stats=stats
    )
    assert calls == [(False, False, 1), (True, True, 5)] and adapter.active
    assert stats[0][:3] == (1, 2, 2) and stats[0][3] > 0
    old, *_ = training_loss(None, entries, 0, 0.1, 0.25, 0.15)
    torch.testing.assert_close(new, old + 0.8 * stats[0][3])
    diff = torch.autograd.grad(new - old, logits)[0]
    assert diff[5:7].norm() > 0
    assert diff[:5].norm() == diff[7:].norm() == 0


@pytest.mark.parametrize("method", ["adamw", "adafactor"])
def test_absolute_learning_rate_and_factored_state(method):
    w = torch.nn.Parameter(torch.ones(30, 6))
    opt = make_optimizer([w], 0.01, method)
    w.sum().backward()
    opt.step()
    assert torch.isfinite(w).all()
    assert 0.98 < w.min().item() < 0.995
    if method == "adafactor":
        state = opt.state[w]
        assert state["exp_avg_sq_row"].shape == (30,)
        assert state["exp_avg_sq_col"].shape == (6,)
        assert "exp_avg" not in state and "exp_avg_sq" not in state
    with pytest.raises(ValueError, match="unsupported"):
        make_optimizer([w], 0.1, "unknown")


def test_full_snapshot_preserves_model_and_config(tmp_path):
    from safetensors.torch import load_file

    from ktide.train.export import COPY_FROM_BASE

    m = tiny()
    m.config.tie_word_embeddings = True
    m.tie_weights()
    for filename in ("config.json", *COPY_FROM_BASE):
        (tmp_path / filename).write_bytes(filename.encode())
    config = {"seed": 412}
    out = tmp_path / "step_1"
    save_snapshot(out, m, SimpleNamespace(method="full", init=tmp_path), config)
    weights = load_file(out / "model" / "model.safetensors")
    assert set(weights) == set(m.state_dict()) - {"lm_head.weight"}
    for name, value in weights.items():
        assert value.dtype == torch.float16
        assert m.state_dict()[name].dtype == torch.float32
        torch.testing.assert_close(value, m.state_dict()[name].half())
    assert json.loads((out / "train_config.json").read_text()) == config
    for filename in ("config.json", *COPY_FROM_BASE):
        assert (out / "model" / filename).read_bytes() == filename.encode()
    with pytest.raises(FileExistsError):
        save_snapshot(out, m, SimpleNamespace(method="full", init=tmp_path), config)


def test_stream_fp16_matches_reference_writer(tmp_path):
    from safetensors.torch import load_file, save_file

    before = {"w": torch.randn(5, 7), "bias": torch.randn(2), "scale": torch.tensor(0.125)}
    expected = {k: v.half() for k, v in before.items()}
    ref, written = tmp_path / "ref.safetensors", tmp_path / "model.safetensors"
    save_file(expected, ref, metadata={"format": "pt"})
    stream_fp16(before, written, chunk_elements=3)
    assert ref.read_bytes() == written.read_bytes()
    result = load_file(written)
    for key, value in before.items():
        assert value.dtype == torch.float32
        assert torch.equal(result[key], expected[key])
    with pytest.raises(FileExistsError):
        stream_fp16(before, written)


@pytest.mark.parametrize("invalid", [float("nan"), 1e8, float("-inf")])
def test_reject_nonfinite_snapshot(tmp_path, invalid):
    path = tmp_path / "bad.safetensors"
    with pytest.raises(ValueError, match="non-finite FP16"):
        stream_fp16({"w": torch.tensor([1.0, invalid])}, path)
    assert not path.exists()


def test_reject_untied_weights_even_if_config_says_tied(tmp_path):
    m = tiny()
    m.lm_head.weight = torch.nn.Parameter(m.lm_head.weight.detach().clone())
    with pytest.raises(ValueError, match="tied embeddings"):
        save_snapshot(tmp_path / "step", m, SimpleNamespace(method="full", init=tmp_path), {})


@pytest.mark.parametrize(
    "invalid",
    [
        ["--lr", "nan"],
        ["--weight", "inf"],
        ["--temperature", "0"],
        ["--branch-weight", "nan"],
        ["--branch-weight", "-0.1"],
        ["--branch-weight", "1"],
        ["--replay-weight", "nan"],
        ["--replay-weight", "-1"],
        ["--replay-weight", "1"],
    ],
)
def test_invalid_schedule_fails_before_model_load(invalid):
    cmd = "--init x --train x --dev x --out x --method full --device cpu --lr 0.01".split()
    with pytest.raises(SystemExit):
        parse(cmd + invalid)
