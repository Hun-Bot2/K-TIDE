import random

from ktide.train.data import oversample, split_rows
from ktide.train.diag import answer_proxy, chrf, group_stats, make_refs, pick_best, table


def rows(n):
    types = ["comparison", "definition", "relation"]
    return [
        {"id": i, "question_type": types[i % 3], "question": f"q{i}", "answer": f"a{i}"}
        for i in range(n)
    ]


def legacy_split(rs, val_ratio, seed):
    """The split build() used before split_rows existed."""
    rng = random.Random(seed)
    rs = rs[:]
    rng.shuffle(rs)
    n_val = max(1, int(len(rs) * val_ratio)) if len(rs) > 20 else 0
    return rs[n_val:], rs[:n_val]


def test_split_rows_matches_previous_split():
    rs = rows(906)
    assert split_rows(rs, 0.05, 42) == legacy_split(rs, 0.05, 42)
    train, val = split_rows(rs, 0.05, 42)
    assert (len(train), len(val)) == (861, 45)


def test_oversample_repeats_only_selected_types():
    train, _ = split_rows(rows(100), 0.05, 42)
    out = oversample(train, ["comparison"], 3)
    n_cmp = sum(r["question_type"] == "comparison" for r in train)
    assert len(out) == len(train) + 2 * n_cmp
    assert sum(r["question_type"] == "definition" for r in out) == sum(
        r["question_type"] == "definition" for r in train
    )
    assert oversample(train, ["comparison"], 1) == train


def test_chrf_bounds():
    assert chrf("같은 문장이다", "같은 문장이다") == 100.0
    assert chrf("가나다", "라마바") == 0.0
    assert 0 < chrf("Attention은 가중합이다", "Attention은 값의 가중합을 계산한다") < 100
    assert chrf("", "참조") == 0.0


def test_group_stats_token_weighted():
    s = group_stats([{"tokens": 10, "nll_sum": 10.0}, {"tokens": 30, "nll_sum": 60.0}])
    assert s["nll_token"] == 1.75  # 70 / 40
    assert s["nll_item"] == 1.5  # (1 + 2) / 2


def test_make_refs_groups():
    qs = [{"question_id": "dev-1", "question": "Q1"}, {"question_id": "gq-1", "question": "Q2"}]
    items = {
        "dev-1": {
            "split": "during_development",
            "question_type": "definition",
            "reference_answer_ko": "A",
        },
        "gq-1": {"split": "gold_qa", "question_type": "comparison", "reference_answer_ko": "B"},
    }
    refs = make_refs(qs, items)
    assert [r["group"] for r in refs] == ["dev", "gold"]


def test_pick_best_uses_dev_and_skips_untrained():
    rs = [
        {"config": "M0", "nll": {"dev": {"nll_token": 0.5}, "gold": {"nll_token": 0.1}}},
        {
            "config": "L1",
            "train_loss_end": 1.3,
            "nll": {"dev": {"nll_token": 1.2}, "gold": {"nll_token": 2.0}},
        },
        {
            "config": "L2",
            "train_loss_end": 0.9,
            "nll": {"dev": {"nll_token": 1.0}, "gold": {"nll_token": 3.0}},
        },
    ]
    assert pick_best(rs) == "L2"
    assert pick_best(rs, candidates=["L1"]) == "L1"
    assert "| L2 |" in table(rs)


def test_answer_proxy_counts_long_answers():
    refs = [{"id": "x", "group": "gold", "answer": "정답"}]
    preds = [{"question_id": "x", "answer": " ".join(["말"] * 41)}]
    out = answer_proxy(preds, refs)
    assert out["gold"]["over_40"] == 1 and out["gold"]["words"] == 41.0


def test_collect_reads_config_folder(tmp_path):
    import json

    from ktide.train.diag import collect, type_table

    d = tmp_path / "L1"
    (d / "train").mkdir(parents=True)
    (d / "run" / "r1").mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps({"name": "L1", "order": 1}))
    (d / "nll.json").write_text(
        json.dumps(
            {
                "groups": {"gold": {"nll_token": 1.0}},
                "question_type": {"gold/comparison": {"nll_token": 1.5}},
            }
        )
    )
    (d / "train" / "train_config.json").write_text(json.dumps({"train_seconds": 10, "n_train": 5}))
    (d / "train" / "train_log.json").write_text(json.dumps([{"loss": 2.0}, {"eval_loss": 1.6}]))
    (d / "run" / "r1" / "predictions.json").write_text(
        json.dumps([{"question_id": "x", "answer": "정답"}])
    )
    row = collect(d, [{"id": "x", "group": "gold", "answer": "정답"}])
    assert row["train_loss_end"] == 2.0 and row["val_loss_curve"] == [1.6]
    assert row["answers"]["gold"]["chrf"] == 100.0
    assert "1.500" in type_table([row], "gold")


def test_split_seed_is_separate_from_training_seed():
    from ktide.train.sft import parse

    base = ["--qa", "x.jsonl", "--variant", "preserved", "--condition", "C", "--out", "o"]
    assert parse(base + ["--seed", "7", "--split-seed", "42"]).split_seed == 42
    assert parse(base + ["--seed", "7"]).split_seed is None  # falls back to --seed
    a, b = split_rows(rows(906), 0.05, 42), split_rows(rows(906), 0.05, 7)
    assert a[1] != b[1]  # a different seed would change the validation rows


def test_export_accepts_full_model_folder():
    import pytest

    from ktide.train.export import main

    with pytest.raises(SystemExit):  # --adapter and --model are exclusive
        main(["--adapter", "a", "--model", "m", "--out", "o"])


def test_extra_rows_skip_validation_sources():
    from ktide.train.data import add_extra

    train, val = split_rows(rows(100), 0.05, 42)
    extra = [
        {"id": "aug-1", "source_qa_id": val[0]["id"], "question": "q", "answer": "a"},
        {"id": "aug-2", "source_qa_id": train[0]["id"], "question": "q", "answer": "a"},
        {"id": "aug-3", "source_qa_id": None, "question": "q", "answer": "a"},
    ]
    out, dropped = add_extra(train, val, extra)
    assert dropped == 1 and len(out) == len(train) + 2
    assert all(r.get("source_qa_id") != val[0]["id"] for r in out)
