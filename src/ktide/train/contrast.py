"""Assistant-only SFT with optional conditional answer ranking on verified answer swaps.

Each JSONL record is one independent QA or a pair of mutually exclusive QAs.
Both directions are always scored together. No special tokens or inference changes.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ktide.train.data import IGNORE, Collator, encode
from ktide.train.export import COPY_FROM_BASE, sha256

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


@dataclass
class Group:
    uid: str
    family: str
    positives: list[dict]
    negatives: list[dict]
    replay: bool = False


def load_groups(path, tokenizer, prompt, max_len, *, training):
    groups = []
    seen = set()
    for line in Path(path).read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        uid, family = r["id"], r["family"]
        if not uid or uid in seen or not family:
            raise ValueError(f"missing family or duplicate group {uid}")
        seen.add(uid)
        questions, answers = r["questions"], r["answers"]
        if not (
            isinstance(questions, list)
            and isinstance(answers, list)
            and len(questions) == len(answers) in (1, 2)
        ):
            raise ValueError(f"expected one or two aligned QA pairs in {uid}")
        if len(answers) == 2 and r.get("swap_valid") is not True:
            raise ValueError(f"missing answer swap verification for {uid}")
        if training and r.get("split") != "train":
            raise ValueError(f"non-train record {uid}")
        if not training and r.get("split") != "dev":
            raise ValueError(f"non-dev record {uid}")
        for texts in (questions, answers):
            if any(not s.strip() or "<|" in s for s in texts):
                raise ValueError(f"empty or special token in {uid}")
            if len({s.strip() for s in texts}) != len(texts):
                raise ValueError(f"duplicate text in pair {uid}")
        replay = r.get("replay", False)
        if type(replay) is not bool or (replay and not training):
            raise ValueError(f"invalid replay label in {uid}")
        for a in answers:
            if len(a.split()) > 40:
                raise ValueError(f"target outside answer contract in {uid}")

        def pack(targets, qs=questions):
            return [
                encode(tokenizer, prompt, q, a, max_len) for q, a in zip(qs, targets, strict=True)
            ]

        groups.append(
            Group(
                uid, family, pack(answers), pack(answers[::-1]) if len(answers) == 2 else [], replay
            )
        )
    if not groups:
        raise ValueError(f"no data in {path}")
    return groups


def check_disjoint(train, dev):
    if {g.family for g in train} & {g.family for g in dev}:
        raise ValueError("shared development family")

    def prompts(groups):
        return {
            tuple(t for t, y in zip(row["input_ids"], row["labels"], strict=True) if y == IGNORE)
            for g in groups
            for row in g.positives
        }

    if prompts(train) & prompts(dev):
        raise ValueError("shared development prompt")


def batch_plan(groups, batch, seed):
    # Batch by length, keep a group's two directions together. Same order with lambda=0.
    if batch < 1:
        raise ValueError("batch must be positive")
    rng = random.Random(seed)
    ordered = list(groups)
    rng.shuffle(ordered)
    result = []
    for i in range(0, len(ordered), 32 * batch):
        block = ordered[i : i + 32 * batch]
        block.sort(key=lambda g: max(len(r["labels"]) for r in g.positives + g.negatives))
        result.extend(block[j : j + batch] for j in range(0, len(block), batch))
    rng.shuffle(result)
    return result


def sequences(batch, rank):
    pos = [row for g in batch for row in g.positives]
    indices = []
    neg = []
    for i, g in enumerate(batch):
        if rank and g.negatives:
            # i counts the preceding groups. Every preceding pair added one extra positive.
            offset = i + len(neg) // 2
            indices.extend((offset, offset + 1))
            neg.extend(g.negatives)
    return pos + neg, len(pos), indices


def assistant_logits(core, rows, pad_id):
    """Project only the positions predicting assistant tokens, including end tokens."""
    batch = Collator(pad_id)(rows)
    labels = batch.pop("labels")[:, 1:]
    counts = (labels != IGNORE).sum(1).tolist()
    if min(counts) < 1:
        raise ValueError("empty assistant span")
    flat = labels.reshape(-1)
    positions = torch.where(flat != IGNORE)[0]
    device = core.get_input_embeddings().weight.device
    hidden = core.model(
        **{k: v.to(device) for k, v in batch.items()}, use_cache=False
    ).last_hidden_state
    selected = hidden[:, :-1].reshape(-1, hidden.size(-1)).index_select(0, positions.to(device))
    targets = flat.index_select(0, positions).to(device)
    logits = core.get_output_embeddings()(selected)
    return logits, targets, counts


def token_nll(core, rows, pad_id):
    """Return loss vectors for the assistant spans, including their end tokens."""
    logits, targets, counts = assistant_logits(core, rows, pad_id)
    nll = F.cross_entropy(logits.float(), targets, reduction="none")
    return nll.split(counts)


def sequence_nll(core, rows, pad_id):
    """One mean NLL per answer. Used for unweighted evaluation and ranking."""
    return torch.stack([t.mean() for t in token_nll(core, rows, pad_id)])


def branch_sites(groups):
    """Find the first differing target token in each verified pair, ignoring prompts.

    Indices are relative to the positive rows from sequences(), then to each answer.
    The common prefix is teacher-forced in both examples. An end token can be the
    first difference when one text is a prefix of the other.
    """
    sites = {}
    start = 0
    for group in groups:
        if group.negatives:
            a, b = ([t for t in row["labels"] if t != IGNORE] for row in group.positives)
            index = next((j for j, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
            if index is None:
                raise ValueError(f"no differing answer token in {group.uid}")
            sites[start] = sites[start + 1] = index
        start += len(group.positives)
    return sites


def replay_kl(student, teacher, targets, counts):
    """Sum per-answer mean KL(base || student) where the base predicts the label.

    Each response has its original token count in the denominator. A teacher error
    contributes zero KL at that position, while supervised CE is always retained.
    """
    if student.shape != teacher.shape or len(targets) != len(student):
        raise ValueError("unaligned replay logits")
    with torch.no_grad():
        agreed = teacher.argmax(-1).eq(targets)
        log_p = F.log_softmax(teacher.float(), dim=-1)
    log_q = F.log_softmax(student.float(), dim=-1)
    per_token = F.kl_div(log_q, log_p, reduction="none", log_target=True).sum(-1)
    pieces = (per_token * agreed).split(counts)
    return torch.stack([x.mean() for x in pieces]).sum(), agreed.sum().item()


def training_loss(
    core,
    batch,
    pad_id,
    weight,
    temperature,
    branch_weight,
    *,
    adapter=None,
    replay_weight=0.0,
    replay_stats=None,
):
    """Keep the per-response loss mass fixed when emphasizing one decision token.

    Report the raw NLL and ranking gaps separately from the optimized loss.
    """
    rows, n, ix = sequences(batch, weight > 0)
    mask = [g.replay for g in batch for _ in g.positives]
    anchor_rows = [row for row, use in zip(rows[:n], mask, strict=True) if use]
    penalty = 0.0
    if replay_weight and anchor_rows:
        # Compute the frozen distribution before the trainable pass. Re-enable
        # adapters before gradient checkpointing can recompute any activations.
        with torch.no_grad(), adapter.disable_adapter():
            teacher, labels, sizes = assistant_logits(core, anchor_rows, pad_id)
        logits, targets, counts = assistant_logits(core, rows, pad_id)
        pieces = F.cross_entropy(logits.float(), targets, reduction="none").split(counts)
        select = [j for j, use in enumerate(mask) if use]
        blocks = logits.split(counts)
        if [counts[j] for j in select] != sizes:
            raise RuntimeError("replay mask misalignment")
        kl, correct = replay_kl(torch.cat([blocks[j] for j in select]), teacher, labels, sizes)
        penalty = replay_weight * kl
        if replay_stats is not None:
            replay_stats.append((len(sizes), sum(sizes), correct, kl.detach().item()))
    else:
        pieces = token_nll(core, rows, pad_id)
    nll = torch.stack([t.mean() for t in pieces])
    loss, pos, gaps = objective(nll, n, ix, weight, temperature)
    sites = branch_sites(batch) if branch_weight else {}
    if sites:
        delta = torch.stack([pieces[i][j] - nll[i] for i, j in sites.items()])
        loss = loss + branch_weight * delta.sum()
    return loss + penalty, pos, gaps, sum(len(r["labels"]) for r in rows), len(sites)


def objective(nll, n_pos, indices, weight, temperature):
    """Sum over positive responses. Divide by positive count across a whole optimizer step."""
    if temperature <= 0 or weight < 0 or len(nll) != n_pos + len(indices) or n_pos <= 0:
        raise ValueError("invalid ranking inputs")
    positive = nll[:n_pos]
    if indices:
        aligned = positive.index_select(0, torch.tensor(indices, device=nll.device))
        gaps = nll[n_pos:] - aligned
        ranking = F.softplus(-gaps / temperature).sum()
    else:
        gaps = nll.new_empty(0)
        ranking = nll.new_zeros(())
    return positive.sum() + weight * ranking, positive.detach(), gaps.detach()


def autocast(device):
    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def make_optimizer(params, lr, name):
    """Use the same absolute learning-rate schedule with either optimizer."""
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)
    if name == "adafactor":
        from transformers.optimization import Adafactor

        return Adafactor(
            params,
            lr=lr,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
            beta1=None,
            clip_threshold=1.0,
            weight_decay=0.01,
        )
    raise ValueError(f"unsupported optimizer: {name}")


@torch.inference_mode()
def validate(model, groups, args, pad_id):
    model.eval()
    rows = []
    for g in groups:
        seq, n, ix = sequences([g], True)
        with autocast(args.device):
            nll = sequence_nll(model, seq, pad_id)
            _, correct, gaps = objective(nll, n, ix, 0.0, args.temperature)
        if not torch.isfinite(nll).all().item():
            raise ValueError("nonfinite validation loss")
        rows.append(
            {
                "id": g.uid,
                "family": g.family,
                "positive_nll": correct.tolist(),
                "gaps": gaps.tolist(),
            }
        )
    ns = [n for r in rows for n in r["positive_nll"]]
    gs = [g for r in rows for g in r["gaps"]]
    fam = sorted({r["family"] for r in rows if r["gaps"]})
    return {
        "nll": sum(ns) / len(ns),
        "n": len(ns),
        "preferred": sum(g > 0 for g in gs),
        "ranking_n": len(gs),
        "all_preferred": sum(
            all(g > 0 for r in rows if r["family"] == f for g in r["gaps"]) for f in fam
        ),
        "families": len(fam),
        "details": rows,
    }


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ("init", "train", "dev", "out"):
        ap.add_argument("--" + field, type=Path, required=True)
    ap.add_argument("--prompt-file", type=Path, help="single unchanged system prompt, UTF-8")
    ap.add_argument("--device", choices=["cpu", "mps", "cuda"], required=True)
    ap.add_argument("--method", choices=["lora", "full"], required=True)
    ap.add_argument("--optimizer", choices=["adamw", "adafactor"], default="adamw")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--weight", type=float, default=0.1)
    ap.add_argument(
        "--replay-weight",
        type=float,
        default=0.0,
        help="KL weight for replay rows under a frozen LoRA base",
    )
    ap.add_argument(
        "--branch-weight",
        type=float,
        default=0.0,
        help="fraction of paired response loss assigned to its first differing target token",
    )
    ap.add_argument("--temperature", type=float, default=0.25)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1, help="groups per forward")
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, help="short pilot cap")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--save-each", action="store_true")
    ap.add_argument("--skip-start-dev", action="store_true")
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args(argv)
    if (
        min(args.batch, args.epochs, args.accum, args.lr, args.temperature, args.rank) <= 0
        or args.weight < 0
        or not math.isfinite(args.replay_weight)
        or args.replay_weight < 0
        or (args.replay_weight and args.method != "lora")
        or not 0 <= args.branch_weight < 1
        or not all(math.isfinite(v) for v in (args.lr, args.weight, args.temperature))
    ):
        ap.error("invalid training hyperparameter")
    if args.max_steps is not None and args.max_steps <= 0:
        ap.error("invalid max steps")
    return args


def stream_fp16(tensors, path, *, chunk_elements=1 << 22):
    """Write a single safetensors file without holding two full CPU copies in memory.

    The FP16 byte offsets follow the safetensors specification. Validate the new file
    with its reference reader before giving it the final filename. Never cast live weights.
    """
    import numpy as np
    from safetensors import safe_open

    if sys.byteorder != "little" or chunk_elements < 1 or not tensors:
        raise ValueError("expected little-endian tensors and a positive chunk size")
    if path.exists():
        raise FileExistsError(path)
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for key in sorted(tensors):
        v = tensors[key]
        if key == "__metadata__" or not v.is_floating_point() or not v.is_contiguous():
            raise ValueError(f"unsupported tensor: {key}")
        end = offset + 2 * v.numel()
        header[key] = {"dtype": "F16", "shape": list(v.shape), "data_offsets": [offset, end]}
        offset = end
    buf = json.dumps(header, separators=(",", ":")).encode("utf-8")
    buf += b" " * (-len(buf) % 8)
    pending = path.with_suffix(".incomplete")
    with pending.open("xb") as fh:
        fh.write(struct.pack("<Q", len(buf)))
        fh.write(buf)
        for key in sorted(tensors):
            flat = tensors[key].detach().view(-1)
            for block in flat.split(chunk_elements):
                arr = block.to("cpu", dtype=torch.float16).numpy()
                if not np.isfinite(arr).all():
                    raise ValueError(f"non-finite FP16 weights in {key}")
                fh.write(memoryview(arr).cast("B"))
    with safe_open(pending, framework="pt", device="cpu") as data:
        if set(tensors) != set(data.keys()) or data.metadata() != header["__metadata__"]:
            raise ValueError("checkpoint header mismatch")
        for k in tensors:
            if data.get_slice(k).get_shape() != header[k]["shape"]:
                raise ValueError(f"checkpoint shape mismatch for {k}")
    pending.rename(path)


def save_snapshot(path, model, args, config):
    path.mkdir(parents=True, exist_ok=False)
    if args.method == "lora":
        model.save_pretrained(
            path / "adapter", safe_serialization=True, save_embedding_layers=False
        )
    else:
        import shutil

        dest = path / "model"
        dest.mkdir()
        if (
            not model.config.tie_word_embeddings
            or model.get_input_embeddings().weight is not model.get_output_embeddings().weight
        ):
            raise ValueError("expected Qwen tied embeddings")
        if model.get_input_embeddings().weight.device.type == "mps":
            torch.mps.empty_cache()
        tensors = {k: v for k, v in model.state_dict().items() if k != "lm_head.weight"}
        stream_fp16(tensors, dest / "model.safetensors")

        for f in ("config.json", *COPY_FROM_BASE):
            shutil.copyfile(args.init / f, dest / f)
    (path / "train_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")


def main(argv=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    from ktide.professor import load_professor_notebook

    args = parse(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    begin = time.monotonic()
    set_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("use a GPU with native BF16")
    prompt = (
        args.prompt_file.read_text(encoding="utf8")
        if args.prompt_file
        else load_professor_notebook().system_prompt
    )
    tok = AutoTokenizer.from_pretrained(args.init, local_files_only=True, trust_remote_code=False)
    train, dev = [
        load_groups(p, tok, prompt, args.max_len, training=flag)
        for p, flag in [(args.train, True), (args.dev, False)]
    ]
    check_disjoint(train, dev)
    if args.branch_weight and not branch_sites(train):
        raise ValueError("branch weighting requires at least one verified pair")
    if args.replay_weight and not any(g.replay for g in train):
        raise ValueError("replay regularization requires marked training examples")
    steps_epoch = math.ceil(math.ceil(len(train) / args.batch) / args.accum)
    steps = min(steps_epoch * args.epochs, args.max_steps or steps_epoch * args.epochs)
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    cfg.update(
        base=BASE,
        revision=REVISION,
        init_model=str(args.init.resolve()),
        steps=steps,
        train_groups=len(train),
        dev_groups=len(dev),
        train_pairs=sum(bool(g.negatives) for g in train),
        replay_answers=sum(len(g.positives) for g in train if g.replay),
        prompt_sha=hashlib.sha256(prompt.encode()).hexdigest(),
        train_sha=sha256(args.train),
        dev_sha=sha256(args.dev),
        weights_sha=sha256(args.init / "model.safetensors"),
        script_sha=sha256(Path(__file__)),
        torch_version=str(torch.__version__),
        device_name=torch.cuda.get_device_name() if args.device == "cuda" else args.device,
    )
    (args.out / "plan.json").write_text(json.dumps(cfg, indent=2) + "\n")
    log = args.out / "events.jsonl"

    def report(**data):
        data["elapsed"] = round(time.monotonic() - begin, 2)
        with log.open("a", encoding="utf8") as f:
            f.write(json.dumps(data, allow_nan=False) + "\n")
        print(json.dumps(data), flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.init,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.float16 if args.device == "mps" and args.method == "lora" else torch.float32,
        use_safetensors=True,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    if args.method == "lora":
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                r=args.rank,
                lora_alpha=args.rank * 2,
                lora_dropout=0,
                target_modules="all-linear",
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    model.to(args.device)
    core = model.get_base_model() if args.method == "lora" else model
    if args.grad_ckpt:
        core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    if not all(p.dtype == torch.float32 for p in params):
        raise RuntimeError("trainable parameters require FP32")
    report(
        stage="loaded",
        groups=len(train),
        pairs=cfg["train_pairs"],
        steps=steps,
        trainable=sum(p.numel() for p in params),
    )

    def evaluate(step):
        record = validate(core, dev, args, tok.pad_token_id)
        (args.out / f"dev_{step}.json").write_text(json.dumps(record, indent=1) + "\n")
        record.pop("details")
        report(stage="dev", step=step, **record)

    if not args.skip_start_dev or args.validate_only:
        evaluate(0)
    if args.validate_only:
        return
    opt = make_optimizer(params, args.lr, args.optimizer)
    step = 0
    warmup = max(1, int(steps * 0.06))
    for epoch in range(args.epochs):
        model.train()
        batches = batch_plan(train, args.batch, args.seed + epoch)
        for start in range(0, len(batches), args.accum):
            pack = batches[start : start + args.accum]
            count = sum(len(g.positives) for b in pack for g in b)
            lr = (
                args.lr
                * min(1, (step + 1) / warmup)
                * (0.1 + 0.9 * min(1, (steps - step) / max(1, steps * 0.4)))
            )
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad(set_to_none=True)
            stats = []
            n_tokens = 0
            n_sites = 0
            replay_stats = []
            for batch in pack:
                with autocast(args.device):
                    loss, pos, gaps, tokens, sites = training_loss(
                        core,
                        batch,
                        tok.pad_token_id,
                        args.weight,
                        args.temperature,
                        args.branch_weight,
                        adapter=model,
                        replay_weight=args.replay_weight,
                        replay_stats=replay_stats,
                    )
                n_tokens += tokens
                n_sites += sites
                (loss / count).backward()
                stats.append(
                    torch.stack(
                        (
                            loss.detach(),
                            pos.sum(),
                            (gaps > 0).sum().float(),
                            gaps.new_tensor(len(gaps)),
                        )
                    )
                )
            norm = torch.nn.utils.clip_grad_norm_(
                params, 1.0, error_if_nonfinite=True, foreach=False
            )
            loss_value, nll_sum, wins, total = torch.stack(stats).sum(0).tolist()
            if not math.isfinite(loss_value):
                raise ValueError("nonfinite loss")
            opt.step()
            step += 1
            ram = dict(
                replay_answers=sum(x[0] for x in replay_stats),
                replay_tokens=sum(x[1] for x in replay_stats),
                replay_agreed=sum(x[2] for x in replay_stats),
                replay_kl_sum=sum(x[3] for x in replay_stats),
            )
            if args.device == "mps":
                ram.update(
                    mps_allocated_bytes=torch.mps.current_allocated_memory(),
                    mps_driver_bytes=torch.mps.driver_allocated_memory(),
                )
            elif args.device == "cuda":
                ram.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated())
            report(
                stage="train",
                step=step,
                epoch=epoch + 1,
                loss=loss_value / count,
                nll=nll_sum / count,
                correct_rank=int(wins),
                comparisons=int(total),
                branch_sites=n_sites,
                grad_norm=norm.item(),
                lr=lr,
                tokens=n_tokens,
                positives=count,
                **ram,
            )
            if step >= steps:
                break
        opt.zero_grad(set_to_none=True)
        if args.save_each or step == steps:
            save_snapshot(args.out / f"step_{step}", model, args, cfg | {"completed_steps": step})
        evaluate(step)
        if step >= steps:
            break
    report(stage="done", completed=step)


if __name__ == "__main__":
    main()
