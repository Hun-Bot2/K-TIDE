"""Judge-free diagnostics: did training move the model's knowledge, or only its answer style?

Subcommands:
  refs    (local) reference answers for the Dev + Gold questions -> a private JSON for the bundle
  nll     (GPU) teacher-forced NLL of reference answers under a model, by group:
          train / val (the training split the run used) and dev / gold (evaluation references)
  report  (any) one table over config folders: NLL by group, chrF proxy of generated answers,
          answer length, training loss; picks the best config by Dev reference NLL

NLL is computed on the answer tokens and the closing <|im_end|> only, with the same chat format,
system prompt and masking as training (ktide.train.data.encode). Lower = the model finds the
reference answer more likely. It reflects style as well as content, so a style change (e.g. longer
training answers) shifts it too; compare configs trained on the same answer style.

chrF is a character n-gram F-score between a generated answer and the reference. It is a cheap
proxy, not a correctness judgment; use the Judge for final numbers.

Usage:
    uv run python -m ktide.train.diag refs --out data_private/research/diag_v1/eval_refs.json
    python -m ktide.train.diag nll --model-dir <dir> --qa <qa.jsonl> --refs <refs.json> --out nll.json
    python -m ktide.train.diag report --root <dir with one folder per config> --refs <refs.json>
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

DEV_GOLD_QUESTIONS = "data_private/evalset/eval_v1_dev_plus_gold_questions.json"
GROUPS = ("train", "val", "dev", "gold")


# ---------- references ----------


def make_refs(questions: list[dict], items: dict) -> list[dict]:
    out = []
    for q in questions:
        item = items[q["question_id"]]
        out.append(
            {
                "id": q["question_id"],
                "group": "gold" if item.get("split") == "gold_qa" else "dev",
                "question_type": item.get("question_type"),
                "question": q["question"],
                "answer": item["reference_answer_ko"],
            }
        )
    missing = [r["id"] for r in out if not (r["answer"] or "").strip()]
    if missing:
        raise ValueError(f"no reference answer for {missing[:5]} ({len(missing)})")
    return out


# ---------- NLL ----------


def group_stats(rows: list[dict]) -> dict:
    """Token-weighted mean NLL (= loss over all answer tokens) and the per-item mean."""
    if not rows:
        return {"n": 0}
    tokens = sum(r["tokens"] for r in rows)
    total = sum(r["nll_sum"] for r in rows)
    return {
        "n": len(rows),
        "tokens": tokens,
        "nll_token": round(total / tokens, 4),
        "nll_item": round(sum(r["nll_sum"] / r["tokens"] for r in rows) / len(rows), 4),
    }


def summarize_nll(items: list[dict]) -> dict:
    by_group = defaultdict(list)
    by_type = defaultdict(list)
    for r in items:
        by_group[r["group"]].append(r)
        if r["group"] in ("dev", "gold"):
            by_type[f"{r['group']}/{r.get('question_type')}"].append(r)
    return {
        "groups": {g: group_stats(by_group[g]) for g in GROUPS if by_group[g]},
        "question_type": {k: group_stats(v) for k, v in sorted(by_type.items())},
    }


def score_nll(model, tok, system_prompt: str, rows: list[dict], batch: int = 16) -> list[dict]:
    import torch

    from ktide.train.data import IGNORE, Collator, encode

    collate = Collator(tok.pad_token_id)
    enc = [encode(tok, system_prompt, r["question"], r["answer"], 4096) for r in rows]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]["input_ids"]))
    out = [None] * len(enc)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(order), batch):
            idx = order[start : start + batch]
            b = {k: v.to(model.device) for k, v in collate([enc[i] for i in idx]).items()}
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            logits = logits[:, :-1].float()
            labels = b["labels"][:, 1:]
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=IGNORE,
                reduction="none",
            ).view(labels.shape)
            mask = labels != IGNORE
            for j, i in enumerate(idx):
                out[i] = {
                    "tokens": int(mask[j].sum()),
                    "nll_sum": round(float(loss[j][mask[j]].sum()), 4),
                }
    return [
        {
            "id": r.get("id"),
            "group": r["group"],
            "question_type": r.get("question_type"),
            **o,
        }
        for r, o in zip(rows, out, strict=True)
    ]


def cmd_nll(args) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ktide.professor import load_professor_notebook
    from ktide.train.data import load_qa, split_rows

    rows = []
    if args.qa:
        train, val = split_rows(load_qa(args.qa, args.variant), args.val_ratio, args.seed)
        rows += [r | {"group": "train"} for r in train] + [r | {"group": "val"} for r in val]
    rows += json.loads(args.refs.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}
    )
    system_prompt = load_professor_notebook().research_system_prompt
    items = score_nll(model, tok, system_prompt, rows, args.batch)
    result = {
        "model_dir": str(args.model_dir),
        "qa": [str(p) for p in args.qa or []],
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "dtype": "float16",
        **summarize_nll(items),
        "items": items,
    }
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result["groups"], ensure_ascii=False))


# ---------- chrF proxy ----------


def _ngrams(text: str, n: int) -> Counter:
    s = "".join(text.split())
    return Counter(s[i : i + n] for i in range(len(s) - n + 1))


def chrf(hyp: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    """Character n-gram F-score (whitespace removed), averaged over n = 1..max_n, in [0, 100]."""
    precisions, recalls = [], []
    for n in range(1, max_n + 1):
        h, r = _ngrams(hyp, n), _ngrams(ref, n)
        if not h or not r:
            continue
        match = sum((h & r).values())
        precisions.append(match / sum(h.values()))
        recalls.append(match / sum(r.values()))
    if not precisions:
        return 0.0
    p, r = sum(precisions) / len(precisions), sum(recalls) / len(recalls)
    if p + r == 0:
        return 0.0
    return round(100 * (1 + beta**2) * p * r / (beta**2 * p + r), 2)


def answer_proxy(predictions: list[dict], refs: list[dict]) -> dict:
    by_id = {r["id"]: r for r in refs}
    groups = defaultdict(list)
    for p in predictions:
        ref = by_id.get(p["question_id"])
        if ref is None:
            continue
        groups[ref["group"]].append((chrf(p["answer"], ref["answer"]), len(p["answer"].split())))
    return {
        g: {
            "n": len(v),
            "chrf": round(sum(c for c, _ in v) / len(v), 2),
            "words": round(sum(w for _, w in v) / len(v), 1),
            "over_40": sum(1 for _, w in v if w > 40),
        }
        for g, v in sorted(groups.items())
    }


# ---------- report ----------


def final_train_loss(log: list[dict], tail: int = 5) -> float | None:
    losses = [x["loss"] for x in log if "loss" in x]
    return round(sum(losses[-tail:]) / len(losses[-tail:]), 4) if losses else None


def collect(folder: Path, refs: list[dict]) -> dict:
    """One config folder: spec.json, nll.json, train/train_config.json and train/train_log.json
    (trained configs only), run/<run id>/predictions.json."""
    row = {"config": folder.name}
    spec = folder / "spec.json"
    if spec.is_file():
        row["spec"] = json.loads(spec.read_text(encoding="utf-8"))
    nll = folder / "nll.json"
    if nll.is_file():
        data = json.loads(nll.read_text(encoding="utf-8"))
        row["nll"] = data["groups"]
        row["nll_type"] = data["question_type"]
    cfg = folder / "train" / "train_config.json"
    if cfg.is_file():
        c = json.loads(cfg.read_text(encoding="utf-8"))
        row["train_seconds"] = c.get("train_seconds")
        row["n_train"] = c.get("n_train")
    log = folder / "train" / "train_log.json"
    if log.is_file():
        entries = json.loads(log.read_text(encoding="utf-8"))
        row["train_loss_end"] = final_train_loss(entries)
        evals = [x["eval_loss"] for x in entries if "eval_loss" in x]
        row["val_loss_curve"] = [round(v, 4) for v in evals]
    preds = sorted(folder.glob("run/*/predictions.json"))
    if preds:
        row["answers"] = answer_proxy(json.loads(preds[-1].read_text(encoding="utf-8")), refs)
    return row


def pick_best(rows: list[dict], candidates: list[str] | None = None) -> str | None:
    """Lowest Dev reference NLL among trained configs (Gold is never used for selection)."""
    pool = [
        r
        for r in rows
        if "train_loss_end" in r
        and r.get("nll", {}).get("dev")
        and (candidates is None or r["config"] in candidates)
    ]
    if not pool:
        return None
    return min(pool, key=lambda r: r["nll"]["dev"]["nll_token"])["config"]


def table(rows: list[dict]) -> str:
    head = (
        "| config | train loss | val loss (by epoch) | NLL train | NLL val | NLL dev | NLL gold "
        "| chrF dev | chrF gold | words gold | train s |"
    )
    lines = [head, "|" + "---|" * 11]

    def g(r, grp, key="nll_token"):
        v = r.get("nll", {}).get(grp, {}).get(key)
        return "" if v is None else f"{v:.3f}"

    def a(r, grp, key):
        v = r.get("answers", {}).get(grp, {}).get(key)
        return "" if v is None else str(v)

    for r in rows:
        curve = " → ".join(f"{v:.3f}" for v in r.get("val_loss_curve", []))
        lines.append(
            f"| {r['config']} | {r.get('train_loss_end') or ''} | {curve} | {g(r, 'train')} "
            f"| {g(r, 'val')} | {g(r, 'dev')} | {g(r, 'gold')} | {a(r, 'dev', 'chrf')} "
            f"| {a(r, 'gold', 'chrf')} | {a(r, 'gold', 'words')} | {r.get('train_seconds') or ''} |"
        )
    return "\n".join(lines)


def type_table(rows: list[dict], group: str = "gold") -> str:
    """Reference NLL (token-weighted) by question type for one evaluation group."""
    types = sorted(
        {k.split("/", 1)[1] for r in rows for k in r.get("nll_type", {}) if k.startswith(group)}
    )
    lines = ["| config | " + " | ".join(f"{t} ({group})" for t in types) + " |"]
    lines.append("|" + "---|" * (len(types) + 1))
    for r in rows:
        cells = [r.get("nll_type", {}).get(f"{group}/{t}", {}).get("nll_token") for t in types]
        lines.append(
            f"| {r['config']} | "
            + " | ".join("" if c is None else f"{c:.3f}" for c in cells)
            + " |"
        )
    return "\n".join(lines)


def cmd_report(args) -> None:
    refs = json.loads(args.refs.read_text(encoding="utf-8"))
    folders = sorted(p for p in args.root.iterdir() if p.is_dir() and (p / "spec.json").is_file())
    rows = sorted(
        (collect(f, refs) for f in folders),
        key=lambda r: r.get("spec", {}).get("order", math.inf),
    )
    md = "\n\n".join([table(rows), type_table(rows, "gold"), type_table(rows, "dev")])
    report = {"rows": rows, "best_by_dev_nll": pick_best(rows), "table_md": md}
    (args.root / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (args.root / "report.md").write_text(report["table_md"] + "\n", encoding="utf-8")
    print(report["table_md"])
    print("best by Dev NLL:", report["best_by_dev_nll"])


def cmd_refs(args) -> None:
    from ktide.evalset.score import load_eval
    from ktide.professor import REPO_ROOT

    questions = json.loads((REPO_ROOT / DEV_GOLD_QUESTIONS).read_text(encoding="utf-8"))
    refs = make_refs(questions, load_eval())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(refs, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(Counter(r["group"] for r in refs)), args.out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refs")
    r.add_argument("--out", type=Path, required=True)
    n = sub.add_parser("nll")
    n.add_argument("--model-dir", type=Path, required=True)
    n.add_argument("--tokenizer", default=None, help="default: the model folder")
    n.add_argument("--qa", type=Path, nargs="*", default=[])
    n.add_argument("--variant", choices=["translated", "preserved"], default="preserved")
    n.add_argument("--val-ratio", type=float, default=0.05)
    n.add_argument("--seed", type=int, default=42)
    n.add_argument("--refs", type=Path, required=True)
    n.add_argument("--batch", type=int, default=16)
    n.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("report")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--refs", type=Path, required=True)
    args = ap.parse_args(argv)
    {"refs": cmd_refs, "nll": cmd_nll, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
