"""Score selection rules against the Gold Relevance Set.

Design: docs/research/selection_validation.md §2.3.

Labels: Claude labels (labeling/claude_labels_*.jsonl) for all items; user labels
(user_labels.json) override them where present and give the Claude-user agreement (Cohen's kappa).
Every sampled item carries the weight N_h / n_h of its stratum, so rates are population estimates
(Horvitz-Thompson style). By default only the reporting half is scored; --split dev is for choosing
thresholds.

    uv run python -m ktide.gold_eval [--split report|dev|all]
Writes data_private/selection/gold_v1/gold_eval_<split>.json.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from ktide.professor import REPO_ROOT

GOLD = REPO_ROOT / "data_private" / "selection" / "gold_v1"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def load(split: str):
    items = {it["gold_id"]: it for it in read_jsonl(GOLD / "gold_items.jsonl")}
    pop = json.loads((GOLD / "population.json").read_text())
    claude = {}
    for path in sorted((GOLD / "labeling").glob("claude_labels_*.jsonl")):
        for r in read_jsonl(path):
            claude[r["gold_id"]] = r
    user = (
        json.loads((GOLD / "user_labels.json").read_text())
        if (GOLD / "user_labels.json").exists()
        else {}
    )
    sizes = {}
    for dataset, meta in pop["datasets"].items():
        for key, n in meta["strata_sizes"].items():
            sizes[f"{dataset}|{key}"] = n
    sampled = Counter(it["stratum"] for it in items.values())
    rows = []
    for gid, it in items.items():
        if split != "all" and it["gold_split"] != split:
            continue
        label = user.get(gid) if user.get(gid, {}).get("relevant") else claude.get(gid)
        if not label:
            continue
        rows.append(
            {
                **it,
                "label": label,
                "label_source": "user" if user.get(gid, {}).get("relevant") else "claude",
                "weight": sizes[it["stratum"]] / sampled[it["stratum"]],
            }
        )
    return rows, claude, user, items


def rel(r) -> bool:
    return r["label"]["relevant"] == "yes"


def good(r) -> bool:  # relevant, answer right or nearly, and convertible to our format
    lab = r["label"]
    return rel(r) and lab["answer_correct"] in ("correct", "partial") and lab["usable"] == "yes"


def pr(rows, selected, target=rel) -> dict:
    tp = sum(r["weight"] for r in rows if selected(r) and target(r))
    sel = sum(r["weight"] for r in rows if selected(r))
    pos = sum(r["weight"] for r in rows if target(r))
    p = tp / sel if sel else None
    rc = tp / pos if pos else None
    f = 2 * p * rc / (p + rc) if p and rc else None
    return {
        "precision": p,
        "recall": rc,
        "f1": f,
        "selected_est": round(sel),
        "positives_est": round(pos),
    }


def boot(rows, selected, target=rel, b=1000, seed=0) -> dict:
    """Stratified bootstrap CI for precision and recall (resample within each stratum)."""
    by = defaultdict(list)
    for r in rows:
        by[r["stratum"]].append(r)
    rng = random.Random(seed)
    ps, rs = [], []
    for _ in range(b):
        sample = [rng.choice(g) for g in by.values() for _ in g]
        m = pr(sample, selected, target)
        if m["precision"] is not None:
            ps.append(m["precision"])
        if m["recall"] is not None:
            rs.append(m["recall"])

    def ci(v):
        v = sorted(v)
        return (
            [round(v[int(0.025 * len(v))], 4), round(v[int(0.975 * len(v)) - 1], 4)] if v else None
        )

    return {"precision_ci95": ci(ps), "recall_ci95": ci(rs)}


RULES = {
    "keyword": lambda r: bool(r["signals"]["keyword_cku"]),
    "semantic_high": lambda r: r["stratum"].endswith("|high"),
    "semantic_mid_or_high": lambda r: not r["stratum"].endswith("|low"),
    "keyword_or_semantic_high": lambda r: (
        bool(r["signals"]["keyword_cku"]) or r["stratum"].endswith("|high")
    ),
    "keyword_and_semantic_mid_or_high": lambda r: (
        bool(r["signals"]["keyword_cku"]) and not r["stratum"].endswith("|low")
    ),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--split", default="report", choices=["report", "dev", "all"])
    args = ap.parse_args(argv)
    rows, claude, user, items = load(args.split)
    out = {
        "split": args.split,
        "n_items_scored": len(rows),
        "label_sources": Counter(r["label_source"] for r in rows),
    }
    # agreement on the user sample (all splits)
    both = [g for g, u in user.items() if u.get("relevant") and g in claude]
    pairs = [(claude[g]["relevant"], user[g]["relevant"]) for g in both]
    yn = [(a, b) for a, b in pairs if a in ("yes", "no") and b in ("yes", "no")]
    out["agreement"] = {
        "n_user_labels": len(both),
        "relevant_kappa_yes_no": kappa([a for a, _ in yn], [b for _, b in yn]),
        "relevant_raw_agreement": round(sum(a == b for a, b in pairs) / len(pairs), 4)
        if pairs
        else None,
        "answer_correct_agreement": round(
            sum(claude[g]["answer_correct"] == user[g].get("answer_correct") for g in both)
            / len(both),
            4,
        )
        if both
        else None,
    }
    per_dataset = {}
    for dataset in sorted({r["source"]["dataset"] for r in rows}):
        sub = [r for r in rows if r["source"]["dataset"] == dataset]
        w = sum(r["weight"] for r in sub)
        per_dataset[dataset] = {
            "n": len(sub),
            "relevant_rate_est": round(sum(r["weight"] for r in sub if rel(r)) / w, 4),
            "good_rate_est": round(sum(r["weight"] for r in sub if good(r)) / w, 4),
            "relevant_rows_est": round(sum(r["weight"] for r in sub if rel(r))),
            "good_rows_est": round(sum(r["weight"] for r in sub if good(r))),
        }
    out["per_dataset"] = per_dataset
    out["rules"] = {}
    for name, fn in RULES.items():
        out["rules"][name] = {
            "relevance": {**pr(rows, fn), **boot(rows, fn)},
            "good": {**pr(rows, fn, good), **boot(rows, fn, good)},
        }
    # PR curve over the semantic score (relevance), weighted
    thresholds = sorted({round(r["signals"]["semantic_score"], 3) for r in rows})
    curve = []
    for t in thresholds[:: max(1, len(thresholds) // 40)]:
        m = pr(rows, lambda r, t=t: r["signals"]["semantic_score"] >= t)
        curve.append({"threshold": t, "precision": m["precision"], "recall": m["recall"]})
    out["pr_curve_semantic"] = curve
    relevant = [r for r in rows if rel(r)]
    out["relevant_items"] = {
        "n": len(relevant),
        "answer_correct": Counter(r["label"]["answer_correct"] for r in relevant),
        "usable": Counter(r["label"]["usable"] for r in relevant),
        "question_type": Counter(r["label"]["question_type"] for r in relevant),
        "distinct_cku_in_sample": len({c for r in relevant for c in r["label"]["cku_ids"]}),
        "distinct_cku_good_in_sample": len(
            {c for r in relevant if good(r) for c in r["label"]["cku_ids"]}
        ),
    }
    out["keyword_vs_label_cku"] = {
        "keyword_rows_relevant": sum(1 for r in rows if r["signals"]["keyword_cku"] and rel(r)),
        "keyword_cku_matches_label": sum(
            1
            for r in rows
            if rel(r) and set(r["signals"]["keyword_cku"]) & set(r["label"]["cku_ids"])
        ),
        "semantic_cku_matches_label": sum(
            1 for r in rows if rel(r) and r["signals"]["semantic_cku"] in r["label"]["cku_ids"]
        ),
    }
    path = GOLD / f"gold_eval_{args.split}.json"
    path.write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: out[k] for k in ("n_items_scored", "agreement", "per_dataset")},
            ensure_ascii=False,
            indent=1,
        )
    )
    for name, m in out["rules"].items():
        r = m["relevance"]
        print(
            f"{name:34s} P={r['precision']} R={r['recall']} F1={r['f1']}",
            f"CI_P={r['precision_ci95']} CI_R={r['recall_ci95']}",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
