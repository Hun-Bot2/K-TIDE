"""Analyse the judge term-form probe (ktide.evalset.term_swap) against judge noise.

For every probe run (answers identical except for term spelling) and its source run:
  - paired per-item difference probe - source (mean over the judge passes both have),
    with a paired bootstrap 95% CI and better/same/worse counts
  - judge test-retest noise on the unchanged source answers (pass 1 vs pass 2)
Read the probe effect against the noise: a term-spelling effect is only supported when the paired
difference is clearly larger than the pass-to-pass variation of the same answers.

Writes report_course/generated/term_judge_probe.md (aggregate numbers only).

Usage:
    uv run python -m ktide.evalset.judge_probe
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from statistics import mean

from ktide.professor import REPO_ROOT

PROBES = REPO_ROOT / "runs" / "judge_probe"
OUT = REPO_ROOT / "report_course" / "generated" / "term_judge_probe.md"
SPLIT = "during_development"
SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
METRICS = [
    ("Judge total", "rubric", "total"),
    ("Judge accuracy", "rubric", "accuracy"),
    ("Judge relevance", "rubric", "relevance"),
    ("Judge constraints", "rubric", "constraints"),
    ("Reference score", "ref", "score"),
    ("Strict accuracy", "ref", "accuracy"),
]


def passes(run: Path, kind: str) -> list[dict]:
    out = []
    for k in range(1, 10):
        path = run / f"eval_{kind}_{SPLIT}_r{k}.json"
        if not path.is_file():
            break
        out.append(json.loads(path.read_text(encoding="utf-8")))
    return out


def per_item(passes_: list[dict], kind: str, key: str) -> dict[str, float]:
    def one(x):
        if kind == "rubric":
            return x[key]
        return SCORE[x["verdict"]] if key == "score" else float(x["verdict"] == "correct")

    ids = set.intersection(*(set(p) for p in passes_)) if passes_ else set()
    return {i: mean(one(p[i]) for p in passes_) for i in ids}


def bootstrap(diffs: list[float], n: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def compare(a: dict[str, float], b: dict[str, float]) -> dict:
    ids = sorted(set(a) & set(b))
    diffs = [b[i] - a[i] for i in ids]
    if not diffs:
        return {}
    lo, hi = bootstrap(diffs)
    return {
        "n": len(ids),
        "a": mean(a[i] for i in ids),
        "b": mean(b[i] for i in ids),
        "diff": mean(diffs),
        "ci": (lo, hi),
        "better": sum(d > 0 for d in diffs),
        "same": sum(d == 0 for d in diffs),
        "worse": sum(d < 0 for d in diffs),
    }


def fmt(c: dict) -> str:
    if not c:
        return "| — | — | — | — | — |"
    lo, hi = c["ci"]
    return (
        f"| {c['a']:.3f} | {c['b']:.3f} | {c['diff']:+.3f} | [{lo:+.3f}, {hi:+.3f}] "
        f"| {c['better']}/{c['same']}/{c['worse']} |"
    )


def main() -> int:
    lines = [
        "# Judge term-form probe (generated)",
        "",
        "Same answers, only the spelling of technical terms changed (ktide.evalset.term_swap).",
        f"Split {SPLIT}; per-item values are means over the judge passes both runs have.",
        "CI: paired bootstrap 95% (10,000 resamples, seed 42). Counts: better/same/worse items.",
        "",
    ]
    probes = sorted(p.parent for p in PROBES.glob("*/*/config.json"))
    if not probes:
        raise SystemExit("no probe runs under runs/judge_probe/")
    sources = {}
    for probe in probes:
        cfg = json.loads((probe / "config.json").read_text())
        source = REPO_ROOT / cfg["source_run"]
        sources[source] = True
        lines += [
            f"## {probe.parent.name}: {cfg['direction']} on {source.parent.name} ({source.name})",
            "",
            f"Rewritten {cfg['n_swapped']}/{cfg['n_source']} answers, {cfg['n_changed']} changed; "
            f"tokens kept outside terms: median {cfg['unchanged_ratio_median']}, "
            f"min {cfg['unchanged_ratio_min']}.",
            "",
            "| Metric | Original | Term-swapped | Diff | 95% CI | Better/same/worse |",
            "|---|---:|---:|---:|---|---|",
        ]
        for label, kind, key in METRICS:
            a = per_item(passes(source, kind), kind, key)
            b = per_item(passes(probe, kind), kind, key)
            lines.append(f"| {label} " + fmt(compare(a, b)))
        changed = {
            c["item_id"]
            for c in json.loads((probe / "swap_check.json").read_text(encoding="utf-8"))
            if c["changed"]
        }
        lines += ["", "Changed items only:", ""]
        lines += [
            "| Metric | Original | Term-swapped | Diff | 95% CI | Better/same/worse |",
            "|---|---:|---:|---:|---|---|",
        ]
        for label, kind, key in METRICS:
            a = {i: v for i, v in per_item(passes(source, kind), kind, key).items() if i in changed}
            b = per_item(passes(probe, kind), kind, key)
            lines.append(f"| {label} " + fmt(compare(a, b)))
        lines.append("")
    lines += [
        "## Judge noise: pass 1 vs pass 2 on the same (unchanged) answers",
        "",
        "| Run | Metric | Pass 1 | Pass 2 | Diff | 95% CI | Higher/same/lower |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for source in sorted(sources):
        for label, kind, key in METRICS:
            ps = passes(source, kind)
            if len(ps) < 2:
                continue
            c = compare(per_item(ps[:1], kind, key), per_item(ps[1:2], kind, key))
            lines.append(f"| {source.parent.name} | {label} " + fmt(c))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT.relative_to(REPO_ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
