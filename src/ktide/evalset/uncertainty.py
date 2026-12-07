"""Error ranges for LLM-judge scores that vary between repeated judge passes.

An LLM judge does not return the same score for the same answer on every call (run-to-run
instability). A run's score therefore has two sources of variation: which items happen to be in
the evaluation set, and which scores the judge happens to give on this pass. Both are kept:

- per-pass run means and their SD (judge variation of the run score)
- item agreement: share of items that got the same value on every pass
- hierarchical bootstrap 95% CI of the run mean: resample items, then passes within each item
- paired version for the difference between two runs on the same items

With one pass the CI covers item sampling only (judge variation unknown), which is reported.
"""

from __future__ import annotations

import random
from statistics import mean, pstdev

B = 2000
SEED = 42


def _matrix(per_pass: list[dict[str, float]]) -> tuple[list[str], list[list[float]]]:
    ids = sorted(set.intersection(*(set(p) for p in per_pass))) if per_pass else []
    return ids, [[p[i] for p in per_pass] for i in ids]


def _ci(samples: list[float]) -> list[float]:
    samples = sorted(samples)
    return [
        round(samples[int(0.025 * len(samples))], 4),
        round(samples[int(0.975 * len(samples)) - 1], 4),
    ]


def summarize(per_pass: list[dict[str, float]], b: int = B, seed: int = SEED) -> dict:
    ids, rows = _matrix(per_pass)
    if not rows:
        return {}
    k = len(per_pass)
    rng = random.Random(seed)
    boot = []
    for _ in range(b):
        total = 0.0
        for _ in range(len(rows)):
            row = rows[rng.randrange(len(rows))]
            total += mean(row[rng.randrange(k)] for _ in range(k))
        boot.append(total / len(rows))
    pass_means = [mean(r[j] for r in rows) for j in range(k)]
    return {
        "n_items": len(rows),
        "n_passes": k,
        "mean": round(mean(pass_means), 4),
        "pass_means": [round(v, 4) for v in pass_means],
        "judge_sd": round(pstdev(pass_means), 4) if k > 1 else None,
        "item_agreement": round(mean(len(set(r)) == 1 for r in rows), 4) if k > 1 else None,
        "within_item_sd": round(mean(pstdev(r) for r in rows), 4) if k > 1 else None,
        "ci95": _ci(boot),
        "ci_covers": "items and judge passes" if k > 1 else "items only (one judge pass)",
    }


def paired(
    a_passes: list[dict[str, float]], b_passes: list[dict[str, float]], b: int = B, seed: int = SEED
) -> dict:
    """Difference b - a on shared items; each side resamples its own passes."""
    ids_a, rows_a = _matrix(a_passes)
    ids_b, rows_b = _matrix(b_passes)
    index_b = {i: r for i, r in zip(ids_b, rows_b, strict=True)}
    pairs = [(ra, index_b[i]) for i, ra in zip(ids_a, rows_a, strict=True) if i in index_b]
    if not pairs:
        return {}
    rng = random.Random(seed)
    ka, kb = len(a_passes), len(b_passes)
    boot = []
    for _ in range(b):
        total = 0.0
        for _ in range(len(pairs)):
            ra, rb = pairs[rng.randrange(len(pairs))]
            total += mean(rb[rng.randrange(kb)] for _ in range(kb)) - mean(
                ra[rng.randrange(ka)] for _ in range(ka)
            )
        boot.append(total / len(pairs))
    diffs = [mean(rb) - mean(ra) for ra, rb in pairs]
    return {
        "n_items": len(pairs),
        "passes": [ka, kb],
        "diff": round(mean(diffs), 4),
        "ci95": _ci(boot),
        "better_same_worse": [
            sum(d > 0 for d in diffs),
            sum(d == 0 for d in diffs),
            sum(d < 0 for d in diffs),
        ],
    }
