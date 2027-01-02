"""Statistical comparison, equivalence testing (TOST), and dual-grader analysis.

Implements project statistical reporting standards (`AGENTS.md` §2 & §10):
- Concept-cluster paired bootstrap 95% confidence intervals (10,000 resamples, seed 42).
- Exact two-sided paired binomial sign test on discordant items.
- Two One-Sided Tests (TOST) / 90%-CI equivalence check within a pre-specified margin Delta
  (`p >= 0.05` is reported as `no_difference_detected`, NEVER `equivalent`, unless TOST passes).
- Worst-source / worst-stratum reporting alongside overall mean, with arithmetic calculation
  explicitly separated from headline non-calc accuracy.
- Dual-grader agreement (3-way, full-credit binary, Cohen's kappa, FPR/FNR, and paired
  improvement distortion).
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Any


def concept_cluster_bootstrap(
    values_by_item: dict[str, float],
    item_to_cluster: dict[str, str] | None = None,
    *,
    n_resamples: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
    scale: float = 100.0,
) -> dict[str, Any]:
    """Cluster bootstrap resampling entire concept clusters with replacement.

    Items without an assigned concept cluster form singleton clusters under their item_id so
    every evaluated item contributes with proper cluster-ratio weighting.
    """
    if not values_by_item:
        return {"n_items": 0, "n_clusters": 0, "estimate": None, "ci": None}

    clusters: dict[str, list[float]] = defaultdict(list)
    for iid, val in sorted(values_by_item.items()):
        cid = (item_to_cluster or {}).get(iid) or f"__item__:{iid}"
        clusters[cid].append(float(val))

    cluster_totals = [(sum(vs), len(vs)) for vs in clusters.values()]
    k = len(cluster_totals)
    total_sum = sum(s for s, _ in cluster_totals)
    total_n = sum(m for _, m in cluster_totals)
    point = scale * (total_sum / total_n)

    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_resamples):
        sampled = rng.choices(cluster_totals, k=k)
        s_num = sum(s for s, _ in sampled)
        s_den = sum(m for _, m in sampled)
        draws.append(scale * (s_num / s_den) if s_den else 0.0)
    draws.sort()

    lo_idx = max(0, int((alpha / 2.0) * n_resamples))
    hi_idx = min(n_resamples - 1, int((1.0 - alpha / 2.0) * n_resamples) - 1)
    return {
        "n_items": total_n,
        "n_clusters": k,
        "estimate": round(point, 4),
        "ci": [round(draws[lo_idx], 4), round(draws[hi_idx], 4)],
        "alpha": alpha,
        "n_resamples": n_resamples,
    }


def exact_sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial sign test p-value under H0: p = 0.5."""
    n = wins + losses
    if n == 0:
        return 1.0
    m = min(wins, losses)
    tail = sum(math.comb(n, k) for k in range(m + 1)) / (2**n)
    return min(1.0, round(2.0 * tail, 6))


def compare_models_paired(
    scores_a: dict[str, int],
    scores_b: dict[str, int],
    item_to_cluster: dict[str, str] | None = None,
    *,
    full_credit_value: int = 2,
    equivalence_margin_pp: float | None = None,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired comparison (Model B minus Model A) on shared items with cluster bootstrap & TOST.

    Follows project reporting rules: when p >= 0.05 and 95% CI includes 0, conclusion is
    `no_difference_detected` (NOT `equivalent`). Equivalence is claimed only if
    `equivalence_margin_pp` is pre-specified and the 90% CI (alpha=0.10, two one-sided 0.05 tests)
    falls strictly within (-margin, +margin).
    """
    shared = sorted(set(scores_a) & set(scores_b))
    if not shared:
        return {"n_shared": 0, "verdict": "no_shared_items"}

    fc_a = {i: float(scores_a[i] == full_credit_value) for i in shared}
    fc_b = {i: float(scores_b[i] == full_credit_value) for i in shared}
    diffs = {i: fc_b[i] - fc_a[i] for i in shared}

    wins_b = sum(diffs[i] > 0 for i in shared)
    wins_a = sum(diffs[i] < 0 for i in shared)
    ties = len(shared) - wins_b - wins_a
    p_sign = exact_sign_test(wins_b, wins_a)

    boot_a = concept_cluster_bootstrap(fc_a, item_to_cluster, n_resamples=n_resamples, seed=seed)
    boot_b = concept_cluster_bootstrap(fc_b, item_to_cluster, n_resamples=n_resamples, seed=seed)
    boot_diff = concept_cluster_bootstrap(
        diffs, item_to_cluster, n_resamples=n_resamples, seed=seed, alpha=0.05
    )

    ci95 = boot_diff["ci"]
    if ci95[0] > 0:
        verdict = "b_higher"
    elif ci95[1] < 0:
        verdict = "a_higher"
    else:
        verdict = "no_difference_detected"

    tost_result = None
    if equivalence_margin_pp is not None:
        if equivalence_margin_pp <= 0:
            raise ValueError("equivalence_margin_pp must be > 0")
        boot90 = concept_cluster_bootstrap(
            diffs, item_to_cluster, n_resamples=n_resamples, seed=seed, alpha=0.10
        )
        ci90 = boot90["ci"]
        is_equiv = (-equivalence_margin_pp < ci90[0]) and (ci90[1] < equivalence_margin_pp)
        tost_result = {
            "margin_pp": equivalence_margin_pp,
            "ci90_pp": ci90,
            "verdict": (
                "equivalent_within_margin" if is_equiv else "not_equivalent_or_inconclusive"
            ),
        }

    return {
        "n_shared": len(shared),
        "n_clusters": boot_diff["n_clusters"],
        "rate_a_pct": boot_a["estimate"],
        "ci95_a_pct": boot_a["ci"],
        "rate_b_pct": boot_b["estimate"],
        "ci95_b_pct": boot_b["ci"],
        "diff_b_minus_a_pp": boot_diff["estimate"],
        "ci95_diff_pp": ci95,
        "wins_b": wins_b,
        "wins_a": wins_a,
        "ties": ties,
        "sign_test_p": p_sign,
        "difference_verdict": verdict,
        "tost_equivalence": tost_result,
    }


def cohens_kappa(labels_1: list[int], labels_2: list[int]) -> float | None:
    """Unweighted Cohen's kappa over paired categorical labels."""
    n = len(labels_1)
    if n == 0 or len(labels_2) != n:
        return None
    po = sum(a == b for a, b in zip(labels_1, labels_2, strict=True)) / n
    c1, c2 = Counter(labels_1), Counter(labels_2)
    cats = set(c1) | set(c2)
    pe = sum(c1[k] * c2[k] for k in cats) / (n * n)
    if pe >= 1.0:
        return None
    return round((po - pe) / (1.0 - pe), 4)


def inter_grader_agreement(
    grader_1: dict[str, int],
    grader_2: dict[str, int],
    *,
    full_credit_value: int = 2,
) -> dict[str, Any]:
    """Compute 3-way (0/1/2) and binary full-credit agreement, kappa, and directional FPR/FNR.

    When `grader_1` is a human consensus reference and `grader_2` is an automated judge,
    `fpr_vs_grader1` is P(grader_2 == 2 | grader_1 < 2) and `fnr_vs_grader1` is
    P(grader_2 < 2 | grader_1 == 2).
    """
    shared = sorted(set(grader_1) & set(grader_2))
    if not shared:
        return {"n_shared": 0}
    y1 = [grader_1[i] for i in shared]
    y2 = [grader_2[i] for i in shared]
    b1 = [int(v == full_credit_value) for v in y1]
    b2 = [int(v == full_credit_value) for v in y2]

    neg_1 = [i for i in range(len(shared)) if b1[i] == 0]
    pos_1 = [i for i in range(len(shared)) if b1[i] == 1]
    fp = sum(b2[i] == 1 for i in neg_1)
    fn = sum(b2[i] == 0 for i in pos_1)

    return {
        "n_shared": len(shared),
        "exact_012_agreement": round(
            sum(a == b for a, b in zip(y1, y2, strict=True)) / len(shared), 4
        ),
        "kappa_012": cohens_kappa(y1, y2),
        "full_credit_agreement": round(
            sum(a == b for a, b in zip(b1, b2, strict=True)) / len(shared), 4
        ),
        "kappa_full_credit": cohens_kappa(b1, b2),
        "rate_grader1_pct": round(100.0 * sum(b1) / len(shared), 4),
        "rate_grader2_pct": round(100.0 * sum(b2) / len(shared), 4),
        "bias_grader2_minus_grader1_pp": round(100.0 * (sum(b2) - sum(b1)) / len(shared), 4),
        "fpr_vs_grader1": {
            "num": fp,
            "den": len(neg_1),
            "rate": round(fp / len(neg_1), 4) if neg_1 else None,
        },
        "fnr_vs_grader1": {
            "num": fn,
            "den": len(pos_1),
            "rate": round(fn / len(pos_1), 4) if pos_1 else None,
        },
    }


def improvement_distortion(
    auto_a: dict[str, int],
    auto_b: dict[str, int],
    ref_a: dict[str, int],
    ref_b: dict[str, int],
    item_to_cluster: dict[str, str] | None = None,
    *,
    full_credit_value: int = 2,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure [S_auto(B) - S_auto(A)] - [S_ref(B) - S_ref(A)] in percentage points with 95% CI."""
    shared = sorted(set(auto_a) & set(auto_b) & set(ref_a) & set(ref_b))
    if not shared:
        return {"n_shared": 0}
    per_item = {
        i: (float(auto_b[i] == full_credit_value) - float(auto_a[i] == full_credit_value))
        - (float(ref_b[i] == full_credit_value) - float(ref_a[i] == full_credit_value))
        for i in shared
    }
    boot = concept_cluster_bootstrap(per_item, item_to_cluster, n_resamples=n_resamples, seed=seed)
    return {
        "n_shared": len(shared),
        "distortion_pp": boot["estimate"],
        "ci95_distortion_pp": boot["ci"],
    }


def summarize_suite_scores(
    scores: dict[str, int],
    items: list[dict[str, Any]],
    *,
    exclude_calc_from_headline: bool = True,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Summarize full-credit rates with worst-source / worst-family metrics & calc separation."""
    by_id = {str(it.get("item_id") or it.get("id")): it for it in items}
    shared = [i for i in sorted(by_id) if i in scores]
    item_to_cluster = {
        i: str(
            by_id[i].get("primary_concept_id") or (by_id[i].get("concept_ids") or [None])[0] or ""
        )
        for i in shared
    }

    non_calc_ids = [
        i
        for i in shared
        if not (
            by_id[i].get("is_calculation")
            or by_id[i].get("question_family") == "arithmetic_calculation"
            or by_id[i].get("raw_question_type") in ("calc", "calculation")
        )
    ]
    calc_ids = [i for i in shared if i not in set(non_calc_ids)]

    headline_ids = non_calc_ids if (exclude_calc_from_headline and non_calc_ids) else shared
    headline_fc = {i: float(scores[i] == 2) for i in headline_ids}
    headline_boot = concept_cluster_bootstrap(
        headline_fc, item_to_cluster, n_resamples=n_resamples, seed=seed
    )

    calc_report = None
    if calc_ids:
        calc_fc = {i: float(scores[i] == 2) for i in calc_ids}
        calc_report = concept_cluster_bootstrap(
            calc_fc, item_to_cluster, n_resamples=n_resamples, seed=seed
        )

    def slice_rates(facet_key: str) -> dict[str, Any]:
        groups: dict[str, dict[str, float]] = defaultdict(dict)
        for i in headline_ids:
            val = by_id[i].get(facet_key)
            if val:
                groups[str(val)][i] = float(scores[i] == 2)
        out = {}
        for k, sub in sorted(groups.items()):
            out[k] = {
                "n": len(sub),
                "rate_pct": round(100.0 * sum(sub.values()) / len(sub), 2),
            }
        return out

    by_source = slice_rates("source_style")
    by_family = slice_rates("question_family")
    by_taught = slice_rates("concept_taught_status")

    worst_source = (
        min(by_source.items(), key=lambda kv: kv[1]["rate_pct"]) if len(by_source) > 1 else None
    )
    worst_family = (
        min(by_family.items(), key=lambda kv: kv[1]["rate_pct"]) if len(by_family) > 1 else None
    )

    return {
        "headline_excludes_calculation": bool(exclude_calc_from_headline and calc_ids),
        "headline_noncalc": headline_boot,
        "all_items_full_credit_pct": round(
            100.0 * sum(scores[i] == 2 for i in shared) / len(shared), 4
        )
        if shared
        else None,
        "calculation_limitation_slice": calc_report,
        "by_source_style": by_source,
        "worst_source_style": (
            {"source_style": worst_source[0], **worst_source[1]} if worst_source else None
        ),
        "by_question_family": by_family,
        "worst_question_family": (
            {"question_family": worst_family[0], **worst_family[1]} if worst_family else None
        ),
        "by_concept_taught_status": by_taught,
    }
