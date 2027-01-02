"""Multi-stage decontamination, deduplication, and split-isolation engine.

Addresses four empirical vulnerabilities identified in the repository audit:
1. Jaccard vs. Dice threshold gap: legacy `split_check.py` only enforced 3-gram Jaccard < 0.80
   (equivalent to Dice < 0.889), missing 76/156 `eval_v1_dev`, 114/214 `eval_v1_test_seen`,
   25/50 `eval_v1_test_unseen`, and 19/120 `Basic 120` near-duplicates at Dice >= 0.60.
2. Internal training duplicates & label conflicts: main training pools accumulated 94 exact
   duplicate QA pairs and 33 identical normalized questions with conflicting target answers.
3. Validation leakage via augmentation: legacy `add_extra()` only checked `source_qa_id`,
   allowing 21 exact validation answers and 26 Dice >= 0.60 validation questions into v2.0 train.
4. Concept & format holdouts: enforces research-track `unseen_25`, E29 `external_206`,
   E21 `NEWTYPE_HELD_OUT_TYPES` (5 held-out formats), and external benchmark firewalls.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from typing import Any

from ktide.framework.taxonomy import NEWTYPE_HELD_OUT_TYPES

DEFAULT_DICE_THRESHOLD = 0.60
DEFAULT_JACCARD_THRESHOLD = 0.80
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def norm_text(text: str) -> str:
    """Lowercase alphanumeric/Hangul normalization matching project audit conventions."""
    return re.sub(r"[\s\W_]+", "", (text or "").lower())


def char_ngrams(text: str, n: int = 3) -> set[str]:
    """Character n-gram set over normalized text."""
    t = norm_text(text)
    if not t:
        return set()
    if len(t) < n:
        return {t}
    return {t[i : i + n] for i in range(len(t) - n + 1)}


def dice_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return 2.0 * len(a & b) / (len(a) + len(b))


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def extract_numbers(text: str) -> frozenset[str]:
    """Extract numeric literals so calculation items sharing formulas with distinct numbers pass."""
    return frozenset(_NUM_RE.findall(text or ""))


def scan_overlap(
    source_rows: list[dict[str, Any]],
    target_rows: list[dict[str, Any]],
    *,
    source_q_key: str = "question",
    target_q_key: str = "question",
    source_a_key: str = "answer",
    target_a_key: str = "reference_answer",
    target_id_key: str = "item_id",
    source_id_key: str = "row_id",
    dice_threshold: float = DEFAULT_DICE_THRESHOLD,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    same_dataset: bool = False,
) -> dict[str, Any]:
    """Fast inverted-index scan for exact and near-duplicate overlaps from source into target."""
    src_q_norm = [norm_text(r.get(source_q_key, "")) for r in source_rows]
    tgt_q_norm = [norm_text(r.get(target_q_key, "")) for r in target_rows]
    src_grams = [char_ngrams(r.get(source_q_key, ""), 3) for r in source_rows]
    tgt_grams = [char_ngrams(r.get(target_q_key, ""), 3) for r in target_rows]

    if same_dataset:
        q_counts = Counter(q for q in src_q_norm if q)
        exact_q_dups = sum(c - 1 for c in q_counts.values() if c > 1)
        flagged_pairs = []
        jaccard_pairs = 0
        max_dice = 0.0
        for i in range(len(src_grams)):
            for j in range(i + 1, len(src_grams)):
                d = dice_similarity(src_grams[i], src_grams[j])
                if d > max_dice:
                    max_dice = d
                if d >= dice_threshold:
                    flagged_pairs.append(
                        {
                            "id_a": source_rows[i].get(source_id_key, str(i)),
                            "id_b": source_rows[j].get(source_id_key, str(j)),
                            "dice": round(d, 4),
                        }
                    )
                if jaccard_similarity(src_grams[i], src_grams[j]) >= jaccard_threshold:
                    jaccard_pairs += 1
        return {
            "n_items": len(source_rows),
            "exact_duplicate_questions": exact_q_dups,
            "near_duplicate_pairs_dice": len(flagged_pairs),
            "near_duplicate_pairs_jaccard": jaccard_pairs,
            "max_internal_dice": round(max_dice, 4),
            "flagged_pairs": flagged_pairs[:200],
        }

    inv: dict[str, list[int]] = defaultdict(list)
    for idx, gs in enumerate(src_grams):
        for g in gs:
            inv[g].append(idx)

    src_q_set = {q for q in src_q_norm if q}
    src_a_set = {
        norm_text(r.get(source_a_key, ""))
        for r in source_rows
        if norm_text(r.get(source_a_key, ""))
    }

    flagged_items = []
    exact_q_count = 0
    exact_a_count = 0
    dice_count = 0
    dice_075_count = 0
    jaccard_count = 0
    max_dice_overall = 0.0

    for j, rg in enumerate(tgt_grams):
        trow = target_rows[j]
        tid = str(trow.get(target_id_key) or trow.get("id") or j)
        tq = tgt_q_norm[j]
        ta = norm_text(trow.get(target_a_key, "") or trow.get("answer", ""))
        is_exact_q = bool(tq and tq in src_q_set)
        is_exact_a = bool(ta and ta in src_a_set)
        if is_exact_q:
            exact_q_count += 1
        if is_exact_a:
            exact_a_count += 1

        best_d = 1.0 if is_exact_q else 0.0
        best_j = 1.0 if is_exact_q else 0.0
        best_src_id = None

        if rg:
            cand_inter: Counter[int] = Counter()
            for g in rg:
                for idx in inv.get(g, ()):
                    cand_inter[idx] += 1
            len_r = len(rg)
            is_calc = bool(trow.get("is_calculation")) or trow.get("raw_question_type") in (
                "calc",
                "calculation",
            )
            tgt_nums = extract_numbers(trow.get(target_q_key, "")) if is_calc else frozenset()
            for idx, inter in cand_inter.items():
                if is_calc and tgt_nums:
                    src_nums = extract_numbers(source_rows[idx].get(source_q_key, ""))
                    if src_nums and src_nums != tgt_nums:
                        continue
                len_l = len(src_grams[idx])
                d = 2.0 * inter / (len_l + len_r)
                if d > best_d:
                    best_d = d
                    best_src_id = str(
                        source_rows[idx].get(source_id_key) or source_rows[idx].get("id") or idx
                    )
                jac = inter / (len_l + len_r - inter)
                if jac > best_j:
                    best_j = jac

        if best_d > max_dice_overall:
            max_dice_overall = best_d
        if best_d >= dice_threshold:
            dice_count += 1
            flagged_items.append(
                {
                    "target_id": tid,
                    "matched_source_id": best_src_id,
                    "max_dice": round(best_d, 4),
                    "max_jaccard": round(best_j, 4),
                    "exact_question": is_exact_q,
                    "exact_answer": is_exact_a,
                }
            )
        if best_d >= 0.75:
            dice_075_count += 1
        if best_j >= jaccard_threshold:
            jaccard_count += 1

    return {
        "n_source": len(source_rows),
        "n_target": len(target_rows),
        "dice_threshold": dice_threshold,
        "jaccard_threshold": jaccard_threshold,
        "exact_question_matches": exact_q_count,
        "exact_answer_matches": exact_a_count,
        "flagged_dice_count": dice_count,
        "flagged_dice_075_count": dice_075_count,
        "flagged_jaccard_count": jaccard_count,
        "contamination_rate_dice": round(dice_count / len(target_rows), 4) if target_rows else 0.0,
        "max_dice": round(max_dice_overall, 4),
        "flagged_items": flagged_items,
    }


DEFAULT_SOURCE_PRIORITY: dict[str, int] = {
    "e27_100": 100,
    "factgrid": 95,
    "paraphrase": 90,
    "v1_7": 80,
    "calc": 75,
    "v1_6": 70,
    "v1_5": 60,
    "v1_4_cov": 50,
    "v1_4_extra": 40,
    "v1_4_qa": 30,
    "public10": 20,
}


def deduplicate_training_rows(
    rows: list[dict[str, Any]],
    *,
    q_key: str = "question",
    a_key: str = "answer",
    id_key: str = "row_id",
    src_key: str = "source_component",
    priority_map: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Remove exact duplicate QA rows and resolve same-question-conflicting-answer collisions.

    When two rows share the exact same normalized question with different answers, the row from
    the higher-priority curated component is retained and the superseded row is quarantined with
    full provenance so greedy SFT targets remain deterministic.
    """
    prio = priority_map if priority_map is not None else DEFAULT_SOURCE_PRIORITY
    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        nq = norm_text(row.get(q_key, ""))
        grouped[nq].append((idx, row))

    kept_indexed: list[tuple[int, dict[str, Any]]] = []
    exact_qa_dropped: list[dict[str, Any]] = []
    conflict_dropped: list[dict[str, Any]] = []

    for nq, candidates in grouped.items():
        if not nq or len(candidates) == 1:
            kept_indexed.extend(candidates)
            continue
        # Rank by (source priority DESC, original order DESC so later revisions win ties)
        ranked = sorted(
            candidates,
            key=lambda pair: (prio.get(str(pair[1].get(src_key, "")), 0), pair[0]),
            reverse=True,
        )
        winner_idx, winner = ranked[0]
        winner_na = norm_text(winner.get(a_key, ""))
        kept_indexed.append((winner_idx, winner))

        for _, loser in ranked[1:]:
            loser_na = norm_text(loser.get(a_key, ""))
            record = {
                "dropped_id": str(loser.get(id_key) or loser.get("id") or ""),
                "dropped_source": str(loser.get(src_key, "")),
                "kept_id": str(winner.get(id_key) or winner.get("id") or ""),
                "kept_source": str(winner.get(src_key, "")),
                "concept_id": loser.get("concept_id"),
            }
            if loser_na == winner_na:
                exact_qa_dropped.append(record)
            else:
                conflict_dropped.append(record)

    kept_indexed.sort(key=lambda pair: pair[0])
    clean_rows = [r for _, r in kept_indexed]
    report = {
        "rows_in": len(rows),
        "rows_out": len(clean_rows),
        "exact_duplicate_qa_dropped_count": len(exact_qa_dropped),
        "conflicting_answer_dropped_count": len(conflict_dropped),
        "exact_duplicate_qa_dropped": exact_qa_dropped,
        "conflicting_answer_dropped": conflict_dropped,
    }
    return clean_rows, report


def build_clean_train_val_split(
    rows: list[dict[str, Any]],
    *,
    val_concepts_per_domain: int = 2,
    max_val_rows: int = 200,
    seed: int = 42,
    dice_threshold: float = DEFAULT_DICE_THRESHOLD,
    q_key: str = "question",
    a_key: str = "answer",
    id_key: str = "row_id",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Construct an answer-cluster-isolated, domain-stratified validation split.

    Unlike legacy `split_rows` + `add_extra` (which selected 45 rows from `v1_4_qa` and leaked
    21 identical answers + 26 near-duplicate paraphrases into training), this groups rows by
    normalized answer cluster first, samples entire answer clusters across domains/concepts for
    `val`, and strips any remaining training rows with question Dice >= `dice_threshold` against
    `val` so in-training validation loss measures genuine unseen-fact/question NLL.
    """
    rng = random.Random(seed)
    by_ans: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        na = norm_text(r.get(a_key, ""))
        if na:
            by_ans[na].append(r)

    # Prefer small answer clusters (1-2 questions) across diverse concepts/domains for val
    # so we hold out minimal training rows while covering many concepts cleanly.
    by_domain: dict[str, list[str]] = defaultdict(list)
    for na, group in sorted(by_ans.items()):
        if 1 <= len(group) <= 3:
            dom = str(group[0].get("domain_id") or "other")
            by_domain[dom].append(na)

    val_ans_keys: set[str] = set()
    val_rows: list[dict[str, Any]] = []
    seen_val_concepts: set[str] = set()

    for dom in sorted(by_domain):
        pool = list(by_domain[dom])
        rng.shuffle(pool)
        picked_in_dom = 0
        for na in pool:
            if len(val_rows) >= max_val_rows:
                break
            cid = str(by_ans[na][0].get("concept_id") or "")
            # Pick 1 representative question per held-out answer cluster; quarantine siblings
            if cid and cid in seen_val_concepts and picked_in_dom >= val_concepts_per_domain:
                continue
            val_ans_keys.add(na)
            val_rows.append(by_ans[na][0])
            if cid:
                seen_val_concepts.add(cid)
            picked_in_dom += 1
            if picked_in_dom >= max(val_concepts_per_domain * 5, 12):
                break

    val_ids = {str(r.get(id_key) or r.get("id")) for r in val_rows}
    val_grams = [char_ngrams(r.get(q_key, ""), 3) for r in val_rows]

    train_candidates: list[dict[str, Any]] = []
    dropped_same_answer_cluster = 0
    dropped_near_dup_val = 0

    for r in rows:
        rid = str(r.get(id_key) or r.get("id"))
        if rid in val_ids:
            continue
        na = norm_text(r.get(a_key, ""))
        if na in val_ans_keys or str(r.get("source_qa_id") or "") in val_ids:
            dropped_same_answer_cluster += 1
            continue
        g = char_ngrams(r.get(q_key, ""), 3)
        if any(dice_similarity(g, vg) >= dice_threshold for vg in val_grams):
            dropped_near_dup_val += 1
            continue
        train_candidates.append(r)

    meta = {
        "n_input_clean": len(rows),
        "n_train": len(train_candidates),
        "n_val": len(val_rows),
        "val_distinct_concepts": len(
            {r.get("concept_id") for r in val_rows if r.get("concept_id")}
        ),
        "val_distinct_domains": len({r.get("domain_id") for r in val_rows if r.get("domain_id")}),
        "dropped_same_answer_cluster": dropped_same_answer_cluster,
        "dropped_near_dup_question_to_val": dropped_near_dup_val,
        "dice_threshold": dice_threshold,
        "seed": seed,
    }
    return train_candidates, val_rows, meta


def check_holdout_boundaries(
    train_rows: list[dict[str, Any]],
    *,
    forbidden_concepts: set[str] | None = None,
    forbidden_question_types: set[str] | None = None,
) -> dict[str, Any]:
    """Verify concept-level and format-level holdout boundaries on a training corpus."""
    f_concepts = forbidden_concepts or set()
    f_types = (
        forbidden_question_types
        if forbidden_question_types is not None
        else set(NEWTYPE_HELD_OUT_TYPES)
    )
    train_concepts = {str(r.get("concept_id")) for r in train_rows if r.get("concept_id")}
    train_types = {
        str(r.get("raw_question_type") or r.get("question_type") or "").strip() for r in train_rows
    }
    leaked_concepts = sorted(train_concepts & f_concepts)
    leaked_types = sorted(train_types & f_types)
    return {
        "leaked_forbidden_concepts_count": len(leaked_concepts),
        "leaked_forbidden_concepts": leaked_concepts,
        "leaked_forbidden_question_types_count": len(leaked_types),
        "leaked_forbidden_question_types": leaked_types,
        "passed": not leaked_concepts and not leaked_types,
    }
