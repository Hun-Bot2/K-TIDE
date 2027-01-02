# ruff: noqa: E501
"""Materialize the canonical, leak-audited data and evaluation hierarchy under `data_private/canonical/`.

Preserves 100% of original data, historical runs, and E01-E30 experiment directories untouched
at their legacy paths so all 179 historical scripts and `data_private/experiments/index.py`
continue to run without modification, while establishing a single authoritative source of truth
for future model optimization and Korean NLP Benchmark evaluation.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ktide.framework.concepts import (
    E29_DOMAIN_TO_CANONICAL,
    MYTEST_TOPIC_TO_DOMAIN,
    build_alias_lookup,
    build_concept_registry,
    normalize_concept_key,
)
from ktide.framework.decontamination import (
    DEFAULT_DICE_THRESHOLD,
    build_clean_train_val_split,
    check_holdout_boundaries,
    deduplicate_training_rows,
    scan_overlap,
)
from ktide.framework.statistics import compare_models_paired, inter_grader_agreement
from ktide.framework.taxonomy import (
    NEWTYPE_HELD_OUT_TYPES,
    CanonicalConcept,
    CanonicalEvalItem,
    CanonicalTrainRow,
    DatasetManifest,
    DatasetRole,
    ExposureStatus,
    GradingRegime,
    classify_question_type,
)
from ktide.professor import REPO_ROOT, load_professor_notebook
from ktide.train.data import add_extra, load_qa, split_rows


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    return _sha256(path)


def _write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return _sha256(path)


def _source_ref(root: Path, path: Path) -> dict[str, str]:
    return {"path": str(path.relative_to(root)), "sha256": _sha256(path)}


def _normalize_train_rows(
    raw_rows: list[dict[str, Any]],
    source_component: str,
    registry: dict[str, CanonicalConcept],
) -> list[dict[str, Any]]:
    out = []
    for idx, r in enumerate(raw_rows):
        rid = str(r.get("id") or r.get("qa_id") or f"{source_component}-{idx:05d}")
        cid = r.get("concept_id")
        norm_cid = normalize_concept_key(cid) if cid else None
        if norm_cid and norm_cid not in registry and cid in registry:
            norm_cid = cid
        concept = registry.get(norm_cid or "") if norm_cid else None
        qtype = r.get("question_type")
        fam, diff = classify_question_type(qtype)
        row = CanonicalTrainRow(
            row_id=rid,
            question=r["question"].strip(),
            answer=r["answer"].strip(),
            concept_id=norm_cid,
            concept_ids=[norm_cid] if norm_cid else [],
            domain_id=concept.domain_id if concept else None,
            raw_question_type=qtype,
            question_family=fam,
            difficulty=diff,
            source_component=source_component,
            source_qa_id=r.get("source_qa_id"),
            provenance="programmatic_calc" if source_component == "calc" else "teacher_grounded",
        )
        out.append(row.model_dump(mode="json"))
    return out


def _match_concepts_from_tags_or_text(
    explicit_tags: list[str],
    question: str,
    registry: dict[str, CanonicalConcept],
    alias_lookup: dict[str, str],
) -> tuple[list[str], str]:
    matched: list[str] = []
    for tag in explicit_tags:
        nt = normalize_concept_key(tag) if tag.isascii() else tag.replace(" ", "").lower()
        if nt in registry:
            matched.append(nt)
        elif nt in alias_lookup:
            matched.append(alias_lookup[nt])
    if matched:
        dedup = list(dict.fromkeys(matched))
        prov = (
            "explicit"
            if all(normalize_concept_key(t) in registry for t in explicit_tags if t)
            else "alias_matched"
        )
        return dedup, prov

    # Deterministic surface-term scan on question only when unambiguous
    q_low = question.lower()
    hits: list[str] = []
    for cid, c in registry.items():
        if not c.in_course_249:
            continue
        en = c.canonical_term_en.lower()
        if len(en) >= 4 and en in q_low:
            hits.append(cid)
        elif c.ko_name and len(c.ko_name) >= 3 and c.ko_name in question:
            hits.append(cid)
    if hits:
        return list(dict.fromkeys(hits))[:3], "alias_matched"
    return [], "unmapped"


def _build_manifest_for_eval(
    dataset_id: str,
    rel_path: str,
    sha: str,
    role: DatasetRole,
    exposure: ExposureStatus,
    version: str,
    items: list[dict[str, Any]],
    registry: dict[str, CanonicalConcept],
    sources: list[dict[str, str]],
    permitted: list[str],
    forbidden: list[str],
    contam_summary: dict[str, Any],
    notes: str,
) -> DatasetManifest:
    cids = {c for it in items for c in it.get("concept_ids", []) if c}
    tiers = Counter(registry[c].tier for c in cids if c in registry)
    fams = Counter(str(it.get("question_family", "unclassified")) for it in items)
    diffs = Counter(str(it.get("difficulty", "intermediate")) for it in items)
    return DatasetManifest(
        dataset_id=dataset_id,
        canonical_path=rel_path,
        role=role,
        exposure_status=exposure,
        version=version,
        n_rows=len(items),
        sha256=sha,
        distinct_concepts=len(cids),
        concept_tiers=dict(sorted(tiers.items())),
        question_families=dict(sorted(fams.items())),
        difficulty_tiers=dict(sorted(diffs.items())),
        source_files=sources,
        permitted_uses=permitted,
        forbidden_uses=forbidden,
        contamination_summary=contam_summary,
        notes=notes,
    )


def _build_manifest_for_train(
    dataset_id: str,
    rel_path: str,
    sha: str,
    role: DatasetRole,
    version: str,
    rows: list[dict[str, Any]],
    registry: dict[str, CanonicalConcept],
    sources: list[dict[str, str]],
    permitted: list[str],
    forbidden: list[str],
    contam_summary: dict[str, Any],
    notes: str,
) -> DatasetManifest:
    cids = {r.get("concept_id") for r in rows if r.get("concept_id")}
    tiers = Counter(registry[c].tier for c in cids if c in registry)
    fams = Counter(str(r.get("question_family", "unclassified")) for r in rows)
    diffs = Counter(str(r.get("difficulty", "intermediate")) for r in rows)
    return DatasetManifest(
        dataset_id=dataset_id,
        canonical_path=rel_path,
        role=role,
        exposure_status=ExposureStatus.NOT_APPLICABLE,
        version=version,
        n_rows=len(rows),
        sha256=sha,
        distinct_concepts=len(cids),
        concept_tiers=dict(sorted(tiers.items())),
        question_families=dict(sorted(fams.items())),
        difficulty_tiers=dict(sorted(diffs.items())),
        source_files=sources,
        permitted_uses=permitted,
        forbidden_uses=forbidden,
        contamination_summary=contam_summary,
        notes=notes,
    )


def _build_historical_evaluation_ledger(
    repo_root: Path,
    dev3_items: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Index all historical prediction runs and compute methodologically valid Regime D comparisons."""
    priv = repo_root / "data_private"

    # 1. Index all prediction runs across top-level `runs/` and `data_private/`
    run_records: list[dict[str, Any]] = []
    for base_label, base_dir in (("runs", repo_root / "runs"), ("data_private", priv)):
        if not base_dir.is_dir():
            continue
        for pred_file in sorted(base_dir.rglob("predictions.json")):
            if "archive/" in str(pred_file) or "canonical/" in str(pred_file):
                continue
            rdir = pred_file.parent
            preds = json.loads(pred_file.read_text(encoding="utf-8"))
            cfg = (
                json.loads((rdir / "config.json").read_text(encoding="utf-8"))
                if (rdir / "config.json").is_file()
                else {}
            )
            grade_files = sorted(
                f.name
                for f in rdir.glob("*.json")
                if f.name.startswith(("eval_", "judge_", "metrics"))
            )
            run_records.append(
                {
                    "location_group": base_label,
                    "run_dir": str(rdir.relative_to(repo_root)),
                    "n_predictions": len(preds),
                    "first_question_id": preds[0].get("question_id") if preds else None,
                    "format_policy": cfg.get("inference", {}).get(
                        "format_policy", "legacy_or_unset"
                    ),
                    "local_grade_files": grade_files,
                }
            )

    runs_index = {
        "total_runs_indexed": len(run_records),
        "top_level_runs_count": sum(r["location_group"] == "runs" for r in run_records),
        "data_private_runs_count": sum(r["location_group"] == "data_private" for r in run_records),
        "runs": run_records,
    }

    # 2. Formal catalog of grading regimes and cross-regime comparability rules
    regimes_catalog = {
        "canonical_regime": GradingRegime.REGIME_D_CANONICAL_POOL_BLIND_0_1_2.value,
        "regimes": {
            GradingRegime.REGIME_A_PROFESSOR_RUBRIC_1_5.value: {
                "scale": "1-5 integer on Accuracy, Relevance, Constraints (unreferenced)",
                "blinding": "single-run unblinded call",
                "experiments": ["E01", "E02", "E03", "E04", "public10/11"],
                "comparable_with": [GradingRegime.REGIME_A_PROFESSOR_RUBRIC_1_5.value],
                "limitation": "No reference answer or key points; high run-to-run variance (7/11 items shifted on B0 re-test).",
            },
            GradingRegime.REGIME_B_SINGLE_RUN_REF_VERDICT.value: {
                "scale": "correct (1.0) / partial (0.5) / incorrect (0.0) with reference & key_points",
                "blinding": "single-run unblinded batch=20 (`ktide.evalset.score`)",
                "experiments": ["E02", "E05", "E06", "E07", "E08", "E09", "E10"],
                "comparable_with": [
                    "Within same judge backend (codex vs claude) and key_points version (v1 vs v1_1) ONLY"
                ],
                "limitation": "Judge backend switched from Codex (E02-E06) to Claude (E07-E10); evaluated primarily on contaminated `eval_v1` and overused `Gold QA 120`.",
            },
            GradingRegime.REGIME_C_MANUAL_SESSION_BLIND_0_1_2.value: {
                "scale": "0 / 1 / 2 integer",
                "blinding": "blind multi-model manual Claude session on Dev2 (1,065 answers)",
                "experiments": ["E14", "E15 (Dev2 & 4-set merge check)"],
                "comparable_with": [GradingRegime.REGIME_C_MANUAL_SESSION_BLIND_0_1_2.value],
                "limitation": "Calibration showed +10.1%p higher full-credit leniency (479 vs 371 on 1,065 Dev2 items) than automated Regime D; NEVER mix absolute rates with Regime D.",
            },
            GradingRegime.REGIME_D_CANONICAL_POOL_BLIND_0_1_2.value: {
                "scale": "0 / 1 / 2 integer (headline = full-credit score==2 rate)",
                "blinding": "multi-model deduplicated `(qid, answer)` pool, randomized batch=40 distinct questions",
                "judges": ["claude (`claude-opus-5-5`)", "codex (`gpt-6.3-astra` low)"],
                "experiments": [
                    "E15",
                    "E16",
                    "E17",
                    "E18",
                    "E20",
                    "E23",
                    "E24",
                    "E27",
                    "E28",
                    "E29",
                ],
                "comparable_with": [
                    "Regime D runs on the exact same item subset; cross-session comparisons must check 240-pair drift anchors or co-grade in same pool (as in E28)."
                ],
                "limitation": "Single human developer audit (36 items: 33/36 agreement with Claude & Gemini); multi-rater human calibration still pending.",
            },
        },
    }

    # 3. Recompute canonical Regime D leaderboard directly from stored raw grade files
    item_to_concept = {it["item_id"]: it["primary_concept_id"] or "" for it in dev3_items}
    noncalc_ids = {it["item_id"] for it in dev3_items if not it["is_calculation"]}
    calc_ids = {it["item_id"] for it in dev3_items if it["is_calculation"]}

    d3_claude_path = priv / "evalset/dev3/scores_auto_claude_l256.json"
    d3_codex_path = priv / "evalset/dev3/scores_auto_codex_l256.json"
    svd_claude_path = priv / "research/svd_rank/scores_f1_claude.json"
    svd_codex_path = priv / "research/svd_rank/scores_f1_codex.json"
    sealed1_path = priv / "evalset/dev3/scores_sealed_claude.json"
    sealed2_path = priv / "evalset/dev3/scores_sealed_claude2.json"
    e31_stats_path = priv / "research/target90/report_2026-12-31_best-model/stats.json"

    ledger: dict[str, Any] = {
        "regime": GradingRegime.REGIME_D_CANONICAL_POOL_BLIND_0_1_2.value,
        "dev3_dev_1330_all": {},
        "dev3_dev_1228_noncalc": {},
        "dev3_dev_102_calc_limitation": {},
        "key_paired_comparisons_dev3_1330": {},
        "inter_judge_agreement_dev3_1330": {},
        "retired_holdout_dev3_sealed_1334_claude_only": {},
        "post_submission_e27_e28_trajectory": {},
    }

    if (
        d3_claude_path.is_file()
        and d3_codex_path.is_file()
        and svd_claude_path.is_file()
        and svd_codex_path.is_file()
    ):
        sc_cl = json.loads(d3_claude_path.read_text(encoding="utf-8"))
        sc_cx = json.loads(d3_codex_path.read_text(encoding="utf-8"))
        sv_cl = json.loads(svd_claude_path.read_text(encoding="utf-8"))
        sv_cx = json.loads(svd_codex_path.read_text(encoding="utf-8"))

        models_cl = {
            "Base_Qwen_1_5B": sv_cl["base"],
            "Base_Qwen_7B": sv_cl["q7b"],
            "A0_K_FFT_G1": sv_cl["a0"],
            "K_RF": sc_cl["R"],
            "K_PA_e8": sc_cl["A_e8"],
            "K_CFT_e1": sc_cl["B_e1"],
            "K_TIDE_Soup_ABR": sc_cl["ABR"],
            "K_LoRA256": sc_cl["L256"],
            "K_ETA_dev_overfit": sc_cl["E_e1"],
        }
        models_cx = {
            "Base_Qwen_1_5B": sv_cx["base"],
            "Base_Qwen_7B": sv_cx["q7b"],
            "A0_K_FFT_G1": sv_cx["a0"],
            "K_RF": sc_cx["R"],
            "K_PA_e8": sc_cx["A_e8"],
            "K_CFT_e1": sc_cx["B_e1"],
            "K_TIDE_Soup_ABR": sc_cx["ABR"],
            "K_LoRA256": sc_cx["L256"],
        }

        for m_name, g_cl in models_cl.items():
            g_cx = models_cx.get(m_name)
            ledger["dev3_dev_1330_all"][m_name] = {
                "claude_full_credit": sum(v == 2 for v in g_cl.values()),
                "claude_pct": round(100.0 * sum(v == 2 for v in g_cl.values()) / len(g_cl), 2),
                "codex_full_credit": sum(v == 2 for v in g_cx.values()) if g_cx else None,
                "codex_pct": round(100.0 * sum(v == 2 for v in g_cx.values()) / len(g_cx), 2)
                if g_cx
                else None,
                "note": "Dev3 dev used to select K-ETA error concepts (optimistically biased)"
                if m_name == "K_ETA_dev_overfit"
                else "",
            }
            nc_cl = {k: v for k, v in g_cl.items() if k in noncalc_ids}
            nc_cx = {k: v for k, v in g_cx.items() if k in noncalc_ids} if g_cx else None
            ledger["dev3_dev_1228_noncalc"][m_name] = {
                "claude_full_credit": sum(v == 2 for v in nc_cl.values()),
                "claude_pct": round(100.0 * sum(v == 2 for v in nc_cl.values()) / len(nc_cl), 2),
                "codex_full_credit": sum(v == 2 for v in nc_cx.values()) if nc_cx else None,
                "codex_pct": round(100.0 * sum(v == 2 for v in nc_cx.values()) / len(nc_cx), 2)
                if nc_cx
                else None,
            }
            ca_cl = {k: v for k, v in g_cl.items() if k in calc_ids}
            ca_cx = {k: v for k, v in g_cx.items() if k in calc_ids} if g_cx else None
            ledger["dev3_dev_102_calc_limitation"][m_name] = {
                "claude_full_credit": sum(v == 2 for v in ca_cl.values()),
                "claude_pct": round(100.0 * sum(v == 2 for v in ca_cl.values()) / len(ca_cl), 2),
                "codex_full_credit": sum(v == 2 for v in ca_cx.values()) if ca_cx else None,
                "codex_pct": round(100.0 * sum(v == 2 for v in ca_cx.values()) / len(ca_cx), 2)
                if ca_cx
                else None,
            }
            if g_cx:
                ledger["inter_judge_agreement_dev3_1330"][m_name] = inter_grader_agreement(
                    g_cl, g_cx
                )

        # Formal paired tests (including TOST at +/-3.0%p margin for K-LoRA256 vs Soup!)
        pairs = [
            ("Base_Qwen_1_5B", "K_TIDE_Soup_ABR", None),
            ("A0_K_FFT_G1", "K_TIDE_Soup_ABR", None),
            ("K_RF", "K_PA_e8", None),
            ("K_PA_e8", "K_TIDE_Soup_ABR", None),
            ("K_TIDE_Soup_ABR", "K_LoRA256", 3.0),
        ]
        for ma, mb, margin in pairs:
            key = f"{mb}_minus_{ma}"
            ledger["key_paired_comparisons_dev3_1330"][key] = {
                "claude": compare_models_paired(
                    models_cl[ma],
                    models_cl[mb],
                    item_to_concept,
                    equivalence_margin_pp=margin,
                ),
                "codex": compare_models_paired(
                    models_cx[ma],
                    models_cx[mb],
                    item_to_concept,
                    equivalence_margin_pp=margin,
                ),
            }

    if sealed1_path.is_file() and sealed2_path.is_file():
        s1 = json.loads(sealed1_path.read_text(encoding="utf-8"))
        s2 = json.loads(sealed2_path.read_text(encoding="utf-8"))
        for m_name, g in (
            ("K_TIDE_Soup_ABR", s1["ABR"]),
            ("K_ETA", s1["E_e1"]),
            ("Soup_plus_K_ETA", s2["ABR_E"]),
        ):
            ledger["retired_holdout_dev3_sealed_1334_claude_only"][m_name] = {
                "n": len(g),
                "claude_full_credit": sum(v == 2 for v in g.values()),
                "claude_pct": round(100.0 * sum(v == 2 for v in g.values()) / len(g), 2),
                "codex_full_credit": None,
                "warning": "Unsealed twice (E15/E16) and graded only by Claude; Base/A0/K-LoRA256 were never evaluated on Dev3 sealed.",
            }

    if e31_stats_path.is_file():
        st31 = json.loads(e31_stats_path.read_text(encoding="utf-8"))
        ledger["post_submission_e27_e28_trajectory"] = {
            "source_file": "data_private/research/target90/report_2026-12-31_best-model/stats.json",
            "rates_pct_with_ci95": st31.get("rates", {}),
            "verbatim_memorization_seen500_pct": st31.get("verbatim", {}),
            "note": "E28 r4_s42 (16 QAs/fact x 4 reads) and avg2 (2-seed LoRA average) lead on Dev3 60-concept slice (40.7% Claude / 37.9-38.2% Codex), while E27/E28 `probe` (1,200 items) carries same-generator inflation.",
        }

    return runs_index, regimes_catalog, ledger


def build_canonical_repository(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Materialize `data_private/canonical/` and return a high-level summary dict."""
    priv = repo_root / "data_private"
    canon = priv / "canonical"
    canon.mkdir(parents=True, exist_ok=True)

    # 1. Unified Concept Registry
    registry, concept_summary = build_concept_registry(repo_root)
    alias_lookup = build_alias_lookup(registry)
    _write_jsonl(
        canon / "concepts/concept_registry_v1.jsonl",
        [c.model_dump(mode="json") for c in registry.values()],
    )
    _write_json(canon / "concepts/summary.json", concept_summary)
    _write_json(
        canon / "concepts/domain_crosswalk_v1.json",
        {
            "mytest_12_topics_to_canonical_d01_d10": MYTEST_TOPIC_TO_DOMAIN,
            "e29_korean_domains_to_canonical": E29_DOMAIN_TO_CANONICAL,
        },
    )

    manifests: list[DatasetManifest] = []

    # 2. Training & Validation Corpora (Historical Frozen + Clean Deduplicated & Val-Isolated)
    t_root = priv / "train"
    v18 = t_root / "assignment_v1_8"
    e27_dir = priv / "experiments/E27_2026-12-29_variety-vs-repetition"
    fg_path = priv / "research/target90/factgrid/qa.jsonl"

    # Research track M1 & M3
    for ds_id, folder, ver in (
        ("train_research_m1_lecture_v1", "m1_lecture_only", "v1"),
        ("train_research_m3_cku_v1", "m3_enriched", "v1"),
    ):
        src_p = t_root / folder / "qa.jsonl"
        rows = _normalize_train_rows(load_qa([src_p], "preserved"), folder, registry)
        rel = f"corpora/train/{ds_id}.jsonl"
        sha = _write_jsonl(canon / rel, rows)
        unseen_25 = {c.concept_id for c in registry.values() if c.in_research_unseen_25}
        hb = check_holdout_boundaries(rows, forbidden_concepts=unseen_25)
        manifests.append(
            _build_manifest_for_train(
                ds_id,
                rel,
                sha,
                DatasetRole.TRAIN,
                ver,
                rows,
                registry,
                [_source_ref(repo_root, src_p)],
                ["Controlled 2x2 research track (M1-M4) training"],
                ["Main-track optimization without accounting for 25 held-out concepts"],
                {"holdout_check": hb},
                "294-row controlled research-track QA with 25 unseen CKU concepts strictly excluded.",
            )
        )

    # Historical course/main track A1, A0, K-RF, K-PA, FG60, E27
    a1_src = t_root / "assignment_v1_2/qa.jsonl"
    a1_rows = _normalize_train_rows(load_qa([a1_src], "preserved"), "v1_2", registry)
    rel_a1 = "corpora/train/course_a1_v1_2_historical.jsonl"
    sha_a1 = _write_jsonl(canon / rel_a1, a1_rows)
    manifests.append(
        _build_manifest_for_train(
            "course_a1_v1_2_historical",
            rel_a1,
            sha_a1,
            DatasetRole.TRAIN,
            "v1.2",
            a1_rows,
            registry,
            [_source_ref(repo_root, a1_src)],
            ["Historical reproduction of E03/E05 (906-row pool)"],
            ["Direct evaluation"],
            {},
            "Initial 906-row assignment QA pool covering all 199 CKU concepts.",
        )
    )

    # Reconstruct exact K-RF (v1.8) and K-PA/L256 (v2.0) historical splits
    r_base_raw, r_val_raw = split_rows(
        load_qa([v18 / "a0_conv/v1_4_qa/qa.jsonl"], "preserved"), 0.05, 42
    )
    r_components: list[tuple[str, Path]] = [
        ("v1_4_extra", v18 / "a0_conv/v1_4_extra/qa.jsonl"),
        ("v1_4_cov", v18 / "a0_conv/v1_4_cov/qa.jsonl"),
        ("v1_5", v18 / "a0_conv/v1_5/qa.jsonl"),
        ("v1_6", v18 / "a0_conv/v1_6/qa.jsonl"),
        ("calc", v18 / "calc/qa.jsonl"),
        ("public10", v18 / "public10/qa.jsonl"),
        ("v1_7", v18 / "v1_7_conv/qa.jsonl"),
    ]
    r_train_norm = _normalize_train_rows(r_base_raw, "v1_4_qa", registry)
    r_val_norm = _normalize_train_rows(r_val_raw, "v1_4_qa_val", registry)
    r_sources = [_source_ref(repo_root, v18 / "a0_conv/v1_4_qa/qa.jsonl")]

    for comp_name, comp_path in r_components:
        r_sources.append(_source_ref(repo_root, comp_path))
        kept_raw, _ = add_extra([], r_val_raw, load_qa([comp_path], "preserved"))
        r_train_norm.extend(_normalize_train_rows(kept_raw, comp_name, registry))

    rel_krf = "corpora/train/course_krf_v1_8_historical.jsonl"
    sha_krf = _write_jsonl(canon / rel_krf, r_train_norm)
    manifests.append(
        _build_manifest_for_train(
            "course_krf_v1_8_historical",
            rel_krf,
            sha_krf,
            DatasetRole.TRAIN,
            "v1.8-historical",
            r_train_norm,
            registry,
            r_sources,
            ["Historical reproduction of K-RF (E09/E15)"],
            ["New training without deduplication (contains 120 duplicate questions)"],
            {"duplicate_questions": 120, "duplicate_qa_pairs": 94},
            "Frozen historical 11,758-row rationale-first training split behind K-RF.",
        )
    )

    rel_val_hist = "corpora/val/val_v1_4_historical_45.jsonl"
    sha_val_hist = _write_jsonl(canon / rel_val_hist, r_val_norm)

    para_path = t_root / "assignment_v2_0/new_qa.jsonl"
    para_kept_raw, _ = add_extra([], r_val_raw, load_qa([para_path], "preserved"))
    kpa_train_hist = list(r_train_norm) + _normalize_train_rows(
        para_kept_raw, "paraphrase", registry
    )
    kpa_sources = [*r_sources, _source_ref(repo_root, para_path)]

    # Audit train-vs-val leakage in historical v2.0
    val_leak_v20 = scan_overlap(
        kpa_train_hist,
        r_val_norm,
        target_a_key="answer",
        target_id_key="row_id",
        dice_threshold=DEFAULT_DICE_THRESHOLD,
    )
    _write_json(canon / "quarantine/train_val_leakage_v2_0.json", val_leak_v20)

    manifests.append(
        _build_manifest_for_train(
            "val_v1_4_historical_45",
            rel_val_hist,
            sha_val_hist,
            DatasetRole.VAL_LOSS,
            "v1.4-historical",
            r_val_norm,
            registry,
            [_source_ref(repo_root, v18 / "a0_conv/v1_4_qa/qa.jsonl")],
            ["Historical reproduction of v1.4-v2.0 Trainer eval_loss logs ONLY"],
            [
                "Checkpoint selection",
                "Future training validation (contaminated by 21 exact answers & 26 near-dup questions in v2.0)",
            ],
            {
                "exact_answer_leaks_from_kpa": val_leak_v20["exact_answer_matches"],
                "near_dup_question_leaks_from_kpa": val_leak_v20["flagged_dice_count"],
            },
            "Historical 45-row validation slice (covers only 39/249 concepts and suffers from augmentation leakage).",
        )
    )

    rel_kpa_hist = "corpora/train/course_kpa_v2_0_historical.jsonl"
    sha_kpa_hist = _write_jsonl(canon / rel_kpa_hist, kpa_train_hist)
    manifests.append(
        _build_manifest_for_train(
            "course_kpa_v2_0_historical",
            rel_kpa_hist,
            sha_kpa_hist,
            DatasetRole.TRAIN,
            "v2.0-historical",
            kpa_train_hist,
            registry,
            kpa_sources,
            ["Historical reproduction of K-PA@8, K-CFT@1, K-TIDE Soup, and K-LoRA256"],
            ["New training without deduplication & clean val isolation"],
            {
                "duplicate_questions": 127,
                "duplicate_qa_pairs": 94,
                "conflicting_answer_questions": 33,
            },
            "Frozen historical 23,216-row training split behind K-TIDE Soup and K-LoRA256.",
        )
    )

    # Build CLEAN deduplicated & answer-cluster-isolated v2.0 corpus + clean stratified val_v2!
    # Combine full v2.0 pool (including the 45 historical val rows + their 212 dropped siblings)
    v20_full_pool = (
        _normalize_train_rows(
            load_qa([v18 / "a0_conv/v1_4_qa/qa.jsonl"], "preserved"), "v1_4_qa", registry
        )
        + [
            row
            for comp_name, comp_path in r_components
            for row in _normalize_train_rows(load_qa([comp_path], "preserved"), comp_name, registry)
        ]
        + _normalize_train_rows(load_qa([para_path], "preserved"), "paraphrase", registry)
    )
    v20_dedup, v20_dedup_report = deduplicate_training_rows(v20_full_pool)
    kpa_clean_train, val_clean_v2, clean_split_meta = build_clean_train_val_split(
        v20_dedup, seed=42, dice_threshold=DEFAULT_DICE_THRESHOLD
    )
    # Strip any residual Dice >= 0.60 overlap with active dev or sealed holdout questions
    protected_eval_qs: list[dict[str, Any]] = []
    if (priv / "evalset/dev3/dev3_key.json").is_file():
        for r in json.loads((priv / "evalset/dev3/dev3_key.json").read_text(encoding="utf-8")):
            if r.get("split") == "dev":
                protected_eval_qs.append({"row_id": r["id"], "question": r["question"]})
    if (e27_dir / "probe.jsonl").is_file():
        for r in _read_jsonl(e27_dir / "probe.jsonl"):
            protected_eval_qs.append({"row_id": r["qa_id"], "question": r["question_ko"]})

    def _strip_eval_overlaps(train_list: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        if not protected_eval_qs:
            return train_list, 0
        ov_rep = scan_overlap(
            protected_eval_qs,
            train_list,
            target_id_key="row_id",
            dice_threshold=DEFAULT_DICE_THRESHOLD,
        )
        drop_set = {x["target_id"] for x in ov_rep["flagged_items"]}
        return [r for r in train_list if r["row_id"] not in drop_set], len(drop_set)

    kpa_clean_train, kpa_dropped_eval = _strip_eval_overlaps(kpa_clean_train)
    clean_split_meta["dropped_active_eval_dice06"] = kpa_dropped_eval
    e21_holdout_check_v20 = check_holdout_boundaries(
        kpa_clean_train,
        forbidden_concepts={
            c.concept_id for c in registry.values() if c.in_e29_new_206 and not c.in_course_249
        },
        forbidden_question_types=set(NEWTYPE_HELD_OUT_TYPES),
    )

    rel_kpa_clean = "corpora/train/course_kpa_v2_0_clean.jsonl"
    sha_kpa_clean = _write_jsonl(canon / rel_kpa_clean, kpa_clean_train)
    rel_val_clean = "corpora/val/val_course_clean_v2.jsonl"
    sha_val_clean = _write_jsonl(canon / rel_val_clean, val_clean_v2)

    manifests.append(
        _build_manifest_for_train(
            "course_kpa_v2_0_clean",
            rel_kpa_clean,
            sha_kpa_clean,
            DatasetRole.TRAIN,
            "v2.0-clean",
            kpa_clean_train,
            registry,
            kpa_sources,
            ["Clean 249-concept base corpus for future K-TIDE training & ablations"],
            ["Evaluation"],
            {
                "deduplication": {k: v for k, v in v20_dedup_report.items() if isinstance(v, int)},
                "split": clean_split_meta,
                "holdout_check": e21_holdout_check_v20,
            },
            "Deduplicated, label-conflict-free, and strictly val-isolated (0 answer leaks, 0 Dice>=0.60 leaks) v2.0 training corpus.",
        )
    )
    manifests.append(
        _build_manifest_for_train(
            "val_course_clean_v2",
            rel_val_clean,
            sha_val_clean,
            DatasetRole.VAL_LOSS,
            "v2.0-clean",
            val_clean_v2,
            registry,
            kpa_sources,
            ["In-training token NLL / overfitting diagnostic curve monitoring ONLY"],
            [
                "Checkpoint selection (use `dev_course_noncalc_1228` task metric / dual judge instead)",
                "Data augmentation",
            ],
            {"exact_answer_leaks": 0, "near_dup_question_leaks_dice06": 0, **clean_split_meta},
            "Domain-stratified, answer-cluster-isolated validation split across all 10 domains.",
        )
    )

    # E27 / E28 v100 corpus (historical + clean deduplicated & val_v2 isolated)
    e27_dedup_report: dict[str, Any] = {}
    if (e27_dir / "new_100.jsonl").is_file():
        e27_src = e27_dir / "new_100.jsonl"
        e27_kept_raw, _ = add_extra([], r_val_raw, load_qa([e27_src], "preserved"))
        e27_hist = list(kpa_train_hist) + _normalize_train_rows(e27_kept_raw, "e27_100", registry)
        rel_e27_hist = "corpora/train/targeted_e27_v100_historical.jsonl"
        sha_e27_hist = _write_jsonl(canon / rel_e27_hist, e27_hist)
        manifests.append(
            _build_manifest_for_train(
                "targeted_e27_v100_historical",
                rel_e27_hist,
                sha_e27_hist,
                DatasetRole.TRAIN,
                "e27-v100-historical",
                e27_hist,
                registry,
                [*kpa_sources, _source_ref(repo_root, e27_src)],
                ["Historical reproduction of E27 (v100) and E28 (r4, r8, avg2)"],
                ["Evaluation"],
                {"duplicate_questions": 128, "duplicate_qa_pairs": 94},
                "Historical 35,766-row corpus (v2.0 + 12,550 FactGrid 16-QA/fact rows across 60 concepts).",
            )
        )

        # Clean E27 v100 built on top of `kpa_clean_train` and isolated against `val_clean_v2`
        e27_extra_norm = _normalize_train_rows(load_qa([e27_src], "preserved"), "e27_100", registry)
        val_v2_ans = {r["answer"].strip().lower() for r in val_clean_v2}
        e27_overlap_val = scan_overlap(
            val_clean_v2,
            e27_extra_norm,
            source_a_key="answer",
            target_a_key="answer",
            target_id_key="row_id",
            dice_threshold=DEFAULT_DICE_THRESHOLD,
        )
        blocked_e27_ids = {x["target_id"] for x in e27_overlap_val["flagged_items"]}
        e27_extra_isolated = [
            r
            for r in e27_extra_norm
            if r["row_id"] not in blocked_e27_ids and r["answer"].strip().lower() not in val_v2_ans
        ]
        e27_clean_combined, e27_dedup_report = deduplicate_training_rows(
            [*kpa_clean_train, *e27_extra_isolated]
        )
        e27_clean_combined, e27_dropped_eval = _strip_eval_overlaps(e27_clean_combined)
        rel_e27_clean = "corpora/train/targeted_e27_v100_clean.jsonl"
        sha_e27_clean = _write_jsonl(canon / rel_e27_clean, e27_clean_combined)
        manifests.append(
            _build_manifest_for_train(
                "targeted_e27_v100_clean",
                rel_e27_clean,
                sha_e27_clean,
                DatasetRole.TRAIN,
                "e27-v100-clean",
                e27_clean_combined,
                registry,
                [*kpa_sources, _source_ref(repo_root, e27_src)],
                ["Clean base corpus for E30+ model optimization (pair with `val_course_clean_v2`)"],
                ["Evaluation"],
                {
                    "deduplication": {
                        k: v for k, v in e27_dedup_report.items() if isinstance(v, int)
                    },
                    "dropped_val_v2_leaks": len(e27_extra_norm) - len(e27_extra_isolated),
                    "dropped_active_eval_dice06": e27_dropped_eval,
                },
                "Deduplicated, conflict-free, val_v2-isolated E27/E28 corpus.",
            )
        )

    if fg_path.is_file():
        fg_kept_raw, _ = add_extra([], r_val_raw, load_qa([fg_path], "preserved"))
        fg_hist = list(kpa_train_hist) + _normalize_train_rows(fg_kept_raw, "factgrid", registry)
        rel_fg = "corpora/train/targeted_fg60_v1_historical.jsonl"
        sha_fg = _write_jsonl(canon / rel_fg, fg_hist)
        manifests.append(
            _build_manifest_for_train(
                "targeted_fg60_v1_historical",
                rel_fg,
                sha_fg,
                DatasetRole.TRAIN,
                "fg60-v1-historical",
                fg_hist,
                registry,
                [*kpa_sources, _source_ref(repo_root, fg_path)],
                ["Historical reproduction of E23 (FG60)"],
                ["Active training (superseded by controlled E27/E28 variety split)"],
                {},
                "Historical 36,966-row FactGrid-60 corpus from E23.",
            )
        )

    err_path = t_root / "errnote/errnote_qa.jsonl"
    if err_path.is_file():
        err_raw = [
            {
                "id": r.get("id") or r.get("qa_id"),
                "concept_id": r.get("concept") or r.get("concept_id"),
                "question_type": r.get("type") or r.get("question_type"),
                "question": (r.get("question") or r.get("question_ko") or "").strip(),
                "answer": (r.get("answer") or r.get("answer_preserved_ko") or "").strip(),
            }
            for r in _read_jsonl(err_path)
        ]
        err_norm = _normalize_train_rows(err_raw, "errnote", registry)
        rel_err = "corpora/train/rejected_keta_errnote_v1.jsonl"
        sha_err = _write_jsonl(canon / rel_err, err_norm)
        manifests.append(
            _build_manifest_for_train(
                "rejected_keta_errnote_v1",
                rel_err,
                sha_err,
                DatasetRole.TRAIN,
                "v1-rejected",
                err_norm,
                registry,
                [_source_ref(repo_root, err_path)],
                ["Error-correction degradation research (see Research B)"],
                [
                    "Production training without balanced true-claim confirmation rows (caused -19%p true-claim drop on Dev3 sealed)"
                ],
                {},
                "Archived 1,418-row dev-error-targeted augmentation (E16 K-ETA, rejected on Dev3 sealed p=0.54).",
            )
        )

    _write_json(
        canon / "quarantine/train_internal_duplicates.json",
        {"v2_0_dedup": v20_dedup_report, "e27_v100_dedup": e27_dedup_report},
    )

    # Disambiguate `selection/gold_v1` (400 public dataset relevance items, NOT a QA benchmark!)
    gold_rel_src = priv / "selection/gold_v1/gold_items.jsonl"
    if gold_rel_src.is_file():
        grel_rows = _read_jsonl(gold_rel_src)
        rel_grel = "corpora/auxiliary_selection/public_dataset_relevance_sample_400.jsonl"
        sha_grel = _write_jsonl(canon / rel_grel, grel_rows)
        manifests.append(
            DatasetManifest(
                dataset_id="public_dataset_relevance_sample_400",
                canonical_path=rel_grel,
                role=DatasetRole.AUXILIARY_SELECTION,
                exposure_status=ExposureStatus.NOT_APPLICABLE,
                version="v1",
                n_rows=len(grel_rows),
                sha256=sha_grel,
                distinct_concepts=0,
                source_files=[_source_ref(repo_root, gold_rel_src)],
                permitted_uses=[
                    "Evaluating public HF dataset keyword/embedding selection filters (E04 `ktide.gold_eval`)"
                ],
                forbidden_uses=[
                    "Evaluating K-TIDE QA generation models (historically confused with `gold_qa_120` due to shared `gold` name)"
                ],
                notes="Stratified 400-row sample of external Hugging Face datasets used ONLY for filter precision/recall validation.",
            )
        )

    # 3. Evaluation Suites, Memorization Probes, Diagnostic/Legacy Sets, and Sealed Holdouts
    # Reference training pool for contamination tagging = K-PA v2.0 + E27 v100 union
    ref_train_for_leak = kpa_train_hist
    if (e27_dir / "new_100.jsonl").is_file():
        ref_train_for_leak = e27_hist

    all_eval_suites: dict[str, list[dict[str, Any]]] = {}

    def finalize_eval_items(
        suite_id: str,
        role: DatasetRole,
        raw_items: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        ov = scan_overlap(
            ref_train_for_leak,
            raw_items,
            dice_threshold=DEFAULT_DICE_THRESHOLD,
        )
        dice_by_id = {x["target_id"]: x["max_dice"] for x in ov["flagged_items"]}
        out_items = []
        for it in raw_items:
            iid = it["item_id"]
            if iid in dice_by_id:
                it["contaminated_kpa_dice06"] = True
                it["max_train_dice_kpa"] = dice_by_id[iid]
                if "near_dup_train_dice06" not in it["quality_flags"]:
                    it["quality_flags"].append("near_dup_train_dice06")
            it["suite_id"] = suite_id
            it["role"] = role.value
            out_items.append(CanonicalEvalItem(**it).model_dump(mode="json"))
        all_eval_suites[suite_id] = out_items
        summary = {k: v for k, v in ov.items() if k != "flagged_items"}
        summary["flagged_item_ids"] = [x["target_id"] for x in ov["flagged_items"]]
        return out_items, summary

    # 3A. Active Development Suites (`benchmarks/active_dev/`)
    d3_src = priv / "evalset/dev3/dev3_key.json"
    d3_raw = json.loads(d3_src.read_text(encoding="utf-8"))
    fg60_ids = {c.concept_id for c in registry.values() if c.in_factgrid_60}

    d3_dev_noncalc_raw, d3_dev_calc_raw, d3_sealed_raw = [], [], []
    for r in d3_raw:
        cid = r["concept"]
        c_obj = registry.get(cid)
        fam, diff = classify_question_type(r["type"])
        is_calc = r["type"] == "calc"
        flags = ["fg60_slice" if cid in fg60_ids else "rest189_slice"]
        base_item = {
            "item_id": r["id"],
            "suite_id": "",
            "role": DatasetRole.DEV_EVAL,
            "question": r["question"].strip(),
            "reference_answer": r["reference"].strip(),
            "key_points": list(r.get("key_points", [])),
            "concept_ids": [cid],
            "primary_concept_id": cid,
            "concept_mapping_provenance": "explicit",
            "domain_id": c_obj.domain_id if c_obj else None,
            "raw_question_type": r["type"],
            "question_family": fam,
            "difficulty": diff,
            "source_style": "lecture_card",
            "concept_taught_status": "taught_249",
            "is_calculation": is_calc,
            "quality_flags": flags,
            "writer": r.get("writer"),
        }
        if r["split"] == "dev":
            if is_calc:
                d3_dev_calc_raw.append(base_item)
            else:
                d3_dev_noncalc_raw.append(base_item)
        else:
            d3_sealed_raw.append(base_item)

    dev_noncalc_items, dev_noncalc_ov = finalize_eval_items(
        "dev_course_noncalc_1228", DatasetRole.DEV_EVAL, d3_dev_noncalc_raw
    )
    rel_d1228 = "benchmarks/active_dev/dev_course_noncalc_1228.jsonl"
    sha_d1228 = _write_jsonl(canon / rel_d1228, dev_noncalc_items)
    manifests.append(
        _build_manifest_for_eval(
            "dev_course_noncalc_1228",
            rel_d1228,
            sha_d1228,
            DatasetRole.DEV_EVAL,
            ExposureStatus.CLEAN_ACTIVE_DEV,
            "v1",
            dev_noncalc_items,
            registry,
            [_source_ref(repo_root, d3_src)],
            [
                "Primary active development benchmark for 249 taught concepts (fg60_280 + rest_948 slices)",
                "Checkpoint & merge selection under dual-judge Regime D",
            ],
            [
                "Training",
                "Error-targeted question synthesis on specific dev questions (remember E16 K-ETA overfit)",
                "Claiming unseen-concept or external-source generalization",
            ],
            dev_noncalc_ov,
            "1,228 non-calculation items of Dev3 dev across all 249 course concepts and 11 non-calc types (0 items with Dice>=0.60 against training).",
        )
    )

    dev_calc_items, dev_calc_ov = finalize_eval_items(
        "dev_course_calc_102", DatasetRole.DEV_EVAL, d3_dev_calc_raw
    )
    rel_dcalc = "benchmarks/active_dev/dev_course_calc_102.jsonl"
    sha_dcalc = _write_jsonl(canon / rel_dcalc, dev_calc_items)
    manifests.append(
        _build_manifest_for_eval(
            "dev_course_calc_102",
            rel_dcalc,
            sha_dcalc,
            DatasetRole.DEV_EVAL,
            ExposureStatus.CLEAN_ACTIVE_DEV,
            "v1",
            dev_calc_items,
            registry,
            [_source_ref(repo_root, d3_src)],
            ["Separate tracking of greedy arithmetic limitation (Soup = 13/102)"],
            ["Mixing into headline non-calculation target accuracy (per 2026-12-30 project rule)"],
            dev_calc_ov,
            "102 arithmetic calculation items separated from Dev3 dev.",
        )
    )

    # E29 external-source dev (397 items across 205 untaught concepts)
    e29_dir = priv / "experiments/E29_2026-12-30_source-test"
    e29_flags_path = e29_dir / "build/sets/ceiling_flags.json"
    e29_ceiling_flags: set[str] = set()
    if e29_flags_path.is_file():
        cf_obj = json.loads(e29_flags_path.read_text(encoding="utf-8"))
        for v in cf_obj.values() if isinstance(cf_obj, dict) else [cf_obj]:
            if isinstance(v, list):
                e29_ceiling_flags.update(str(x) for x in v)

    source_style_map = {"T": "textbook", "O": "official_docs", "F": "flashcard"}
    e29_dev_src = e29_dir / "build/sets/dev.json"
    if e29_dev_src.is_file():
        e29_dev_raw = []
        for r in json.loads(e29_dev_src.read_text(encoding="utf-8")):
            cid = normalize_concept_key(r["concept"])
            c_obj = registry.get(cid)
            qtype = r.get("qtype") or r.get("form")
            fam, diff = classify_question_type(qtype)
            flags = ["pending_60item_user_review_freeze"]
            if r["slot"] in e29_ceiling_flags:
                flags.append("opus_ceiling_below_2")
            e29_dev_raw.append(
                {
                    "item_id": r["slot"],
                    "suite_id": "",
                    "role": DatasetRole.DEV_EVAL,
                    "question": r["question"].strip(),
                    "reference_answer": r["answer"].strip(),
                    "key_points": [],
                    "concept_ids": [cid],
                    "primary_concept_id": cid,
                    "concept_mapping_provenance": "explicit",
                    "domain_id": c_obj.domain_id if c_obj else None,
                    "raw_question_type": qtype,
                    "question_family": fam,
                    "difficulty": diff,
                    "source_style": source_style_map.get(r.get("form", ""), r.get("form")),
                    "concept_taught_status": (
                        "taught_249" if r.get("kind") == "taught" else "untaught_external"
                    ),
                    "is_calculation": False,
                    "quality_flags": flags,
                    "writer": "codex",
                }
            )
        e29_dev_items, e29_dev_ov = finalize_eval_items(
            "dev_external_source_397", DatasetRole.DEV_EVAL, e29_dev_raw
        )
        rel_e29d = "benchmarks/active_dev/dev_external_source_397.jsonl"
        sha_e29d = _write_jsonl(canon / rel_e29d, e29_dev_items)
        manifests.append(
            _build_manifest_for_eval(
                "dev_external_source_397",
                rel_e29d,
                sha_e29d,
                DatasetRole.DEV_EVAL,
                ExposureStatus.CLEAN_ACTIVE_DEV,
                "v1-pending-review-freeze",
                e29_dev_items,
                registry,
                [_source_ref(repo_root, e29_dev_src)],
                [
                    "Active out-of-source & untaught-concept development evaluation (Textbook, Official Docs, Flashcard)",
                    "Report sensitivity excluding 5 `opus_ceiling_below_2` items alongside full 397",
                ],
                [
                    "Training on the underlying passages",
                    "Tuning training source ratios to match T/O/F counts",
                ],
                e29_dev_ov,
                "397 external-source items across 205 untaught NLP/ML concepts (Codex-written, Claude-verified; awaiting user review of REVIEW_60.csv to freeze hash).",
            )
        )

    # E27 1,200-item probe (active ablation probe, flagged same-generator bias)
    e27_probe_src = e27_dir / "probe.jsonl"
    if e27_probe_src.is_file():
        e27p_raw = []
        for r in _read_jsonl(e27_probe_src):
            cid = r["concept_id"]
            c_obj = registry.get(cid)
            fam, diff = classify_question_type(r.get("question_type"))
            e27p_raw.append(
                {
                    "item_id": r["qa_id"],
                    "suite_id": "",
                    "role": DatasetRole.DEV_EVAL,
                    "question": r["question_ko"].strip(),
                    "reference_answer": r["answer_preserved_ko"].strip(),
                    "key_points": [],
                    "concept_ids": [cid],
                    "primary_concept_id": cid,
                    "concept_mapping_provenance": "explicit",
                    "domain_id": c_obj.domain_id if c_obj else None,
                    "raw_question_type": r.get("question_type"),
                    "question_family": fam,
                    "difficulty": diff,
                    "source_style": "same_generator_factgrid",
                    "concept_taught_status": "taught_249",
                    "is_calculation": False,
                    "quality_flags": ["same_generator_as_train_opus56"],
                    "writer": "claude",
                }
            )
        e27p_items, e27p_ov = finalize_eval_items(
            "dev_fg60_same_gen_1200", DatasetRole.DEV_EVAL, e27p_raw
        )
        rel_e27p = "benchmarks/active_dev/dev_fg60_same_gen_1200.jsonl"
        sha_e27p = _write_jsonl(canon / rel_e27p, e27p_items)
        manifests.append(
            _build_manifest_for_eval(
                "dev_fg60_same_gen_1200",
                rel_e27p,
                sha_e27p,
                DatasetRole.DEV_EVAL,
                ExposureStatus.SAME_GENERATOR_BIASED,
                "v1",
                e27p_items,
                registry,
                [_source_ref(repo_root, e27_probe_src)],
                [
                    "Controlled within-FactGrid-60 extraction ablations ONLY (always pair with `dev_course_noncalc_1228` 280-item slice)"
                ],
                [
                    "Headline generalization claims (E28 proved +14.5%p same-generator inflation vs independently written Dev3 280)"
                ],
                e27p_ov,
                "1,200 unseen FactGrid-60 questions written by the same teacher model (Opus 5.6) as E27 training data.",
            )
        )

    # 3B. Memorization / Extraction Probes (`benchmarks/memorization_probes/`)
    t500_src = priv / "evalset/dev3/train500_key.json"
    if t500_src.is_file():
        t500_rows = [
            CanonicalEvalItem(
                item_id=r["question_id"],
                suite_id="probe_v2_0_train_500",
                role=DatasetRole.MEMORIZATION_PROBE,
                question=r["question"].strip(),
                reference_answer=r["answer"].strip(),
                concept_taught_status="taught_249",
                quality_flags=["intentionally_in_training_set"],
            ).model_dump(mode="json")
            for r in json.loads(t500_src.read_text(encoding="utf-8"))
        ]
        rel_t500 = "benchmarks/memorization_probes/probe_v2_0_train_500.jsonl"
        sha_t500 = _write_jsonl(canon / rel_t500, t500_rows)
        manifests.append(
            _build_manifest_for_eval(
                "probe_v2_0_train_500",
                rel_t500,
                sha_t500,
                DatasetRole.MEMORIZATION_PROBE,
                ExposureStatus.NOT_APPLICABLE,
                "v1",
                t500_rows,
                registry,
                [_source_ref(repo_root, t500_src)],
                ["Measuring training-set memorization vs unseen-question extraction gap"],
                ["Reporting as unseen test accuracy"],
                {"intentional_train_sample": True},
                "500 sampled v2.0 training QA pairs (Soup verbatim reproduction = 97%).",
            )
        )

    e27_seen_run = next((e27_dir / "results/runs/e27_seen/v25_s42").glob("*/questions.json"), None)
    if e27_seen_run and (e27_dir / "new_25.jsonl").is_file():
        n25_by_id = {r["qa_id"]: r for r in _read_jsonl(e27_dir / "new_25.jsonl")}
        seen_qs = json.loads(e27_seen_run.read_text(encoding="utf-8"))
        e27_seen_rows = []
        for q in seen_qs:
            qid = q["question_id"]
            src_r = n25_by_id.get(qid, {})
            cid = src_r.get("concept_id")
            fam, diff = classify_question_type(src_r.get("question_type"))
            e27_seen_rows.append(
                CanonicalEvalItem(
                    item_id=qid,
                    suite_id="probe_e27_train_500",
                    role=DatasetRole.MEMORIZATION_PROBE,
                    question=q["question"].strip(),
                    reference_answer=src_r.get("answer_preserved_ko", "").strip(),
                    concept_ids=[cid] if cid else [],
                    primary_concept_id=cid,
                    domain_id=registry[cid].domain_id if cid in registry else None,
                    raw_question_type=src_r.get("question_type"),
                    question_family=fam,
                    difficulty=diff,
                    concept_taught_status="taught_249",
                    quality_flags=["intentionally_in_training_set"],
                ).model_dump(mode="json")
            )
        rel_s500 = "benchmarks/memorization_probes/probe_e27_train_500.jsonl"
        sha_s500 = _write_jsonl(canon / rel_s500, e27_seen_rows)
        manifests.append(
            _build_manifest_for_eval(
                "probe_e27_train_500",
                rel_s500,
                sha_s500,
                DatasetRole.MEMORIZATION_PROBE,
                ExposureStatus.NOT_APPLICABLE,
                "v1",
                e27_seen_rows,
                registry,
                [_source_ref(repo_root, e27_dir / "new_25.jsonl")],
                [
                    "Checking training sufficiency on E27/E28/E30 FactGrid-60 training questions (`AGENTS.md` §10)"
                ],
                ["Reporting as unseen test accuracy"],
                {"intentional_train_sample": True},
                "500 taught FactGrid-60 questions shared across E27 (25/50/100%) and E28 (2/4/8 reads).",
            )
        )

    # 3C. Diagnostic & Legacy Evaluation Sets (`benchmarks/diagnostic_legacy/`)
    # Basic 120 + Clean 101 slice
    b120_src = repo_root / "My-TEST/answer_key.json"
    if b120_src.is_file():
        b120_raw = []
        for r in json.loads(b120_src.read_text(encoding="utf-8")):
            cids, prov = _match_concepts_from_tags_or_text(
                [], r["question"], registry, alias_lookup
            )
            dom = MYTEST_TOPIC_TO_DOMAIN.get(r.get("topic", ""))
            fam, diff = classify_question_type(r.get("question_type"), r.get("difficulty"))
            b120_raw.append(
                {
                    "item_id": r["id"],
                    "suite_id": "",
                    "role": DatasetRole.DIAGNOSTIC_LEGACY,
                    "question": r["question"].strip(),
                    "reference_answer": r["answer"].strip(),
                    "key_points": list(r.get("key_points", [])),
                    "concept_ids": cids,
                    "primary_concept_id": cids[0] if cids else None,
                    "concept_mapping_provenance": prov,
                    "domain_id": dom,
                    "raw_topic": r.get("topic"),
                    "raw_question_type": r.get("question_type"),
                    "question_family": fam,
                    "difficulty": diff,
                    "source_style": "user_diagnostic",
                    "concept_taught_status": "taught_249",
                    "is_calculation": fam.value == "arithmetic_calculation",
                    "quality_flags": [],
                    "writer": "user_curated",
                }
            )
        b120_items, b120_ov = finalize_eval_items(
            "diag_basic_120_full", DatasetRole.DIAGNOSTIC_LEGACY, b120_raw
        )
        rel_b120 = "benchmarks/diagnostic_legacy/diag_basic_120_full.jsonl"
        sha_b120 = _write_jsonl(canon / rel_b120, b120_items)
        manifests.append(
            _build_manifest_for_eval(
                "diag_basic_120_full",
                rel_b120,
                sha_b120,
                DatasetRole.DIAGNOSTIC_LEGACY,
                ExposureStatus.CONTAMINATED_LEGACY,
                "v1",
                b120_items,
                registry,
                [_source_ref(repo_root, b120_src)],
                ["Historical comparison with A0, K-RF, K-PA, Soup"],
                [
                    "Unfiltered generalization claims (19/120 items have Dice>=0.60 with training data, max 0.895; BASIC-003 is exact duplicate of eval_v1_test_seen)"
                ],
                b120_ov,
                "Full 120-item Basic diagnostic set with canonical D01-D10 domain crosswalk and contamination flags.",
            )
        )
        b_clean = [it for it in b120_items if not it["contaminated_kpa_dice06"]]
        for it in b_clean:
            it["suite_id"] = "diag_basic_clean"
        rel_bclean = "benchmarks/diagnostic_legacy/diag_basic_clean.jsonl"
        sha_bclean = _write_jsonl(canon / rel_bclean, b_clean)
        manifests.append(
            _build_manifest_for_eval(
                "diag_basic_clean",
                rel_bclean,
                sha_bclean,
                DatasetRole.DIAGNOSTIC_LEGACY,
                ExposureStatus.OVERUSED_SELECTION,
                "v1-clean",
                b_clean,
                registry,
                [_source_ref(repo_root, b120_src)],
                ["Decontaminated foundational-knowledge diagnostic check"],
                ["Headline holdout claims (used in Soup selection)"],
                {"removed_contaminated_items": len(b120_items) - len(b_clean)},
                f"Decontaminated {len(b_clean)}-item subset of Basic 120 (all Dice>=0.60 train overlaps removed).",
            )
        )

    # Challenge 100 + Clean non-calc slice
    c100_src = repo_root / "My-TEST/challenge100/answer_key.json"
    if c100_src.is_file():
        c100_raw = []
        for r in json.loads(c100_src.read_text(encoding="utf-8")):
            cids, prov = _match_concepts_from_tags_or_text(
                list(r.get("concepts", [])), r["question"], registry, alias_lookup
            )
            dom = MYTEST_TOPIC_TO_DOMAIN.get(r.get("topic", ""))
            fam, diff = classify_question_type(r.get("stratum"), r.get("difficulty") or "hard")
            c100_raw.append(
                {
                    "item_id": r["id"],
                    "suite_id": "",
                    "role": DatasetRole.DIAGNOSTIC_LEGACY,
                    "question": r["question"].strip(),
                    "reference_answer": r["answer"].strip(),
                    "key_points": list(r.get("key_points", [])),
                    "concept_ids": cids,
                    "primary_concept_id": cids[0] if cids else None,
                    "concept_mapping_provenance": prov,
                    "domain_id": dom,
                    "raw_topic": r.get("topic"),
                    "raw_question_type": r.get("stratum"),
                    "question_family": fam,
                    "difficulty": diff,
                    "source_style": "user_diagnostic",
                    "concept_taught_status": "taught_249",
                    "is_calculation": r.get("stratum") == "calculation",
                    "quality_flags": [],
                    "writer": "user_curated",
                }
            )
        c100_items, c100_ov = finalize_eval_items(
            "diag_challenge_100_full", DatasetRole.DIAGNOSTIC_LEGACY, c100_raw
        )
        rel_c100 = "benchmarks/diagnostic_legacy/diag_challenge_100_full.jsonl"
        sha_c100 = _write_jsonl(canon / rel_c100, c100_items)
        manifests.append(
            _build_manifest_for_eval(
                "diag_challenge_100_full",
                rel_c100,
                sha_c100,
                DatasetRole.DIAGNOSTIC_LEGACY,
                ExposureStatus.CONTAMINATED_LEGACY,
                "v1",
                c100_items,
                registry,
                [_source_ref(repo_root, c100_src)],
                ["Historical multi-concept & reasoning diagnostic traceability"],
                [
                    "Unfiltered holdout claims (4 items have Dice>=0.60 with training; used in v1.8/Soup decisions)"
                ],
                c100_ov,
                "Full 100-item Challenge diagnostic set with domain crosswalk and contamination flags.",
            )
        )
        c_clean_nc = [
            it
            for it in c100_items
            if not it["contaminated_kpa_dice06"] and not it["is_calculation"]
        ]
        for it in c_clean_nc:
            it["suite_id"] = "diag_challenge_noncalc_clean"
        rel_cclean = "benchmarks/diagnostic_legacy/diag_challenge_noncalc_clean.jsonl"
        sha_cclean = _write_jsonl(canon / rel_cclean, c_clean_nc)
        manifests.append(
            _build_manifest_for_eval(
                "diag_challenge_noncalc_clean",
                rel_cclean,
                sha_cclean,
                DatasetRole.DIAGNOSTIC_LEGACY,
                ExposureStatus.OVERUSED_SELECTION,
                "v1-noncalc-clean",
                c_clean_nc,
                registry,
                [_source_ref(repo_root, c100_src)],
                ["Clean compositional/multi-concept stress diagnostic (non-calculation)"],
                ["Headline holdout claims"],
                {"removed_calc_or_contaminated": len(c100_items) - len(c_clean_nc)},
                f"Decontaminated non-calculation subset ({len(c_clean_nc)} items) of Challenge 100.",
            )
        )

    # Legacy `eval_v1` (`dev` 156, `test_seen` 214, `test_unseen` 50), `Gold QA 120`, `Dev2 384`, `calc_exam v1/v2`, `public 11`
    rev_src = priv / "evalset/reviewed_v1.jsonl"
    kp_v11 = {
        r["item_id"]: r["key_points_ko"]
        for r in _read_jsonl(priv / "evalset/key_points_v1_1.jsonl")
    }
    pending_ids = set()
    if (priv / "evalset/pending_fixes_v1.json").is_file():
        pf = json.loads((priv / "evalset/pending_fixes_v1.json").read_text(encoding="utf-8"))
        for fx in pf.get("fixes", []):
            if isinstance(fx, dict) and fx.get("item_id"):
                pending_ids.add(fx["item_id"])

    if rev_src.is_file():
        by_sp: dict[str, list[dict[str, Any]]] = {"dev": [], "test_seen": [], "test_unseen": []}
        for r in _read_jsonl(rev_src):
            cid = r["concept_id"]
            fam, diff = classify_question_type(r.get("question_type"))
            flags = []
            if r["item_id"] in pending_ids:
                flags.append("unapplied_pending_term_fix_v1")
            if r.get("variant_group"):
                flags.append(f"variant_group:{r['variant_group']}")
            by_sp[r["split"]].append(
                {
                    "item_id": r["item_id"],
                    "suite_id": "",
                    "role": DatasetRole.DIAGNOSTIC_LEGACY,
                    "question": r["question_ko"].strip(),
                    "reference_answer": r["reference_answer_ko"].strip(),
                    "key_points": list(kp_v11.get(r["item_id"], r.get("key_points_ko", []))),
                    "required_terms": list(r.get("required_terms", [])),
                    "concept_ids": [cid],
                    "primary_concept_id": cid,
                    "concept_mapping_provenance": "explicit",
                    "domain_id": r.get("domain"),
                    "raw_question_type": r.get("question_type"),
                    "question_family": fam,
                    "difficulty": diff,
                    "source_style": "lecture_card",
                    "concept_taught_status": (
                        "research_unseen_25_but_course_seen"
                        if r["split"] == "test_unseen"
                        else "taught_249"
                    ),
                    "is_calculation": r.get("question_type") == "calculation",
                    "quality_flags": flags,
                    "writer": (
                        r["writer"].get("tool")
                        if isinstance(r.get("writer"), dict)
                        else (str(r["writer"]) if r.get("writer") else None)
                    ),
                }
            )
        for sp, note_txt in (
            (
                "dev",
                "Legacy 156-item Dev v1: 48.7% (76/156) Dice>=0.60 contaminated with A0+ training data and heavily overused.",
            ),
            (
                "test_seen",
                "Legacy 214-item test_seen v1: 53.3% (114/214) Dice>=0.60 contaminated with A0+ training data and 21 cross-split overlaps with dev v1.",
            ),
            (
                "test_unseen",
                "Legacy 50-item test_unseen v1: MISNOMER for main-track models (all 25 concepts ARE trained in A1/A0/K-RF/Soup/E27, and 50% of items have Dice>=0.60 overlap). Valid as unseen ONLY for M1-M4.",
            ),
        ):
            sid = f"legacy_eval_v1_{sp}"
            s_items, s_ov = finalize_eval_items(sid, DatasetRole.DIAGNOSTIC_LEGACY, by_sp[sp])
            rel_s = f"benchmarks/diagnostic_legacy/{sid}.jsonl"
            sha_s = _write_jsonl(canon / rel_s, s_items)
            manifests.append(
                _build_manifest_for_eval(
                    sid,
                    rel_s,
                    sha_s,
                    DatasetRole.DIAGNOSTIC_LEGACY,
                    ExposureStatus.CONTAMINATED_LEGACY,
                    "v1.1",
                    s_items,
                    registry,
                    [_source_ref(repo_root, rev_src)],
                    ["Historical traceability (E02-E15) and M1-M4 2x2 research track ONLY"],
                    ["Model selection or generalization claims for any A0/v1.8/v2.0/E27+ model"],
                    s_ov,
                    note_txt,
                )
            )

    # Gold QA 120
    gqa_src = priv / "selection/gold_qa_v1/gold_qa_final.jsonl"
    if gqa_src.is_file():
        gqa_raw = []
        for r in _read_jsonl(gqa_src):
            cids = list(r.get("concepts", []))
            pcid = cids[0] if cids else None
            fam, diff = classify_question_type(r.get("type"))
            flags = [f"orig_gold_split:{r.get('split')}"]
            if r.get("touches_public_qa_concept"):
                flags.append("touches_public_qa_concept")
            gqa_raw.append(
                {
                    "item_id": r["gold_qa_id"],
                    "suite_id": "",
                    "role": DatasetRole.DIAGNOSTIC_LEGACY,
                    "question": r["question"].strip(),
                    "reference_answer": r["answer"].strip(),
                    "key_points": [],
                    "concept_ids": cids,
                    "primary_concept_id": pcid,
                    "concept_mapping_provenance": "explicit",
                    "domain_id": registry[pcid].domain_id if pcid in registry else None,
                    "raw_question_type": r.get("type"),
                    "question_family": fam,
                    "difficulty": diff,
                    "source_style": "professor_style_cku",
                    "concept_taught_status": "taught_249",
                    "is_calculation": False,
                    "quality_flags": flags,
                    "writer": "codex_user_reviewed",
                }
            )
        gqa_items, gqa_ov = finalize_eval_items(
            "legacy_gold_qa_120", DatasetRole.DIAGNOSTIC_LEGACY, gqa_raw
        )
        rel_gqa = "benchmarks/diagnostic_legacy/legacy_gold_qa_120.jsonl"
        sha_gqa = _write_jsonl(canon / rel_gqa, gqa_items)
        manifests.append(
            _build_manifest_for_eval(
                "legacy_gold_qa_120",
                rel_gqa,
                sha_gqa,
                DatasetRole.DIAGNOSTIC_LEGACY,
                ExposureStatus.OVERUSED_SELECTION,
                "v1",
                gqa_items,
                registry,
                [_source_ref(repo_root, gqa_src)],
                ["Historical traceability & human-vs-LLM judge calibration (E19)"],
                [
                    "Claiming independent final holdout status (reused across E03, E07, E08, E09, E10, E15, E19, E22 adoption checks)"
                ],
                gqa_ov,
                "120 user-reviewed professor-style QA items (no explicit key_points list; repeatedly used in model adoption gates).",
            )
        )

    # Dev2 384
    d2_src = priv / "evalset/dev2/dev2_key.jsonl"
    if d2_src.is_file():
        d2_raw = []
        for r in _read_jsonl(d2_src):
            cid = r["concept"]
            fam, diff = classify_question_type(r.get("type"))
            d2_raw.append(
                {
                    "item_id": r["id"],
                    "suite_id": "",
                    "role": DatasetRole.DIAGNOSTIC_LEGACY,
                    "question": r["question"].strip(),
                    "reference_answer": r["reference"].strip(),
                    "key_points": list(r.get("key_points", [])),
                    "concept_ids": [cid],
                    "primary_concept_id": cid,
                    "concept_mapping_provenance": "explicit",
                    "domain_id": registry[cid].domain_id if cid in registry else r.get("domain"),
                    "raw_question_type": r.get("type"),
                    "question_family": fam,
                    "difficulty": diff,
                    "source_style": "lecture_card",
                    "concept_taught_status": "taught_249",
                    "is_calculation": False,
                    "quality_flags": ["used_for_v2_0_checkpoint_and_soup_selection"],
                }
            )
        d2_items, d2_ov = finalize_eval_items(
            "legacy_dev2_384", DatasetRole.DIAGNOSTIC_LEGACY, d2_raw
        )
        rel_d2 = "benchmarks/diagnostic_legacy/legacy_dev2_384.jsonl"
        sha_d2 = _write_jsonl(canon / rel_d2, d2_items)
        manifests.append(
            _build_manifest_for_eval(
                "legacy_dev2_384",
                rel_d2,
                sha_d2,
                DatasetRole.DIAGNOSTIC_LEGACY,
                ExposureStatus.OVERUSED_SELECTION,
                "v1",
                d2_items,
                registry,
                [_source_ref(repo_root, d2_src)],
                ["Historical traceability of v2.0 checkpoint selection & Judge calibration"],
                [
                    "Unbiased post-v2.0 comparison against K-PA@8 / K-CFT@1 / Soup (which selected checkpoints on Dev2)"
                ],
                d2_ov,
                "384-item Dev2 suite (0 Dice>=0.60 leaks, retired from primary active dev in favor of larger Dev3 1,228).",
            )
        )

    # Calc exams v1 (36) & v2 (64)
    for cver in ("v1", "v2"):
        csrc = priv / f"research/v1_9/calc_exam_{cver}/items.json"
        if csrc.is_file():
            craw = []
            for r in json.loads(csrc.read_text(encoding="utf-8")):
                cids = list(r.get("concept_ids", []))
                pcid = cids[0] if cids else None
                fam, diff = classify_question_type("calculation", r.get("difficulty"))
                craw.append(
                    {
                        "item_id": r["id"],
                        "suite_id": "",
                        "role": DatasetRole.DIAGNOSTIC_LEGACY,
                        "question": r["question"].strip(),
                        "reference_answer": str(
                            r.get("reference") or r.get("answer") or ""
                        ).strip(),
                        "key_points": [],
                        "concept_ids": cids,
                        "primary_concept_id": pcid,
                        "concept_mapping_provenance": "explicit",
                        "domain_id": registry[pcid].domain_id if pcid in registry else None,
                        "raw_question_type": "calculation",
                        "question_family": fam,
                        "difficulty": diff,
                        "source_style": "programmatic_calc",
                        "concept_taught_status": "taught_249",
                        "is_calculation": True,
                        "quality_flags": [],
                    }
                )
            sid = f"diag_calc_exam_{cver}"
            citems, cov = finalize_eval_items(sid, DatasetRole.DIAGNOSTIC_LEGACY, craw)
            rel_c = f"benchmarks/diagnostic_legacy/{sid}.jsonl"
            sha_c = _write_jsonl(canon / rel_c, citems)
            manifests.append(
                _build_manifest_for_eval(
                    sid,
                    rel_c,
                    sha_c,
                    DatasetRole.DIAGNOSTIC_LEGACY,
                    ExposureStatus.OVERUSED_SELECTION,
                    cver,
                    citems,
                    registry,
                    [_source_ref(repo_root, csrc)],
                    ["Dedicated arithmetic calculation diagnostic"],
                    ["Headline non-calculation knowledge accuracy"],
                    cov,
                    f"Programmatically verified calculation stress test ({cver}, {len(citems)} items).",
                )
            )

    # Professor public 11
    nb = load_professor_notebook()
    pub_raw = [
        {
            "item_id": f"PUB{i:03d}",
            "suite_id": "",
            "role": DatasetRole.DIAGNOSTIC_LEGACY,
            "question": q.strip(),
            "reference_answer": "",
            "concept_mapping_provenance": "unmapped",
            "raw_question_type": "professor_public",
            "source_style": "professor_notebook",
            "quality_flags": ["format_exemplar_in_training"],
        }
        for i, q in enumerate(nb.questions, 1)
    ]
    pub_items, pub_ov = finalize_eval_items(
        "legacy_professor_public_11", DatasetRole.DIAGNOSTIC_LEGACY, pub_raw
    )
    rel_pub = "benchmarks/diagnostic_legacy/legacy_professor_public_11.jsonl"
    sha_pub = _write_jsonl(canon / rel_pub, pub_items)
    manifests.append(
        _build_manifest_for_eval(
            "legacy_professor_public_11",
            rel_pub,
            sha_pub,
            DatasetRole.DIAGNOSTIC_LEGACY,
            ExposureStatus.CONTAMINATED_LEGACY,
            "v1",
            pub_items,
            registry,
            [_source_ref(repo_root, nb.path)],
            ["Course notebook format/smoke verification ONLY"],
            [
                "Generalization claims (7/11 items have Dice>=0.60 variants in training data; ceiling saturated)"
            ],
            pub_ov,
            "Professor's 11 public example questions from TEST_Qwen25_SFT.ipynb.",
        )
    )

    # 3D. Retired Holdout (`benchmarks/retired_holdout/holdout_dev3_sealed_1334.jsonl`)
    d3_sealed_items, d3_sealed_ov = finalize_eval_items(
        "holdout_dev3_sealed_1334", DatasetRole.RETIRED_HOLDOUT, d3_sealed_raw
    )
    # Also flag the 13 items overlapping dev3_dev at Dice >= 0.60
    d3_dev_all = dev_noncalc_items + dev_calc_items
    d3_cross = scan_overlap(
        d3_dev_all,
        d3_sealed_items,
        source_id_key="item_id",
        target_id_key="item_id",
        dice_threshold=DEFAULT_DICE_THRESHOLD,
    )
    cross_ids = {x["target_id"] for x in d3_cross["flagged_items"]}
    for it in d3_sealed_items:
        if it["item_id"] in cross_ids:
            it["quality_flags"].append("near_dup_dev3_dev_dice06")

    rel_d3s = "benchmarks/retired_holdout/holdout_dev3_sealed_1334.jsonl"
    sha_d3s = _write_jsonl(canon / rel_d3s, d3_sealed_items)
    manifests.append(
        _build_manifest_for_eval(
            "holdout_dev3_sealed_1334",
            rel_d3s,
            sha_d3s,
            DatasetRole.RETIRED_HOLDOUT,
            ExposureStatus.UNSEALED_RETIRED,
            "v1-retired",
            d3_sealed_items,
            registry,
            [_source_ref(repo_root, d3_src)],
            [
                "Historical anchor comparison against frozen K-TIDE Soup (480/1,334 Claude) without feedback into training"
            ],
            [
                "Claiming blind untouched test status (evaluated twice in E15/E16; shares all 249 concepts + 13 Dice>=0.60 items with Dev3 dev)"
            ],
            {**d3_sealed_ov, "near_dup_with_dev3_dev_count": len(cross_ids)},
            "1,334-item Dev3 historical holdout (1,233 non-calc + 101 calc). Unsealed in Dec 18 E15/E16 evaluation.",
        )
    )

    # 3E. Strictly Sealed Internal Holdouts (`benchmarks/sealed_holdout/`)
    # Programmatically normalized without printing any text; locked in SEALED_REGISTRY.json
    sealed_locks: dict[str, Any] = {}

    for form_code, sname in (
        ("T", "sealed_source_test_T_260"),
        ("O", "sealed_source_test_O_260"),
        ("F", "sealed_source_test_F_255"),
    ):
        f_src = e29_dir / f"build/sets/final_{form_code}.json"
        if not f_src.is_file():
            continue
        f_raw = []
        for r in json.loads(f_src.read_text(encoding="utf-8")):
            cid = normalize_concept_key(r["concept"])
            c_obj = registry.get(cid)
            qtype = r.get("qtype") or form_code
            fam, diff = classify_question_type(qtype)
            flags = ["sealed_blind_holdout", "pending_60item_user_review_freeze"]
            if r["slot"] in e29_ceiling_flags:
                flags.append("opus_ceiling_below_2")
            f_raw.append(
                {
                    "item_id": r["slot"],
                    "suite_id": "",
                    "role": DatasetRole.SEALED_HOLDOUT,
                    "question": r["question"].strip(),
                    "reference_answer": r["answer"].strip(),
                    "key_points": [],
                    "concept_ids": [cid],
                    "primary_concept_id": cid,
                    "concept_mapping_provenance": "explicit",
                    "domain_id": c_obj.domain_id if c_obj else None,
                    "raw_question_type": qtype,
                    "question_family": fam,
                    "difficulty": diff,
                    "source_style": source_style_map[form_code],
                    "concept_taught_status": (
                        "taught_249" if r.get("kind") == "taught" else "untaught_external"
                    ),
                    "is_calculation": False,
                    "quality_flags": flags,
                    "writer": "codex",
                }
            )
        f_items, f_ov = finalize_eval_items(sname, DatasetRole.SEALED_HOLDOUT, f_raw)
        rel_f = f"benchmarks/sealed_holdout/{sname}.jsonl"
        sha_f = _write_jsonl(canon / rel_f, f_items)
        sealed_locks[sname] = {
            "canonical_path": rel_f,
            "canonical_sha256": sha_f,
            "raw_source_path": str(f_src.relative_to(repo_root)),
            "raw_source_sha256": _sha256(f_src),
            "n_items": len(f_items),
            "status": "sealed_pending_60item_user_review",
            "models_evaluated_count": 1,  # Opus 5.6 ceiling check only; 0 K-TIDE models evaluated
            "ktide_models_evaluated": [],
        }
        manifests.append(
            _build_manifest_for_eval(
                sname,
                rel_f,
                sha_f,
                DatasetRole.SEALED_HOLDOUT,
                ExposureStatus.CLEAN_SEALED,
                "v1-pending-review-freeze",
                f_items,
                registry,
                [_source_ref(repo_root, f_src)],
                [
                    "One-shot final pre-benchmark confirmation of cross-source robustness (requires `--allow-unseal`)"
                ],
                [
                    "Inspecting item text",
                    "Iterative hyperparameter/data tuning",
                    "Training on `test_passages.json`",
                ],
                f_ov,
                f"Sealed E29 final {source_style_map[form_code]} holdout ({len(f_items)} items: ~74% taught + ~26% untaught external concepts).",
            )
        )

    nt_src = priv / "evalset/newtype/v1_checked.json"
    if nt_src.is_file():
        slots_level = {
            r["slot"]: r.get("level")
            for r in json.loads(
                (priv / "evalset/newtype/v1_slots.json").read_text(encoding="utf-8")
            )
        }
        nt_raw = []
        for r in json.loads(nt_src.read_text(encoding="utf-8")):
            if r.get("skip") or r.get("check", {}).get("verdict") == "drop":
                continue
            cid = r["concept"]
            c_obj = registry.get(cid)
            qtype = r["type"]
            fam, diff = classify_question_type(qtype, slots_level.get(r["slot"]))
            flags = [
                "sealed_blind_holdout",
                "pending_33item_user_review_freeze",
                "type_group:H_strictly_held_out"
                if qtype in NEWTYPE_HELD_OUT_TYPES
                else "type_group:T_trainable_format",
            ]
            if r.get("check", {}).get("easy"):
                flags.append("verifier_flagged_concept_independent_easy")
            nt_raw.append(
                {
                    "item_id": r["slot"],
                    "suite_id": "",
                    "role": DatasetRole.SEALED_HOLDOUT,
                    "question": r["question"].strip(),
                    "reference_answer": r["reference"].strip(),
                    "key_points": list(r.get("key_points", [])),
                    "concept_ids": [cid],
                    "primary_concept_id": cid,
                    "concept_mapping_provenance": "explicit",
                    "domain_id": c_obj.domain_id if c_obj else None,
                    "raw_question_type": qtype,
                    "question_family": fam,
                    "difficulty": diff,
                    "source_style": "novel_format_transfer",
                    "concept_taught_status": "taught_249",
                    "is_calculation": False,
                    "quality_flags": flags,
                    "writer": "codex",
                }
            )
        nt_items, nt_ov = finalize_eval_items(
            "sealed_newtype_v1_495", DatasetRole.SEALED_HOLDOUT, nt_raw
        )
        rel_nt = "benchmarks/sealed_holdout/sealed_newtype_v1_495.jsonl"
        sha_nt = _write_jsonl(canon / rel_nt, nt_items)
        sealed_locks["sealed_newtype_v1_495"] = {
            "canonical_path": rel_nt,
            "canonical_sha256": sha_nt,
            "raw_source_path": str(nt_src.relative_to(repo_root)),
            "raw_source_sha256": _sha256(nt_src),
            "n_items": len(nt_items),
            "n_core_non_easy": sum(
                "verifier_flagged_concept_independent_easy" not in it["quality_flags"]
                for it in nt_items
            ),
            "status": "sealed_pending_33item_user_review",
            "ktide_models_evaluated": [],
        }
        manifests.append(
            _build_manifest_for_eval(
                "sealed_newtype_v1_495",
                rel_nt,
                sha_nt,
                DatasetRole.SEALED_HOLDOUT,
                ExposureStatus.CLEAN_SEALED,
                "v1-pending-review-freeze",
                nt_items,
                registry,
                [_source_ref(repo_root, nt_src)],
                [
                    "One-shot final test of format transfer across 5 trainable (T) vs 5 forbidden (H) unseen question formats"
                ],
                [
                    "Training on any H-group format (`order`, `match`, `counter`, `table`, `analogy`)",
                    "Inspecting item text before user review freeze",
                ],
                nt_ov,
                "495-item novel-question-format holdout (E21: 307 primary core items + 188 verifier-flagged easy items; 0 calculation, max train Dice 0.485).",
            )
        )

    _write_json(canon / "benchmarks/sealed_holdout/SEALED_REGISTRY.json", sealed_locks)

    # 3F. Cross-eval & Train-eval Quarantine Matrices (`quarantine/`)
    cross_eval_matrix: dict[str, Any] = {}
    suite_names = sorted(all_eval_suites.keys())
    for i, sa in enumerate(suite_names):
        if sa.startswith(("diag_basic_clean", "diag_challenge_noncalc_clean")):
            continue
        for sb in suite_names[i + 1 :]:
            if sb.startswith(("diag_basic_clean", "diag_challenge_noncalc_clean")):
                continue
            ov = scan_overlap(
                all_eval_suites[sa],
                all_eval_suites[sb],
                source_a_key="reference_answer",
                target_a_key="reference_answer",
                source_id_key="item_id",
                target_id_key="item_id",
                dice_threshold=DEFAULT_DICE_THRESHOLD,
            )
            if ov["flagged_dice_count"] > 0 or ov["exact_question_matches"] > 0:
                cross_eval_matrix[f"{sa} -> {sb}"] = {
                    k: v for k, v in ov.items() if k != "flagged_items"
                } | {"flagged_target_ids": [x["target_id"] for x in ov["flagged_items"]]}
    _write_json(canon / "quarantine/cross_eval_overlaps.json", cross_eval_matrix)

    train_eval_matrix = {
        m.dataset_id: m.contamination_summary
        for m in manifests
        if m.role
        in (
            DatasetRole.DEV_EVAL,
            DatasetRole.DIAGNOSTIC_LEGACY,
            DatasetRole.RETIRED_HOLDOUT,
            DatasetRole.SEALED_HOLDOUT,
        )
    }
    _write_json(canon / "quarantine/train_eval_contamination_matrix.json", train_eval_matrix)

    # 3G. External Korean NLP Benchmark Firewall (`benchmarks/external_korean_nlp_benchmark/`)
    ext_dir = canon / "benchmarks/external_korean_nlp_benchmark"
    _write_json(
        ext_dir / "FIREWALL_POLICY.json",
        {
            "role": DatasetRole.EXTERNAL_BENCHMARK.value,
            "exposure_status": ExposureStatus.EXTERNAL_ISOLATED.value,
            "rules": [
                "External Korean NLP Benchmark files MUST NOT be placed in `corpora/train/`, `corpora/val/`, or `benchmarks/active_dev/`.",
                "No question, reference answer, concept list, or error distribution from the external benchmark may feed back into K-TIDE training data or hyperparameter selection.",
                "Candidate K-TIDE models MUST be frozen (weights SHA-256 + ADR-0001 `generation_config.json` verified via `python -m ktide.framework prepare-external`) before any external benchmark inference runs.",
                "Post-hoc overlap between frozen K-TIDE training corpora and the external benchmark MUST be logged via `verify_external_benchmark_independence` (hashes and aggregate counts only, zero item text stored).",
            ],
        },
    )
    (ext_dir / "README.md").write_text(
        "# External Korean NLP Benchmark — Isolation Firewall\n\n"
        "This directory is the read-only intake boundary for evaluating a **frozen** K-TIDE model\n"
        "against the external Korean NLP Benchmark (developed in a separate session).\n\n"
        "## Pre-Flight & Execution Protocol\n\n"
        "1. Freeze the candidate K-TIDE model checkpoint and verify ADR-0001 compliance:\n"
        "   `uv run python -m ktide.framework prepare-external --model-dir <path> --benchmark <questions.json>`\n"
        "2. Run deterministic greedy inference via `ktide.generate --model-dir <path> --questions-file <questions.json>`.\n"
        "3. Validate prediction completeness and format compliance via `ktide.framework prepare-external --predictions <predictions.json>`.\n"
        "4. Never copy external benchmark items into training, teacher prompts, or internal development suites.\n",
        encoding="utf-8",
    )

    # 4. Historical Runs Index, Grading Regimes Catalog, & Canonical Leaderboard Ledger
    runs_index, regimes_catalog, ledger = _build_historical_evaluation_ledger(repo_root, d3_dev_all)
    _write_json(canon / "evaluations/historical_runs_index.json", runs_index)
    _write_json(canon / "evaluations/grading_regimes.json", regimes_catalog)
    _write_json(canon / "evaluations/canonical_leaderboard_ledger.json", ledger)

    # 5. Master MANIFEST.json and Private Canonical README.md
    master = {
        "schema_version": "1.0.0",
        "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "concepts_summary": concept_summary,
        "datasets_count": len(manifests),
        "datasets_by_role": dict(Counter(m.role.value for m in manifests)),
        "historical_runs_indexed": runs_index["total_runs_indexed"],
        "datasets": [m.model_dump(mode="json") for m in manifests],
    }
    _write_json(canon / "MANIFEST.json", master)

    (canon / "README.md").write_text(
        "# K-TIDE Canonical Data & Evaluation Hierarchy (`data_private/canonical/`)\n\n"
        "Generated deterministically by `uv run python -m ktide.framework build`.\n"
        "All original files under `data_private/` and `My-TEST/` remain untouched in place for\n"
        "100% backward compatibility with historical E01–E30 scripts.\n\n"
        "- `MANIFEST.json`: Cryptographic SHA-256 registry, methodological roles, concept coverage, and contamination counts.\n"
        "- `concepts/`: Unified 455-concept registry (`cku_199` + `course_expansion_50` + `external_nlp_206`) & domain crosswalk.\n"
        "- `corpora/train/`: Frozen `*_historical.jsonl` splits AND deduplicated, conflict-free, val-isolated `*_clean.jsonl` corpora for future training.\n"
        "- `corpora/val/`: `val_course_clean_v2.jsonl` (answer-cluster & Dice<0.60 isolated across 10 domains) vs `val_v1_4_historical_45.jsonl`.\n"
        "- `corpora/auxiliary_selection/`: `public_dataset_relevance_sample_400.jsonl` (disambiguated from `legacy_gold_qa_120`).\n"
        "- `benchmarks/active_dev/`: `dev_course_noncalc_1228.jsonl` (primary active dev), `dev_course_calc_102.jsonl`, `dev_external_source_397.jsonl`, `dev_fg60_same_gen_1200.jsonl`.\n"
        "- `benchmarks/memorization_probes/`: `probe_v2_0_train_500.jsonl` & `probe_e27_train_500.jsonl`.\n"
        "- `benchmarks/diagnostic_legacy/`: Full and decontaminated (`*_clean.jsonl`) diagnostic/legacy suites.\n"
        "- `benchmarks/retired_holdout/`: `holdout_dev3_sealed_1334.jsonl` (unsealed in E15/E16).\n"
        "- `benchmarks/sealed_holdout/`: `SEALED_REGISTRY.json` + blind holdouts (`sealed_source_test_T/O/F` & `sealed_newtype_v1_495`).\n"
        "- `benchmarks/external_korean_nlp_benchmark/`: Isolation firewall for the external Korean NLP Benchmark.\n"
        "- `quarantine/`: Item-level duplicate, conflicting-answer, train-val leak, and cross-eval overlap logs.\n"
        "- `evaluations/`: 312-run historical index, grading regime comparability catalog, and recomputed Regime D dual-judge leaderboard.\n",
        encoding="utf-8",
    )

    return {
        "canonical_root": str(canon.relative_to(repo_root)),
        "concepts_total": concept_summary["total_concepts"],
        "datasets_materialized": len(manifests),
        "datasets_by_role": master["datasets_by_role"],
        "historical_runs_indexed": runs_index["total_runs_indexed"],
        "kpa_clean_rows": len(kpa_clean_train),
        "val_clean_v2_rows": len(val_clean_v2),
        "cross_eval_overlap_pairs": len(cross_eval_matrix),
    }
