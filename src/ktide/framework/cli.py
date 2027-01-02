"""Unified CLI for K-TIDE data governance, decontamination, blind grading, and benchmark prep.

Usage:
    uv run python -m ktide.framework build
    uv run python -m ktide.framework status [--role dev_eval]
    uv run python -m ktide.framework audit --train <qa.jsonl ...> [--dice 0.60]
    uv run python -m ktide.framework grade --suite dev_course_noncalc_1228 --out <dir> \\
        --run modelA=<pred.json> modelB=<pred.json>
    uv run python -m ktide.framework compare --scores <claude.json> --suite <suite_id> \\
        --model-a K_PA_e8 --model-b K_TIDE_Soup_ABR [--tost-margin 3.0]
    uv run python -m ktide.framework prepare-external --benchmark <ext_questions.json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ktide.framework.decontamination import (
    DEFAULT_DICE_THRESHOLD,
    check_holdout_boundaries,
    deduplicate_training_rows,
    scan_overlap,
)
from ktide.framework.external_benchmark import (
    validate_external_predictions,
    verify_adr0001_model_package,
    verify_external_benchmark_independence,
)
from ktide.framework.grading import load_predictions_file, run_blind_pool_grading
from ktide.framework.reorganize import build_canonical_repository
from ktide.framework.statistics import compare_models_paired
from ktide.framework.taxonomy import NEWTYPE_HELD_OUT_TYPES, DatasetRole
from ktide.professor import REPO_ROOT


def _load_manifest(canon: Path) -> dict:
    m_path = canon / "MANIFEST.json"
    if not m_path.is_file():
        raise SystemExit(
            f"Canonical manifest missing at {m_path}. Run `python -m ktide.framework build` first."
        )
    return json.loads(m_path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def cmd_build(args: argparse.Namespace) -> int:
    summary = build_canonical_repository(args.root)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    canon = args.root / "data_private/canonical"
    manifest = _load_manifest(canon)
    rows = []
    for ds in manifest["datasets"]:
        if args.role and ds["role"] != args.role:
            continue
        contam = ds.get("contamination_summary", {})
        rows.append(
            {
                "dataset_id": ds["dataset_id"],
                "role": ds["role"],
                "exposure": ds["exposure_status"],
                "n_rows": ds["n_rows"],
                "concepts": ds["distinct_concepts"],
                "flagged_dice06": contam.get("flagged_dice_count", 0),
                "sha12": ds["sha256"][:12],
            }
        )
    print(
        json.dumps(
            {
                "generated_at": manifest["generated_at"],
                "concepts_total": manifest["concepts_summary"]["total_concepts"],
                "historical_runs_indexed": manifest["historical_runs_indexed"],
                "datasets": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    canon = args.root / "data_private/canonical"
    manifest = _load_manifest(canon)
    train_rows = []
    for p in args.train:
        for idx, r in enumerate(_read_jsonl(p)):
            train_rows.append(
                {
                    "row_id": str(r.get("row_id") or r.get("qa_id") or r.get("id") or idx),
                    "question": str(r.get("question") or r.get("question_ko") or ""),
                    "answer": str(r.get("answer") or r.get("answer_preserved_ko") or ""),
                    "concept_id": r.get("concept_id"),
                    "raw_question_type": r.get("raw_question_type") or r.get("question_type"),
                    "source_component": p.stem,
                }
            )
    _, dedup_rep = deduplicate_training_rows(train_rows)
    holdout_rep = check_holdout_boundaries(
        train_rows, forbidden_question_types=set(NEWTYPE_HELD_OUT_TYPES)
    )
    suite_reports = {}
    failed = (
        dedup_rep["exact_duplicate_qa_dropped_count"] > 0
        or dedup_rep["conflicting_answer_dropped_count"] > 0
        or not holdout_rep["passed"]
    )
    protected_roles = {
        DatasetRole.DEV_EVAL.value,
        DatasetRole.SEALED_HOLDOUT.value,
        DatasetRole.RETIRED_HOLDOUT.value,
    }
    for ds in manifest["datasets"]:
        if ds["role"] not in protected_roles:
            continue
        eval_items = _read_jsonl(canon / ds["canonical_path"])
        ov = scan_overlap(train_rows, eval_items, dice_threshold=args.dice)
        suite_reports[ds["dataset_id"]] = {
            "role": ds["role"],
            "n_target": ov["n_target"],
            "exact_question_matches": ov["exact_question_matches"],
            "flagged_dice_count": ov["flagged_dice_count"],
            "max_dice": ov["max_dice"],
        }
        # Retired Dev3 sealed has 1 historical item at 0.634; block new leaks on active/sealed
        if (
            ds["role"] in (DatasetRole.DEV_EVAL.value, DatasetRole.SEALED_HOLDOUT.value)
            and ov["flagged_dice_count"] > 0
        ):
            failed = True

    out = {
        "training_rows": len(train_rows),
        "dice_threshold": args.dice,
        "internal_exact_duplicates": dedup_rep["exact_duplicate_qa_dropped_count"],
        "internal_conflicting_answers": dedup_rep["conflicting_answer_dropped_count"],
        "holdout_boundaries": holdout_rep,
        "benchmark_overlaps": suite_reports,
        "passed": not failed,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["passed"] else 1


def cmd_grade(args: argparse.Namespace) -> int:
    canon = args.root / "data_private/canonical"
    manifest = _load_manifest(canon)
    ds_entry = next((d for d in manifest["datasets"] if d["dataset_id"] == args.suite), None)
    if not ds_entry:
        raise SystemExit(f"Unknown canonical suite_id: {args.suite!r}")
    items = _read_jsonl(canon / ds_entry["canonical_path"])
    preds_by_model: dict[str, dict[str, str]] = {}
    for spec in args.run:
        if "=" not in spec:
            raise SystemExit(f"Expected MODEL=PATH_TO_PREDICTIONS_JSON, got {spec!r}")
        m_name, p_str = spec.split("=", 1)
        preds_by_model[m_name] = load_predictions_file(Path(p_str))

    summary = run_blind_pool_grading(
        items,
        preds_by_model,
        args.out,
        backends=tuple(args.backends),
        batch_size=args.batch_size,
        workers=args.workers,
        seed=args.seed,
        role=DatasetRole(ds_entry["role"]),
        allow_unseal=args.allow_unseal,
        unseal_reason=args.unseal_reason,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    canon = args.root / "data_private/canonical"
    manifest = _load_manifest(canon)
    ds_entry = next((d for d in manifest["datasets"] if d["dataset_id"] == args.suite), None)
    if not ds_entry:
        raise SystemExit(f"Unknown canonical suite_id: {args.suite!r}")
    items = _read_jsonl(canon / ds_entry["canonical_path"])
    if args.exclude_calc:
        items = [it for it in items if not it.get("is_calculation")]
    valid_ids = {it["item_id"] for it in items}
    item_to_concept = {it["item_id"]: it.get("primary_concept_id") or "" for it in items}

    out = {"suite": args.suite, "exclude_calc": args.exclude_calc, "judges": {}}
    for label, s_path in [
        ("primary", args.scores),
        *([("secondary", args.scores_b)] if args.scores_b else []),
    ]:
        raw = json.loads(s_path.read_text(encoding="utf-8"))
        sa = {k: int(v) for k, v in raw[args.model_a].items() if k in valid_ids}
        sb = {k: int(v) for k, v in raw[args.model_b].items() if k in valid_ids}
        out["judges"][label] = compare_models_paired(
            sa,
            sb,
            item_to_concept,
            equivalence_margin_pp=args.tost_margin,
        )
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_prepare_external(args: argparse.Namespace) -> int:
    canon = args.root / "data_private/canonical"
    default_train = canon / "corpora/train/targeted_e27_v100_clean.jsonl"
    if not default_train.is_file():
        default_train = canon / "corpora/train/course_kpa_v2_0_clean.jsonl"
    train_paths = args.train_corpora or ([default_train] if default_train.is_file() else [])

    report: dict = {}
    if args.model_dir:
        report["adr0001_package_check"] = verify_adr0001_model_package(args.model_dir)
    if args.benchmark and train_paths:
        report["independence_check"] = verify_external_benchmark_independence(
            args.benchmark, train_paths
        )
    if args.benchmark and args.predictions:
        report["predictions_validation"] = validate_external_predictions(
            args.benchmark, args.predictions
        )
    if args.receipt_out:
        args.receipt_out.parent.mkdir(parents=True, exist_ok=True)
        args.receipt_out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    ok = all(
        [
            report.get("adr0001_package_check", {}).get("passed", True),
            report.get("predictions_validation", {}).get("valid_for_submission", True),
        ]
    )
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m ktide.framework")
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("build", help="Materialize data_private/canonical/ registries and clean splits")

    p_st = sub.add_parser("status", help="Show canonical dataset inventory, roles, and hashes")
    p_st.add_argument("--role", default=None)

    p_au = sub.add_parser("audit", help="Audit training files for duplicates and benchmark leakage")
    p_au.add_argument("--train", type=Path, nargs="+", required=True)
    p_au.add_argument("--dice", type=float, default=DEFAULT_DICE_THRESHOLD)

    p_gr = sub.add_parser("grade", help="Run canonical blind dual-judge 0/1/2 pool evaluation")
    p_gr.add_argument("--suite", required=True)
    p_gr.add_argument("--out", type=Path, required=True)
    p_gr.add_argument("--run", nargs="+", required=True, help="MODEL=PATH_TO_PREDICTIONS_JSON")
    p_gr.add_argument(
        "--backends", nargs="+", default=["claude", "codex"], choices=["claude", "codex"]
    )
    p_gr.add_argument("--batch-size", type=int, default=40)
    p_gr.add_argument("--workers", type=int, default=4)
    p_gr.add_argument("--seed", type=int, default=42)
    p_gr.add_argument("--allow-unseal", action="store_true")
    p_gr.add_argument("--unseal-reason", default="")

    p_cm = sub.add_parser("compare", help="Paired concept-cluster bootstrap, sign test, and TOST")
    p_cm.add_argument("--suite", required=True)
    p_cm.add_argument("--scores", type=Path, required=True)
    p_cm.add_argument("--scores-b", type=Path, default=None)
    p_cm.add_argument("--model-a", required=True)
    p_cm.add_argument("--model-b", required=True)
    p_cm.add_argument("--tost-margin", type=float, default=None)
    p_cm.add_argument("--exclude-calc", action="store_true", default=True)

    p_ex = sub.add_parser(
        "prepare-external", help="Pre-flight ADR-0001 & independence check for Korean NLP Benchmark"
    )
    p_ex.add_argument("--benchmark", type=Path, default=None)
    p_ex.add_argument("--model-dir", type=Path, default=None)
    p_ex.add_argument("--predictions", type=Path, default=None)
    p_ex.add_argument("--train-corpora", type=Path, nargs="*", default=None)
    p_ex.add_argument("--receipt-out", type=Path, default=None)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dispatch = {
        "build": cmd_build,
        "status": cmd_status,
        "audit": cmd_audit,
        "grade": cmd_grade,
        "compare": cmd_compare,
        "prepare-external": cmd_prepare_external,
    }
    return dispatch[args.command](args)
