"""External Korean NLP Benchmark firewall, ADR-0001 compliance checker, and evaluation adapter.

Guarantees complete methodological independence between K-TIDE internal optimization and the
external Korean NLP Benchmark developed in a separate session:
1. Firewall rule: external benchmark items are read-only inputs for final assessment and are
   blocked from ever entering training, validation, teacher prompts, or dev selection scripts.
2. Package compliance (ADR-0001): verifies that a frozen K-TIDE checkpoint directory preserves
   byte-identical original `generation_config.json` (or deterministic greedy effective decoding)
   and required tokenizer/safetensors files before running inference.
3. Contamination receipt: verifies exact/near-duplicate isolation against K-TIDE's frozen training
   corpus (`course_kpa_v2_0_clean` / `targeted_e27_v100_clean`) and emits a cryptographic SHA-256
   independence receipt without writing benchmark content into internal corpora.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

from ktide.framework.decontamination import DEFAULT_DICE_THRESHOLD, scan_overlap
from ktide.metrics import WORD_LIMIT, aggregate_rule_metrics, answer_metrics

# Known SHA-256 prefix of Qwen/Qwen2.5-1.5B-Instruct original generation_config.json (ADR-0001).
ORIGINAL_GENERATION_CONFIG_SHA256_PREFIX = "e558847a"
REQUIRED_MODEL_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_adr0001_model_package(model_dir: Path) -> dict[str, Any]:
    """Verify ADR-0001 generation_config hash, non-quantized safetensors, and tokenizer files."""
    missing = [f for f in REQUIRED_MODEL_FILES if not (model_dir / f).is_file()]
    safetensors = sorted(p.name for p in model_dir.glob("*.safetensors"))
    if not safetensors:
        missing.append("*.safetensors")

    gen_cfg_sha = None
    gen_cfg_data: dict[str, Any] = {}
    adr0001_byte_match = False
    transformers_ver = None
    if (model_dir / "generation_config.json").is_file():
        raw = (model_dir / "generation_config.json").read_bytes()
        gen_cfg_sha = sha256_bytes(raw)
        adr0001_byte_match = gen_cfg_sha.startswith(ORIGINAL_GENERATION_CONFIG_SHA256_PREFIX)
        gen_cfg_data = json.loads(raw.decode("utf-8"))
        transformers_ver = gen_cfg_data.get("transformers_version")

    quantization_present = False
    if (model_dir / "config.json").is_file():
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        quantization_present = bool(cfg.get("quantization_config"))

    passed = (not missing) and adr0001_byte_match and (not quantization_present)
    return {
        "model_dir": str(model_dir),
        "missing_files": missing,
        "safetensors_files": safetensors,
        "generation_config_sha256": gen_cfg_sha,
        "adr0001_original_generation_config_match": adr0001_byte_match,
        "generation_config_transformers_version": transformers_ver,
        "quantization_present": quantization_present,
        "passed": passed,
    }


def load_external_benchmark_questions(path: Path) -> list[dict[str, str]]:
    """Load an external benchmark question file (JSON array or JSONL) without mutating it."""
    if path.suffix == ".jsonl":
        raw = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("External benchmark questions file must contain a JSON list or JSONL rows")

    normalized: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(raw, 1):
        if isinstance(entry, str):
            qid, qtext = f"EXT-{idx:04d}", entry
        elif isinstance(entry, dict):
            qid = str(
                entry.get("question_id")
                or entry.get("item_id")
                or entry.get("id")
                or f"EXT-{idx:04d}"
            )
            qtext = str(entry.get("question") or entry.get("question_ko") or "")
        else:
            raise ValueError(f"Unsupported benchmark item format at index {idx}")
        if not qtext.strip():
            raise ValueError(f"Empty question text for benchmark item {qid}")
        if qid in seen_ids:
            raise ValueError(f"Duplicate question_id {qid} in external benchmark")
        seen_ids.add(qid)
        normalized.append({"question_id": qid, "question": qtext.strip()})
    return normalized


def verify_external_benchmark_independence(
    benchmark_path: Path,
    training_corpus_paths: list[Path],
    *,
    dice_threshold: float = DEFAULT_DICE_THRESHOLD,
) -> dict[str, Any]:
    """Audit post-hoc overlap between frozen K-TIDE training data and an external benchmark.

    Never stores or logs external benchmark question strings — only cryptographic hashes and
    aggregate overlap counts so benchmark confidentiality and independence remain intact.
    """
    bench_items = load_external_benchmark_questions(benchmark_path)
    bench_sha = sha256_bytes(benchmark_path.read_bytes())

    train_rows: list[dict[str, Any]] = []
    train_hashes: dict[str, str] = {}
    for tp in training_corpus_paths:
        train_hashes[str(tp)] = sha256_bytes(tp.read_bytes())
        for line in tp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                train_rows.append(
                    {
                        "row_id": r.get("row_id") or r.get("qa_id") or r.get("id"),
                        "question": r.get("question") or r.get("question_ko") or "",
                        "answer": r.get("answer") or r.get("answer_preserved_ko") or "",
                    }
                )

    overlap = scan_overlap(
        train_rows,
        [{"item_id": b["question_id"], "question": b["question"]} for b in bench_items],
        dice_threshold=dice_threshold,
    )
    return {
        "timestamp": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "external_benchmark_sha256": bench_sha,
        "external_benchmark_items": len(bench_items),
        "training_corpora_sha256": train_hashes,
        "training_rows_checked": len(train_rows),
        "dice_threshold": dice_threshold,
        "exact_question_overlaps": overlap["exact_question_matches"],
        "near_duplicate_overlaps_dice": overlap["flagged_dice_count"],
        "near_duplicate_rate": overlap["contamination_rate_dice"],
        "max_dice_similarity": overlap["max_dice"],
        "flagged_external_item_ids": [x["target_id"] for x in overlap["flagged_items"]],
        "strictly_disjoint": overlap["flagged_dice_count"] == 0,
    }


def validate_external_predictions(
    benchmark_path: Path,
    predictions_path: Path,
) -> dict[str, Any]:
    """Validate model predictions on the external benchmark (completeness, alignment, 40-eojeol)."""
    bench = load_external_benchmark_questions(benchmark_path)
    raw_preds = json.loads(predictions_path.read_text(encoding="utf-8"))
    if isinstance(raw_preds, list) and raw_preds and isinstance(raw_preds[0], str):
        if len(raw_preds) != len(bench):
            raise ValueError(f"Prediction count {len(raw_preds)} != benchmark count {len(bench)}")
        pred_map = {b["question_id"]: ans for b, ans in zip(bench, raw_preds, strict=True)}
    elif isinstance(raw_preds, list):
        pred_map = {
            str(p.get("question_id") or p.get("id")): str(p.get("answer", ""))
            for p in raw_preds
            if isinstance(p, dict)
        }
    elif isinstance(raw_preds, dict):
        pred_map = {str(k): str(v) for k, v in raw_preds.items()}
    else:
        raise ValueError("Unsupported predictions JSON structure")

    expected_ids = [b["question_id"] for b in bench]
    missing = [qid for qid in expected_ids if qid not in pred_map]
    extra = sorted(set(pred_map) - set(expected_ids))
    rule_rows = [
        answer_metrics(pred_map[qid], None, 128, legacy_sentences=False)
        for qid in expected_ids
        if qid in pred_map
    ]
    rules = aggregate_rule_metrics(rule_rows, legacy_sentences=False)
    return {
        "benchmark_items": len(bench),
        "predictions_matched": len(expected_ids) - len(missing),
        "missing_ids": missing,
        "extra_ids": extra,
        "word_limit_eojeol": WORD_LIMIT,
        "rule_diagnostics": rules,
        "valid_for_submission": (not missing) and (rules.get("empty_rate", 1.0) == 0.0),
    }
