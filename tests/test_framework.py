"""Unit tests for `ktide.framework` using synthetic fixtures (zero private content)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ktide.evalset.split_check import check as legacy_split_check
from ktide.framework.decontamination import (
    build_clean_train_val_split,
    check_holdout_boundaries,
    deduplicate_training_rows,
    scan_overlap,
)
from ktide.framework.external_benchmark import (
    ORIGINAL_GENERATION_CONFIG_SHA256_PREFIX,
    validate_external_predictions,
    verify_adr0001_model_package,
    verify_external_benchmark_independence,
)
from ktide.framework.grading import (
    enforce_role_gate,
    pack_distinct_question_batches,
    parse_012_response,
    run_blind_pool_grading,
)
from ktide.framework.statistics import (
    compare_models_paired,
    improvement_distortion,
    inter_grader_agreement,
    summarize_suite_scores,
)
from ktide.framework.taxonomy import (
    CanonicalQuestionFamily,
    DatasetRole,
    DifficultyTier,
    classify_question_type,
)
from ktide.train.data import add_extra


def test_question_type_classification_and_difficulty():
    fam, diff = classify_question_type("definition")
    assert fam == CanonicalQuestionFamily.DEFINITION_TERMINOLOGY
    assert diff == DifficultyTier.FOUNDATIONAL

    fam_c, diff_c = classify_question_type("calc", "easy")
    assert fam_c == CanonicalQuestionFamily.ARITHMETIC_CALCULATION
    assert diff_c == DifficultyTier.OUT_OF_SCOPE_ARITHMETIC

    fam_h, diff_h = classify_question_type("analogy", "hard")
    assert fam_h == CanonicalQuestionFamily.NOVEL_TRANSFER_FORMAT
    assert diff_h == DifficultyTier.COMPOSITIONAL_HARD


def test_dice_catches_near_duplicates_that_jaccard_08_misses():
    # Synthetic pair with Dice in [0.60, 0.88] -> Dice>=0.60 flags it, Jaccard>=0.80 misses it
    src = [
        {
            "row_id": "t1",
            "question": "Self-Attention에서 Scaling 인자를 나누는 핵심 목적은?",
            "answer": "기울기 소실 방지다.",
        }
    ]
    tgt = [
        {
            "item_id": "e1",
            "question": "Self-Attention에서 Scaling 인자로 나누는 이유는 무엇인가?",
            "reference_answer": "내적 크기 조절이다.",
        }
    ]
    ov = scan_overlap(src, tgt, dice_threshold=0.60, jaccard_threshold=0.80)
    assert ov["flagged_dice_count"] == 1
    assert ov["flagged_jaccard_count"] == 0

    # Calculation items with identical template but distinct numbers should NOT be flagged as leaks
    calc_src = [
        {
            "row_id": "c1",
            "question": "정밀도가 0.8이고 재현율이 0.4일 때 F1 점수는?",
            "answer": "0.533이다.",
        }
    ]
    calc_tgt = [
        {
            "item_id": "ce1",
            "question": "정밀도가 0.5이고 재현율이 0.5일 때 F1 점수는?",
            "is_calculation": True,
        }
    ]
    ov_calc = scan_overlap(calc_src, calc_tgt, dice_threshold=0.60)
    assert ov_calc["flagged_dice_count"] == 0


def test_deduplicate_training_rows_resolves_duplicates_and_conflicts():
    rows = [
        {
            "row_id": "r1",
            "question": "LoRA의 장점은?",
            "answer": "메모리를 줄인다.",
            "source_component": "v1_4_qa",
        },
        {
            "row_id": "r2",
            "question": "LoRA의 장점은?",
            "answer": "메모리를 줄인다.",
            "source_component": "v1_4_extra",
        },
        {
            "row_id": "r3",
            "question": "BPE란 무엇인가?",
            "answer": "옛날 답이다.",
            "source_component": "v1_4_qa",
        },
        {
            "row_id": "r4",
            "question": "BPE란 무엇인가?!",
            "answer": "빈도 기반 Subword 병합 기법이다.",
            "source_component": "v1_7",
        },
    ]
    clean, report = deduplicate_training_rows(rows)
    assert len(clean) == 2
    assert report["exact_duplicate_qa_dropped_count"] == 1
    assert report["conflicting_answer_dropped_count"] == 1
    by_id = {r["row_id"]: r for r in clean}
    assert "r4" in by_id and "r3" not in by_id


def test_clean_train_val_split_isolates_answer_clusters_and_paraphrases():
    rows = []
    for d in range(3):
        for c in range(6):
            ans = f"개념 D{d}-C{c}는 입력 벡터를 정규화하여 학습 안정성을 높이는 기법이다."
            rows.append(
                {
                    "row_id": f"r-{d}-{c}-a",
                    "question": f"D{d} 영역의 개념 C{c}는 어떤 역할을 수행하는가?",
                    "answer": ans,
                    "concept_id": f"c_{d}_{c}",
                    "domain_id": f"D0{d + 1}",
                }
            )
            rows.append(
                {
                    "row_id": f"r-{d}-{c}-b",
                    "question": f"D{d} 영역의 개념 C{c}가 수행하는 핵심 역할은 무엇인가?",
                    "answer": ans,
                    "concept_id": f"c_{d}_{c}",
                    "domain_id": f"D0{d + 1}",
                }
            )
    train, val, meta = build_clean_train_val_split(rows, val_concepts_per_domain=1, max_val_rows=6)
    assert len(val) > 0 and meta["dropped_same_answer_cluster"] >= len(val)
    ov = scan_overlap(
        train, val, target_a_key="answer", target_id_key="row_id", dice_threshold=0.60
    )
    assert ov["exact_answer_matches"] == 0
    assert ov["flagged_dice_count"] == 0


def test_add_extra_strict_isolation_and_split_check_dice(tmp_path: Path):
    val = [
        {
            "id": "v1",
            "question": "Softmax 함수의 출력 합은 얼마인가?",
            "answer": "출력 확률의 합은 항상 1이다.",
        }
    ]
    extra = [
        {
            "id": "e1",
            "source_qa_id": None,
            "question": "완전히 다른 질문인가?",
            "answer": "출력 확률의 합은 항상 1이다.",
        },
        {
            "id": "e2",
            "source_qa_id": None,
            "question": "Softmax 함수의 출력값 합은 얼마인가?",
            "answer": "1이 된다.",
        },
        {
            "id": "e3",
            "source_qa_id": None,
            "question": "Dropout의 목적은 무엇인가?",
            "answer": "과적합을 방지한다.",
        },
    ]
    # Legacy default keeps all 3 because source_qa_id is None
    kept_legacy, dropped_legacy = add_extra([], val, extra, strict_isolation=False)
    assert len(kept_legacy) == 3 and dropped_legacy == 0

    # Strict isolation drops exact-answer leak e1 and Dice>=0.60 near-duplicate question e2
    kept_strict, dropped_strict = add_extra(
        [], val, extra, strict_isolation=True, dice_threshold=0.60
    )
    assert [r["id"] for r in kept_strict] == ["e3"]
    assert dropped_strict == 2

    # split_check with dice_threshold catches conflicting answers
    qa_file = tmp_path / "qa.jsonl"
    qa_file.write_text(
        json.dumps(
            {"question_ko": "같은 질문?", "answer_preserved_ko": "답 A", "concept_id": "c1"},
            ensure_ascii=False,
        )
        + "\n"
        + json.dumps(
            {"question_ko": "같은 질문?", "answer_preserved_ko": "답 B", "concept_id": "c1"},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    items = {
        "d1": {
            "item_id": "d1",
            "split": "dev",
            "question_ko": "전혀 다른 평가 문항?",
            "concept_id": "c1",
        }
    }
    rep = legacy_split_check([qa_file], items, dice_threshold=0.60)
    assert rep["training_conflicting_answer_questions"] == 1
    assert not rep["passed"]


def test_holdout_boundaries_block_forbidden_concepts_and_h_types():
    rows = [
        {"row_id": "1", "concept_id": "allowed_c", "raw_question_type": "odd"},
        {"row_id": "2", "concept_id": "external_new_c", "raw_question_type": "analogy"},
    ]
    res = check_holdout_boundaries(rows, forbidden_concepts={"external_new_c"})
    assert not res["passed"]
    assert res["leaked_forbidden_concepts"] == ["external_new_c"]
    assert res["leaked_forbidden_question_types"] == ["analogy"]


def test_statistics_paired_cluster_bootstrap_tost_and_worst_stratum():
    # 40 concepts x 2 items = 80 items; identical rates -> no difference detected
    scores_a = {f"q{i}": (2 if i % 2 == 0 else 0) for i in range(80)}
    scores_b = dict(scores_a)
    clusters = {f"q{i}": f"c{i // 2}" for i in range(80)}

    cmp_tight = compare_models_paired(
        scores_a, scores_b, clusters, equivalence_margin_pp=2.0, n_resamples=500
    )
    assert cmp_tight["difference_verdict"] == "no_difference_detected"
    assert cmp_tight["tost_equivalence"]["verdict"] == "equivalent_within_margin"

    # High between-cluster variance -> inconclusive difference, NOT equivalent within +/-2.0%p
    scores_c = {f"q{i}": (2 if (i // 2) % 2 == 0 else 0) for i in range(80)}
    scores_d = {f"q{i}": (0 if (i // 2) % 2 == 0 else 2) for i in range(80)}
    cmp_wide = compare_models_paired(
        scores_c, scores_d, clusters, equivalence_margin_pp=2.0, n_resamples=500
    )
    assert cmp_wide["difference_verdict"] == "no_difference_detected"
    assert cmp_wide["tost_equivalence"]["verdict"] == "not_equivalent_or_inconclusive"

    # Agreement & improvement distortion
    agr = inter_grader_agreement({"1": 2, "2": 1, "3": 0, "4": 2}, {"1": 2, "2": 2, "3": 0, "4": 1})
    assert agr["n_shared"] == 4
    assert agr["fpr_vs_grader1"]["num"] == 1 and agr["fnr_vs_grader1"]["num"] == 1

    dist = improvement_distortion(
        auto_a={"1": 0, "2": 0},
        auto_b={"1": 2, "2": 2},
        ref_a={"1": 0, "2": 0},
        ref_b={"1": 2, "2": 0},
        n_resamples=200,
    )
    assert dist["distortion_pp"] == pytest.approx(50.0)

    # Worst-source & calculation separation
    items = [
        {
            "item_id": "1",
            "source_style": "textbook",
            "question_family": "definition_terminology",
            "is_calculation": False,
        },
        {
            "item_id": "2",
            "source_style": "official_docs",
            "question_family": "mechanism_reason",
            "is_calculation": False,
        },
        {
            "item_id": "3",
            "source_style": "textbook",
            "question_family": "arithmetic_calculation",
            "is_calculation": True,
        },
    ]
    summ = summarize_suite_scores({"1": 2, "2": 0, "3": 0}, items, n_resamples=200)
    assert summ["headline_noncalc"]["estimate"] == pytest.approx(50.0)
    assert summ["calculation_limitation_slice"]["estimate"] == pytest.approx(0.0)
    assert summ["worst_source_style"]["source_style"] == "official_docs"
    assert summ["worst_source_style"]["rate_pct"] == 0.0


def test_blind_pool_grading_and_sealed_role_gate(tmp_path: Path):
    with pytest.raises(PermissionError):
        enforce_role_gate(DatasetRole.SEALED_HOLDOUT)

    log_p = tmp_path / "unseal.jsonl"
    enforce_role_gate(
        DatasetRole.SEALED_HOLDOUT,
        allow_unseal=True,
        unseal_reason="One-shot pre-registered final model confirmation",
        unseal_log_path=log_p,
    )
    assert log_p.is_file()

    # Distinct-question batching never places two answers for the same question in one batch
    cells = [("q1", "a1"), ("q1", "a2"), ("q1", "a3"), ("q2", "b1"), ("q3", "c1")]
    batches = pack_distinct_question_batches(cells, batch_size=2)
    for b in batches:
        qids = [q for q, _ in b]
        assert len(qids) == len(set(qids))

    assert parse_012_response('```json\n{"g": [[0, 2], [1, 0]]}\n```', {0, 1}) == {0: 2, 1: 0}
    with pytest.raises(ValueError):
        parse_012_response('{"g": [[0, 3]]}', {0})

    items = [
        {
            "item_id": "q1",
            "question": "질문 1?",
            "reference_answer": "정답 1",
            "key_points": ["핵심"],
        },
        {"item_id": "q2", "question": "질문 2?", "reference_answer": "정답 2", "key_points": []},
    ]
    preds = {
        "mA": {"q1": "정답 1이다.", "q2": "틀린 답이다."},
        "mB": {"q1": "정답 1이다.", "q2": "정답 2이다."},
    }

    def fake_judge(backend: str, jobs: list[dict]) -> dict[int, int]:
        return {int(j["code"]): (2 if "정답" in j["answer"] else 0) for j in jobs}

    summary = run_blind_pool_grading(
        items,
        preds,
        tmp_path / "grade_out",
        backends=("claude", "codex"),
        batch_size=2,
        workers=1,
        judge_fn=fake_judge,
    )
    # Identical answer for q1 was deduplicated -> 3 unique cells across 2 models x 2 questions
    assert summary["meta"]["total_unique_cells"] == 3
    assert summary["by_judge"]["claude"]["mB"]["headline_noncalc"]["estimate"] == pytest.approx(
        100.0
    )
    assert summary["by_judge"]["codex"]["mA"]["headline_noncalc"]["estimate"] == pytest.approx(50.0)
    assert summary["inter_judge_pool_agreement"]["exact_012_agreement"] == 1.0


def test_external_benchmark_firewall_and_adr0001_checks(tmp_path: Path, monkeypatch):
    import ktide.framework.external_benchmark as ext_mod

    model_dir = tmp_path / "frozen_model"
    model_dir.mkdir()
    gen_bytes = b'{"bos_token_id": 151643, "do_sample": true}\n'
    fake_prefix = hashlib.sha256(gen_bytes).hexdigest()[:8]
    monkeypatch.setattr(ext_mod, "ORIGINAL_GENERATION_CONFIG_SHA256_PREFIX", fake_prefix)

    (model_dir / "config.json").write_text(
        '{"architectures": ["Qwen2ForCausalLM"]}', encoding="utf-8"
    )
    (model_dir / "generation_config.json").write_bytes(gen_bytes)
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"weights")

    pkg = verify_adr0001_model_package(model_dir)
    assert pkg["passed"] and ORIGINAL_GENERATION_CONFIG_SHA256_PREFIX == "e558847a"

    # Tampering with generation_config (e.g. transformers save_pretrained overwrite) fails ADR-0001
    (model_dir / "generation_config.json").write_text(
        '{"transformers_version": "4.57.1"}', encoding="utf-8"
    )
    assert not verify_adr0001_model_package(model_dir)["passed"]

    train_p = tmp_path / "train.jsonl"
    train_p.write_text(
        json.dumps(
            {
                "row_id": "t1",
                "question": "내부 학습 전용 질문은 무엇인가?",
                "answer": "내부 답이다.",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    bench_p = tmp_path / "korean_nlp_bench.json"
    bench_p.write_text(
        json.dumps(
            [
                {
                    "question_id": "KNB-01",
                    "question": "완전히 독립된 외부 한국어 NLP 벤치마크 문항은?",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    ind = verify_external_benchmark_independence(bench_p, [train_p])
    assert ind["strictly_disjoint"] and ind["near_duplicate_overlaps_dice"] == 0

    pred_p = tmp_path / "preds.json"
    pred_p.write_text(
        json.dumps(
            [{"question_id": "KNB-01", "answer": "한국어 40어절 이내의 간결한 정답이다."}],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    val = validate_external_predictions(bench_p, pred_p)
    assert val["valid_for_submission"]
    assert val["rule_diagnostics"]["word_limit_compliance"] == 1.0
