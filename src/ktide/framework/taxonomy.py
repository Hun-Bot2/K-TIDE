"""Dataset taxonomy, methodological roles, question-type hierarchy, and grading regimes."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class DatasetRole(StrEnum):
    """Methodological role governing permitted and forbidden operations on a dataset."""

    TRAIN = "train"
    VAL_LOSS = "val_loss"
    MEMORIZATION_PROBE = "memorization_probe"
    DEV_EVAL = "dev_eval"
    DIAGNOSTIC_LEGACY = "diagnostic_legacy"
    RETIRED_HOLDOUT = "retired_holdout"
    SEALED_HOLDOUT = "sealed_holdout"
    EXTERNAL_BENCHMARK = "external_benchmark"
    AUXILIARY_SELECTION = "auxiliary_selection"


class ExposureStatus(StrEnum):
    """Empirical contamination and adaptive-exposure status of an evaluation dataset."""

    CLEAN_SEALED = "clean_sealed"
    CLEAN_ACTIVE_DEV = "clean_active_dev"
    SAME_GENERATOR_BIASED = "same_generator_biased"
    OVERUSED_SELECTION = "overused_selection"
    CONTAMINATED_LEGACY = "contaminated_legacy"
    UNSEALED_RETIRED = "unsealed_retired"
    EXTERNAL_ISOLATED = "external_isolated"
    NOT_APPLICABLE = "not_applicable"


class CanonicalQuestionFamily(StrEnum):
    """Unified capability taxonomy across all historical and active K-TIDE datasets."""

    DEFINITION_TERMINOLOGY = "definition_terminology"
    MECHANISM_REASON = "mechanism_reason"
    COMPARISON_RELATION = "comparison_relation"
    PURPOSE_LIMITATION = "purpose_limitation"
    VERIFICATION_CORRECTION = "verification_correction"
    APPLICATION_CONDITION = "application_condition"
    MULTI_CONCEPT_SYNTHESIS = "multi_concept_synthesis"
    NOVEL_TRANSFER_FORMAT = "novel_transfer_format"
    ARITHMETIC_CALCULATION = "arithmetic_calculation"
    EXTERNAL_SOURCE_STYLE = "external_source_style"
    UNCLASSIFIED = "unclassified"


class DifficultyTier(StrEnum):
    """Operational difficulty tier aligned with question structure and reasoning demands."""

    FOUNDATIONAL = "foundational"
    INTERMEDIATE = "intermediate"
    COMPOSITIONAL_HARD = "compositional_hard"
    OUT_OF_SCOPE_ARITHMETIC = "out_of_scope_arithmetic"


class GradingRegime(StrEnum):
    """Incompatible historical and canonical evaluation scoring regimes."""

    REGIME_A_PROFESSOR_RUBRIC_1_5 = "regime_a_professor_rubric_1_5"
    REGIME_B_SINGLE_RUN_REF_VERDICT = "regime_b_single_run_ref_verdict"
    REGIME_C_MANUAL_SESSION_BLIND_0_1_2 = "regime_c_manual_session_blind_0_1_2"
    REGIME_D_CANONICAL_POOL_BLIND_0_1_2 = "regime_d_canonical_pool_blind_0_1_2"
    HUMAN_BLIND_0_1_2 = "human_blind_0_1_2"


# Five question formats in E21 newtype_v1 strictly forbidden from ever entering training data.
NEWTYPE_HELD_OUT_TYPES: frozenset[str] = frozenset(
    {"order", "match", "counter", "table", "analogy"}
)
NEWTYPE_TRAINABLE_TYPES: frozenset[str] = frozenset(
    {"odd", "diagnose", "formula", "chain", "blank"}
)

RAW_TYPE_TO_FAMILY: dict[str, CanonicalQuestionFamily] = {
    # Definition & terminology
    "definition": CanonicalQuestionFamily.DEFINITION_TERMINOLOGY,
    "definition_context": CanonicalQuestionFamily.DEFINITION_TERMINOLOGY,
    "basic": CanonicalQuestionFamily.DEFINITION_TERMINOLOGY,
    "term": CanonicalQuestionFamily.DEFINITION_TERMINOLOGY,
    # Mechanism & causal explanation
    "mechanism": CanonicalQuestionFamily.MECHANISM_REASON,
    "how": CanonicalQuestionFamily.MECHANISM_REASON,
    "reason": CanonicalQuestionFamily.MECHANISM_REASON,
    "why": CanonicalQuestionFamily.MECHANISM_REASON,
    # Comparison & relation
    "comparison": CanonicalQuestionFamily.COMPARISON_RELATION,
    "compare": CanonicalQuestionFamily.COMPARISON_RELATION,
    "relation": CanonicalQuestionFamily.COMPARISON_RELATION,
    # Purpose, advantage, limitation
    "purpose": CanonicalQuestionFamily.PURPOSE_LIMITATION,
    "limitation": CanonicalQuestionFamily.PURPOSE_LIMITATION,
    "limit": CanonicalQuestionFamily.PURPOSE_LIMITATION,
    "advantage": CanonicalQuestionFamily.PURPOSE_LIMITATION,
    "advantage_limitation": CanonicalQuestionFamily.PURPOSE_LIMITATION,
    # True/False verification, misconception, error correction
    "judgment": CanonicalQuestionFamily.VERIFICATION_CORRECTION,
    "misconception": CanonicalQuestionFamily.VERIFICATION_CORRECTION,
    "tf_true": CanonicalQuestionFamily.VERIFICATION_CORRECTION,
    "tf_false": CanonicalQuestionFamily.VERIFICATION_CORRECTION,
    "fix": CanonicalQuestionFamily.VERIFICATION_CORRECTION,
    "diagnosis": CanonicalQuestionFamily.VERIFICATION_CORRECTION,
    # Scenario application, counterfactual condition, consequence
    "apply": CanonicalQuestionFamily.APPLICATION_CONDITION,
    "application": CanonicalQuestionFamily.APPLICATION_CONDITION,
    "condition": CanonicalQuestionFamily.APPLICATION_CONDITION,
    "what_if": CanonicalQuestionFamily.APPLICATION_CONDITION,
    "consequence": CanonicalQuestionFamily.APPLICATION_CONDITION,
    "deep": CanonicalQuestionFamily.APPLICATION_CONDITION,
    # Multi-concept synthesis & enumeration
    "multi": CanonicalQuestionFamily.MULTI_CONCEPT_SYNTHESIS,
    "synthesis": CanonicalQuestionFamily.MULTI_CONCEPT_SYNTHESIS,
    "list": CanonicalQuestionFamily.MULTI_CONCEPT_SYNTHESIS,
    # Novel unseen question formats (E21 newtype_v1)
    "odd": CanonicalQuestionFamily.NOVEL_TRANSFER_FORMAT,
    "diagnose": CanonicalQuestionFamily.NOVEL_TRANSFER_FORMAT,
    "formula": CanonicalQuestionFamily.NOVEL_TRANSFER_FORMAT,
    "chain": CanonicalQuestionFamily.NOVEL_TRANSFER_FORMAT,
    "blank": CanonicalQuestionFamily.NOVEL_TRANSFER_FORMAT,
    "order": CanonicalQuestionFamily.NOVEL_TRANSFER_FORMAT,
    "match": CanonicalQuestionFamily.NOVEL_TRANSFER_FORMAT,
    "counter": CanonicalQuestionFamily.NOVEL_TRANSFER_FORMAT,
    "table": CanonicalQuestionFamily.NOVEL_TRANSFER_FORMAT,
    "analogy": CanonicalQuestionFamily.NOVEL_TRANSFER_FORMAT,
    # Arithmetic calculation (tracked separately per 2026-12-30 project rule)
    "calculation": CanonicalQuestionFamily.ARITHMETIC_CALCULATION,
    "calc": CanonicalQuestionFamily.ARITHMETIC_CALCULATION,
    # External source styles (E29: Textbook, Official Docs, Flashcard)
    "T": CanonicalQuestionFamily.EXTERNAL_SOURCE_STYLE,
    "O": CanonicalQuestionFamily.EXTERNAL_SOURCE_STYLE,
    "F": CanonicalQuestionFamily.EXTERNAL_SOURCE_STYLE,
}

FAMILY_DEFAULT_DIFFICULTY: dict[CanonicalQuestionFamily, DifficultyTier] = {
    CanonicalQuestionFamily.DEFINITION_TERMINOLOGY: DifficultyTier.FOUNDATIONAL,
    CanonicalQuestionFamily.PURPOSE_LIMITATION: DifficultyTier.FOUNDATIONAL,
    CanonicalQuestionFamily.MECHANISM_REASON: DifficultyTier.INTERMEDIATE,
    CanonicalQuestionFamily.COMPARISON_RELATION: DifficultyTier.INTERMEDIATE,
    CanonicalQuestionFamily.VERIFICATION_CORRECTION: DifficultyTier.INTERMEDIATE,
    CanonicalQuestionFamily.EXTERNAL_SOURCE_STYLE: DifficultyTier.INTERMEDIATE,
    CanonicalQuestionFamily.APPLICATION_CONDITION: DifficultyTier.COMPOSITIONAL_HARD,
    CanonicalQuestionFamily.MULTI_CONCEPT_SYNTHESIS: DifficultyTier.COMPOSITIONAL_HARD,
    CanonicalQuestionFamily.NOVEL_TRANSFER_FORMAT: DifficultyTier.COMPOSITIONAL_HARD,
    CanonicalQuestionFamily.ARITHMETIC_CALCULATION: DifficultyTier.OUT_OF_SCOPE_ARITHMETIC,
    CanonicalQuestionFamily.UNCLASSIFIED: DifficultyTier.INTERMEDIATE,
}


def classify_question_type(
    raw_type: str | None,
    raw_difficulty: str | int | None = None,
) -> tuple[CanonicalQuestionFamily, DifficultyTier]:
    """Map a dataset-specific question type and optional difficulty label to canonical values."""
    clean = (raw_type or "").strip()
    family = RAW_TYPE_TO_FAMILY.get(clean, CanonicalQuestionFamily.UNCLASSIFIED)
    if family == CanonicalQuestionFamily.ARITHMETIC_CALCULATION:
        return family, DifficultyTier.OUT_OF_SCOPE_ARITHMETIC
    if raw_difficulty is not None:
        d_str = str(raw_difficulty).strip().lower()
        if d_str in ("easy", "basic", "1", "low"):
            return family, DifficultyTier.FOUNDATIONAL
        if d_str in ("medium", "2", "mid"):
            return family, DifficultyTier.INTERMEDIATE
        if d_str in ("hard", "challenge", "3", "high"):
            return family, DifficultyTier.COMPOSITIONAL_HARD
    if clean in ("deep", "condition", "fix", "multi", "synthesis"):
        return family, DifficultyTier.COMPOSITIONAL_HARD
    return family, FAMILY_DEFAULT_DIFFICULTY[family]


class CanonicalConcept(BaseModel):
    """Unified concept entry spanning CKU-199, Course-249, FactGrid-60, and E29-206."""

    concept_id: str
    canonical_term_en: str
    ko_name: str | None = None
    abbreviations: list[str] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    domain_id: str | None = None
    tier: str  # cku_199 | course_expansion_50 | external_nlp_206
    in_cku_199: bool = False
    in_course_249: bool = False
    in_research_unseen_25: bool = False
    in_factgrid_60: bool = False
    in_e29_taught: bool = False
    in_e29_new_206: bool = False


class CanonicalTrainRow(BaseModel):
    """Normalized training or in-training validation QA record."""

    row_id: str
    question: str
    answer: str
    concept_id: str | None = None
    concept_ids: list[str] = Field(default_factory=list)
    domain_id: str | None = None
    raw_question_type: str | None = None
    question_family: CanonicalQuestionFamily = CanonicalQuestionFamily.UNCLASSIFIED
    difficulty: DifficultyTier = DifficultyTier.INTERMEDIATE
    source_component: str
    source_qa_id: str | None = None
    provenance: str = "teacher_grounded"


class CanonicalEvalItem(BaseModel):
    """Normalized evaluation item across all active, diagnostic, and holdout suites."""

    item_id: str
    suite_id: str
    role: DatasetRole
    question: str
    reference_answer: str = ""
    key_points: list[str] = Field(default_factory=list)
    required_terms: list[str] = Field(default_factory=list)
    concept_ids: list[str] = Field(default_factory=list)
    primary_concept_id: str | None = None
    concept_mapping_provenance: str = "explicit"  # explicit | alias_matched | unmapped
    domain_id: str | None = None
    raw_topic: str | None = None
    raw_question_type: str | None = None
    question_family: CanonicalQuestionFamily = CanonicalQuestionFamily.UNCLASSIFIED
    difficulty: DifficultyTier = DifficultyTier.INTERMEDIATE
    source_style: str | None = None  # lecture_card | textbook | official_docs | flashcard | user
    concept_taught_status: str | None = None  # taught_249 | untaught_external | research_unseen_25
    is_calculation: bool = False
    contaminated_kpa_dice06: bool = False
    max_train_dice_kpa: float = 0.0
    quality_flags: list[str] = Field(default_factory=list)
    writer: str | None = None


class DatasetManifest(BaseModel):
    """Cryptographic and methodological manifest for a canonical dataset artifact."""

    dataset_id: str
    canonical_path: str
    role: DatasetRole
    exposure_status: ExposureStatus
    version: str
    n_rows: int
    sha256: str
    distinct_concepts: int
    concept_tiers: dict[str, int] = Field(default_factory=dict)
    question_families: dict[str, int] = Field(default_factory=dict)
    difficulty_tiers: dict[str, int] = Field(default_factory=dict)
    source_files: list[dict[str, str]] = Field(default_factory=list)
    permitted_uses: list[str] = Field(default_factory=list)
    forbidden_uses: list[str] = Field(default_factory=list)
    contamination_summary: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""
