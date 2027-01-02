"""Canonical data governance, decontamination, and evaluation framework for K-TIDE.

Establishes a reproducible, leak-free boundary across training corpora, validation splits,
memorization probes, active development suites, legacy/diagnostic sets, sealed internal
holdouts, and the external Korean NLP Benchmark firewall.
"""

from ktide.framework.taxonomy import (
    NEWTYPE_HELD_OUT_TYPES,
    CanonicalEvalItem,
    CanonicalQuestionFamily,
    CanonicalTrainRow,
    DatasetManifest,
    DatasetRole,
    DifficultyTier,
    ExposureStatus,
    GradingRegime,
    classify_question_type,
)

__all__ = [
    "CanonicalEvalItem",
    "CanonicalQuestionFamily",
    "CanonicalTrainRow",
    "DatasetManifest",
    "DatasetRole",
    "DifficultyTier",
    "ExposureStatus",
    "GradingRegime",
    "NEWTYPE_HELD_OUT_TYPES",
    "classify_question_type",
]
