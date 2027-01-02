"""Unified concept registry and domain crosswalk across all K-TIDE datasets.

Reconciles four distinct concept namespaces accumulated over the project:
1. CKU-199 (`data_private/knowledge/cku_v3_1.jsonl` + `concept_map.json`, D01-D10)
2. Course-249 (`data_private/evalset/dev2/concepts_view.jsonl` = CKU-199 + 50 expansion concepts)
3. FactGrid-60 (`data_private/research/target90/factgrid/facts/*.json`, 60 subset of Course-249)
4. E29-445 (`E29/coverage/FINAL_concepts.csv` 206 untaught + 239 taught external NLP/ML concepts)
Plus crosswalks for the 12 topic categories used in `My-TEST` (Basic 120 & Challenge 100).
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

from ktide.framework.taxonomy import CanonicalConcept

CANONICAL_DOMAINS: tuple[str, ...] = (
    "D01_preprocessing",
    "D02_ngram_lm",
    "D03_classification_eval",
    "D04_neural_training",
    "D05_embedding",
    "D06_sequence_labeling",
    "D07_attention_transformer",
    "D08_pretrained_models",
    "D09_llm_training_use",
    "D10_efficiency",
)

# Crosswalk from My-TEST (Basic 120 / Challenge 100) 12 topic keys to canonical D01-D10 domains.
MYTEST_TOPIC_TO_DOMAIN: dict[str, str] = {
    "tokenization": "D01_preprocessing",
    "ngram": "D02_ngram_lm",
    "naive_bayes": "D03_classification_eval",
    "logistic": "D03_classification_eval",
    "embeddings": "D05_embedding",
    "neural": "D04_neural_training",
    "attention": "D07_attention_transformer",
    "bert_pos": "D08_pretrained_models",
    "retrieval": "D09_llm_training_use",
    "generation": "D09_llm_training_use",
    "posttraining": "D10_efficiency",
    "evaluation_alignment": "D09_llm_training_use",
}

# Crosswalk from E29 Korean domain names to canonical D01-D10 (or D11_general_ml_math for external).
E29_DOMAIN_TO_CANONICAL: dict[str, str] = {
    "전처리·토큰화": "D01_preprocessing",
    "언어학·구문·담화": "D06_sequence_labeling",
    "언어모델·N-gram": "D02_ngram_lm",
    "분류·평가": "D03_classification_eval",
    "신경망·최적화": "D04_neural_training",
    "임베딩·벡터": "D05_embedding",
    "시퀀스·태깅": "D06_sequence_labeling",
    "어텐션·트랜스포머": "D07_attention_transformer",
    "사전학습·표현": "D08_pretrained_models",
    "생성·정렬·검색": "D09_llm_training_use",
    "경량화·시스템": "D10_efficiency",
}


def normalize_concept_key(name: str) -> str:
    """Normalize a concept identifier or surface English name to canonical snake_case."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return cleaned


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def build_concept_registry(repo_root: Path) -> tuple[dict[str, CanonicalConcept], dict]:
    """Assemble the unified concept registry from private repository knowledge & eval sources."""
    priv = repo_root / "data_private"
    cmap_path = priv / "knowledge" / "concept_map.json"
    cku_path = priv / "knowledge" / "cku_v3_1.jsonl"
    cview_path = priv / "evalset" / "dev2" / "concepts_view.jsonl"
    plan_path = priv / "evalset" / "plan_v1.json"
    fg_dir = priv / "research" / "target90" / "factgrid" / "facts"
    e29_dir = priv / "experiments" / "E29_2026-12-30_source-test"

    cmap_rows = (
        json.loads(cmap_path.read_text(encoding="utf-8")).get("concepts", [])
        if cmap_path.is_file()
        else []
    )
    cmap_by_id = {r["concept_id"]: r for r in cmap_rows}
    cku_rows = _read_jsonl(cku_path)
    cku_ids = {r["concept_id"] for r in cku_rows}
    cview_rows = _read_jsonl(cview_path)
    unseen_25 = (
        set(json.loads(plan_path.read_text(encoding="utf-8")).get("unseen_concepts", []))
        if plan_path.is_file()
        else set()
    )
    fg_60 = {p.stem for p in fg_dir.glob("*.json")} if fg_dir.is_dir() else set()

    # Collect E29 taught concept names from E29 sets if present
    e29_taught_norm: set[str] = set()
    sets_dir = e29_dir / "build" / "sets"
    if sets_dir.is_dir():
        for fname in ("dev.json", "final_T.json", "final_O.json", "final_F.json"):
            fpath = sets_dir / fname
            if fpath.is_file():
                for item in json.loads(fpath.read_text(encoding="utf-8")):
                    if item.get("kind") == "taught" and item.get("concept"):
                        e29_taught_norm.add(normalize_concept_key(item["concept"]))

    registry: dict[str, CanonicalConcept] = {}

    # 1. CKU-199 + Course-249 concepts
    for row in cview_rows:
        cid = row["id"]
        cm = cmap_by_id.get(cid, {})
        in_cku = cid in cku_ids
        raw_dom = row.get("domain") or cm.get("domain")
        dom = (
            raw_dom
            if raw_dom in CANONICAL_DOMAINS
            else (cm.get("domain") or "D09_llm_training_use")
        )
        term_field = str(row.get("t") or "").strip()
        en_term = cm.get("canonical_term") or (
            term_field.split("(")[0].strip() if term_field else cid.replace("_", " ")
        )
        aliases = sorted(
            {
                a.strip()
                for a in [
                    *cm.get("aliases_en", []),
                    *cm.get("aliases_ko", []),
                    cid.replace("_", " "),
                ]
                if a and a.strip()
            }
        )
        norm_aliases = {normalize_concept_key(x) for x in [cid, en_term, *aliases]}
        registry[cid] = CanonicalConcept(
            concept_id=cid,
            canonical_term_en=en_term,
            ko_name=cm.get("ko_name"),
            abbreviations=list(cm.get("abbreviations", [])),
            aliases=aliases,
            domain_id=dom,
            tier="cku_199" if in_cku else "course_expansion_50",
            in_cku_199=in_cku,
            in_course_249=True,
            in_research_unseen_25=cid in unseen_25,
            in_factgrid_60=cid in fg_60,
            in_e29_taught=bool(norm_aliases & e29_taught_norm),
            in_e29_new_206=False,
        )

    # Ensure any CKU concept not in cview is still included (audit showed 199/199 are in cview)
    for cid in sorted(cku_ids - set(registry)):
        cm = cmap_by_id.get(cid, {})
        registry[cid] = CanonicalConcept(
            concept_id=cid,
            canonical_term_en=cm.get("canonical_term", cid.replace("_", " ")),
            ko_name=cm.get("ko_name"),
            abbreviations=list(cm.get("abbreviations", [])),
            aliases=list(cm.get("aliases_en", [])),
            domain_id=cm.get("domain"),
            tier="cku_199",
            in_cku_199=True,
            in_course_249=False,
            in_research_unseen_25=cid in unseen_25,
            in_factgrid_60=cid in fg_60,
        )

    # 2. E29 206 untaught external NLP/ML concepts
    e29_csv = e29_dir / "coverage" / "FINAL_concepts.csv"
    if e29_csv.is_file():
        with e29_csv.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row.get("결정", "").strip() != "넣음":
                    continue
                raw_name = row.get("개념", "").strip()
                cid = normalize_concept_key(raw_name)
                if not cid:
                    continue
                if cid in registry:
                    # Already in course_249 under normalized name; mark flag
                    registry[cid].in_e29_new_206 = True
                    continue
                abbr_raw = row.get("약어", "").strip()
                abbrs = [a.strip() for a in abbr_raw.split(",") if a.strip() and a.strip() != "-"]
                ko_dom = row.get("영역", "").strip()
                dom = E29_DOMAIN_TO_CANONICAL.get(ko_dom, "D11_external_ml_math")
                registry[cid] = CanonicalConcept(
                    concept_id=cid,
                    canonical_term_en=raw_name,
                    ko_name=None,
                    abbreviations=abbrs,
                    aliases=[raw_name],
                    domain_id=dom,
                    tier="external_nlp_206",
                    in_cku_199=False,
                    in_course_249=False,
                    in_research_unseen_25=False,
                    in_factgrid_60=False,
                    in_e29_taught=False,
                    in_e29_new_206=True,
                )

    summary = {
        "total_concepts": len(registry),
        "by_tier": dict(Counter(c.tier for c in registry.values())),
        "in_cku_199": sum(c.in_cku_199 for c in registry.values()),
        "in_course_249": sum(c.in_course_249 for c in registry.values()),
        "in_research_unseen_25": sum(c.in_research_unseen_25 for c in registry.values()),
        "in_factgrid_60": sum(c.in_factgrid_60 for c in registry.values()),
        "in_e29_taught_matched": sum(c.in_e29_taught for c in registry.values()),
        "in_e29_new_206": sum(c.in_e29_new_206 for c in registry.values()),
        "by_domain": dict(sorted(Counter(str(c.domain_id) for c in registry.values()).items())),
        "unassigned_course_249_domains_fixed": sum(
            1 for r in cview_rows if r.get("domain") not in CANONICAL_DOMAINS
        ),
    }
    return dict(sorted(registry.items())), summary


def build_alias_lookup(registry: dict[str, CanonicalConcept]) -> dict[str, str]:
    """Build deterministic normalized surface-form -> canonical concept_id lookup."""
    candidates: dict[str, set[str]] = {}
    for cid, c in registry.items():
        forms = [cid, c.canonical_term_en, c.ko_name or "", *c.aliases, *c.abbreviations]
        for form in forms:
            key = (
                normalize_concept_key(form) if form.isascii() else re.sub(r"\s+", "", form.lower())
            )
            if len(key) >= 3:
                candidates.setdefault(key, set()).add(cid)
    # Only keep unambiguous 1-to-1 alias keys
    return {k: next(iter(v)) for k, v in candidates.items() if len(v) == 1}
