"""Build the M3/M4 training data: the M1/M2 questions answered from the knowledge cards (CKU).

Same 294 questions as data_private/train/m1_lecture_only (so concept coverage, question types,
question forms and count are identical); only the knowledge source of the answers changes.
The teacher (Codex) writes the English-term answer (M4, answer_preserved_ko) from the concept's
CKU; the translated answer (M3, answer_translated_ko) is derived mechanically with the M1
translation table, so M3 and M4 differ only in term spelling. Rule violations are sent back to
the teacher (up to --rounds); whatever still fails is reported in qc.json, never dropped silently.

Usage:
    uv run python -m ktide.train_data.enriched_qa            # writes data_private/train/m3_enriched/
    uv run python -m ktide.train_data.enriched_qa --limit 10 --out /tmp/x   # prompt check
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean

from ktide.judge import call_codex, extract_json_array
from ktide.metrics import SENTENCE_LIMIT, WORD_LIMIT, sentence_count, word_count
from ktide.professor import REPO_ROOT
from ktide.train_data.lecture_only_qc import (
    LATIN,
    PARTICLE,
    PARTICLE_SLOTS,
    _primary_term_present,
    _terms_pattern,
    english_particle,
    korean_particle,
    read_json,
    read_jsonl,
    validate,
)

PRIVATE = REPO_ROOT / "data_private"
SOURCE = PRIVATE / "train" / "m1_lecture_only"
OUT = PRIVATE / "train" / "m3_enriched"
CKU = PRIVATE / "knowledge" / "cku_v3.jsonl"
PROMPT_FILE = "prompts/codex_m3_enriched_qa.md"
CARD_FIELDS = (
    "core_answer_ko",
    "definition_ko",
    "mechanism_ko",
    "purpose_ko",
    "limitations_ko",
    "misconceptions_ko",
    "contrast_with",
    "formula",
)


def prompt_body() -> str:
    text = (REPO_ROOT / PROMPT_FILE).read_text(encoding="utf-8")
    return text.split("\n---\n", 1)[1].strip() + "\n\n문항:\n"


def card(row: dict) -> str:
    lines = [f"- concept_id: {row['concept_id']}"]
    for field in CARD_FIELDS:
        value = row.get(field)
        if value:
            lines.append(f"- {field}: {json.dumps(value, ensure_ascii=False)}")
    return "\n".join(lines)


class Terms:
    """English-term spelling: particle repair (M4) and projection to Korean (M3)."""

    def __init__(self, translations: dict[str, str], particle_rules: dict):
        self.translations = translations
        self.rules = {term.casefold(): rule for term, rule in particle_rules.items()}
        self.english = re.compile(
            rf"(?P<term>{_terms_pattern(translations, latin_boundaries=True)})(?P<particle>{PARTICLE})?"
        )

    def topic_forms(self, concept: dict) -> list[str]:
        """Accepted spellings of the concept's own term that the translation table knows."""
        forms = [
            concept["canonical_term"],
            *concept.get("aliases_en", []),
            *concept.get("abbreviations", []),
        ]
        known = {t.casefold(): t for t in self.translations}
        return list(dict.fromkeys(known[f.casefold()] for f in forms if f.casefold() in known)) or [
            concept["canonical_term"]
        ]

    def fix_particles(self, text: str) -> str:
        def repl(match):
            term, particle = match["term"], match["particle"]
            if not particle:
                return term
            expected = english_particle(term, PARTICLE_SLOTS[particle], self.rules)
            return term + (expected or particle)

        return self.english.sub(repl, text)

    def to_korean(self, text: str) -> str:
        def repl(match):
            ko = self.translations[match["term"]]
            particle = match["particle"]
            return ko + (korean_particle(ko, PARTICLE_SLOTS[particle]) if particle else "")

        return self.english.sub(repl, text)

    def problems(self, answer: str, concept: dict | None = None) -> list[str]:
        out = []
        found = {m["term"].casefold() for m in self.english.finditer(answer)}
        if (
            concept
            and concept.get("preserve_english")
            and not _primary_term_present(concept, found)
        ):
            out.append(f"주제 용어를 영어 원어로 쓸 것: {' 또는 '.join(self.topic_forms(concept))}")
        if not 1 <= word_count(answer) <= WORD_LIMIT:
            out.append(f"{WORD_LIMIT}어절 초과 또는 빈 답변")
        if not 1 <= sentence_count(answer) <= SENTENCE_LIMIT:
            out.append("1~2문장이 아님")
        for match in self.english.finditer(answer):
            if match["particle"] and not english_particle(
                match["term"], PARTICLE_SLOTS[match["particle"]], self.rules
            ):
                out.append(f"'{match['term']}' 바로 뒤에 조사를 붙이지 않는 문장으로 쓸 것")
        leftover = sorted(set(re.findall(r"[A-Za-z][A-Za-z0-9-]*", self.english.sub("", answer))))
        if leftover:
            out.append(f"목록에 없는 영어 표기를 한국어로 바꿀 것: {', '.join(leftover)}")
        return out


def generate(questions, cards, concepts, terms: Terms, model, reasoning, batch, workers, rounds):
    head = prompt_body()
    allowed = ", ".join(sorted(terms.translations))
    answers: dict[str, str] = {}
    notes: dict[str, list[str]] = {}

    def call(chunk):
        concept_ids = list(dict.fromkeys(q["concept_id"] for q in chunk))
        body = "\n\n".join(f"[지식 카드]\n{card(cards[c])}" for c in concept_ids)
        items = "\n\n".join(
            f"[qa_id] {q['qa_id']}\n[concept_id] {q['concept_id']}\n[질문] {q['question_ko']}"
            + (
                f"\n[주제 용어] {' 또는 '.join(terms.topic_forms(concepts[q['concept_id']]))}"
                if concepts[q["concept_id"]].get("preserve_english")
                else ""
            )
            + (
                f"\n[이전 답변의 문제] {'; '.join(notes[q['qa_id']])}"
                if q["qa_id"] in notes
                else ""
            )
            for q in chunk
        )
        prompt = f"{head}[영어 원어 용어] {allowed}\n\n{body}\n\n{items}\n"
        return chunk, call_codex(prompt, model, reasoning)

    todo = list(questions)
    for round_ in range(1, rounds + 1):
        if not todo:
            break
        todo.sort(key=lambda q: q["concept_id"])
        chunks = [todo[i : i + batch] for i in range(0, len(todo), batch)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(call, chunks))
        for chunk, raw in results:
            try:
                parsed = extract_json_array(raw["text"])
            except (ValueError, json.JSONDecodeError):
                parsed = []
            ids = {q["qa_id"] for q in chunk}
            for x in parsed:
                text = x.get("answer_preserved_ko")
                if x.get("qa_id") in ids and isinstance(text, str) and text.strip():
                    answers[x["qa_id"]] = terms.fix_particles(text.strip())
        todo = []
        for q in questions:
            if q["qa_id"] not in answers:
                notes[q["qa_id"]] = ["응답 누락"]
                todo.append(q)
            elif problems := terms.problems(answers[q["qa_id"]], concepts[q["concept_id"]]):
                notes[q["qa_id"]] = problems
                todo.append(q)
        print(f"round {round_}: {len(answers)} answered, {len(todo)} to redo")
    return answers, {q["qa_id"]: notes[q["qa_id"]] for q in todo}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--reasoning", default="high")
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--limit", type=int, help="first N questions only (prompt check)")
    ap.add_argument(
        "--repair",
        action="store_true",
        help="keep the existing answers that pass the rules; regenerate only the failing ones",
    )
    args = ap.parse_args(argv)
    if (args.out / "qa.jsonl").exists() and not args.repair:
        raise SystemExit(f"{args.out}/qa.jsonl exists; use --repair or another --out")

    source_rows = list(read_jsonl(SOURCE / "qa.jsonl"))[: args.limit]
    cards = {row["concept_id"]: row for row in read_jsonl(CKU)}
    translations = read_json(SOURCE / "term_translations.json")
    terms = Terms(translations, read_json(PRIVATE / "knowledge/review/particle_rules.json"))
    concept_rows = read_json(PRIVATE / "knowledge/concept_map.json")["concepts"]
    concepts = {row["concept_id"]: row for row in concept_rows}
    kept = {}
    if args.repair:
        for row in read_jsonl(args.out / "qa.jsonl"):
            if not terms.problems(row["answer_preserved_ko"], concepts[row["concept_id"]]):
                kept[row["source_qa_id"]] = row["answer_preserved_ko"]
    answers, unresolved = generate(
        [q for q in source_rows if q["qa_id"] not in kept],
        cards,
        concepts,
        terms,
        args.model,
        args.reasoning,
        args.batch,
        args.workers,
        args.rounds,
    )

    answers = kept | answers
    generator = {
        "tool": "codex",
        "model": args.model,
        "reasoning": args.reasoning,
        "prompt": PROMPT_FILE,
    }
    rows = []
    for src in source_rows:
        preserved = answers.get(src["qa_id"])
        if preserved is None:
            continue
        rows.append(
            {
                "qa_id": "m3-" + src["qa_id"].split("-", 1)[1],
                "source_qa_id": src["qa_id"],
                **{k: src[k] for k in ("concept_id", "domain", "question_type", "question_form")},
                "question_ko": src["question_ko"],
                "answer_translated_ko": terms.to_korean(preserved),
                "answer_preserved_ko": preserved,
                "evidence": [
                    {"cku": src["concept_id"], "version": cards[src["concept_id"]]["version"]}
                ],
                "basis": "cku",
                "generator": generator,
            }
        )
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "qa.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    shutil.copy(SOURCE / "term_translations.json", args.out / "term_translations.json")

    report = validate(
        rows,
        concepts=concepts,
        unseen=set(read_json(PRIVATE / "evalset/plan_v1.json")["unseen_concepts"]),
        evidence=None,
        translations=translations,
        particle_rules=read_json(PRIVATE / "knowledge/review/particle_rules.json"),
        id_prefix="m3",
        basis="cku",
        prompt=PROMPT_FILE,
    )
    by_source = {r["qa_id"]: r for r in source_rows}
    similarity = [
        SequenceMatcher(
            None, r["answer_preserved_ko"], by_source[r["source_qa_id"]]["answer_preserved_ko"]
        ).ratio()
        for r in rows
    ]
    report |= {
        "design": "same questions as m1_lecture_only; answers from CKU v3; M3 = M4 projected with the M1 translation table",
        "source_qa_count": len(source_rows),
        "missing_or_unresolved": unresolved,
        "repaired": sorted(set(answers) - set(kept)) if args.repair else [],
        "same_questions_as_m1": all(
            r["question_ko"] == by_source[r["source_qa_id"]]["question_ko"] for r in rows
        ),
        "latin_in_translated": sum(bool(LATIN.search(r["answer_translated_ko"])) for r in rows),
        "similarity_to_m1_answer_mean": round(mean(similarity), 4) if similarity else None,
        "identical_to_m1_answer": sum(s == 1.0 for s in similarity),
    }
    (args.out / "qc.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{len(rows)}/{len(source_rows)} QA, {report['failure_count']} QC findings, "
        f"{len(unresolved)} unresolved; mean similarity to M1 answers "
        f"{report['similarity_to_m1_answer_mean']}"
    )
    print(f"DATASET={args.out}")
    return int(report["failure_count"] > 0 or bool(unresolved))


if __name__ == "__main__":
    raise SystemExit(main())
