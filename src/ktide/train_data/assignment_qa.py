"""Assignment-model training QA: professor-style questions over every course concept (CKU v3.1).

Per concept: definition, mechanism, reason, and limitation or misconception (only when the card has
that field). Pairs: CKU contrast pairs -> comparison; concept-map related pairs -> relation (or
comparison when a contrast is natural). Question surface form (ko / en / abbr) rotates.
Items that would duplicate the Gold QA (same comparison pair, same concept x type) are removed in
planning, and generated questions close to Gold QA, the evaluation set, the professor's questions or
each other are regenerated, then dropped. Answers follow the professor's format (1-2 sentences,
12-22 words, plain "~다", English technical terms kept).

    uv run python -m ktide.train_data.assignment_qa [--limit N --out DIR]
Default output: data_private/train/assignment_v1/ (qa.jsonl uses answer_preserved_ko, the M2/M4
answer field, so ktide.train.data.load_qa(..., "preserved") reads it).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ktide.evalset.score import load_eval
from ktide.judge import call_codex, extract_json_array
from ktide.metrics import sentence_count, word_count
from ktide.professor import REPO_ROOT, load_professor_notebook

PRIVATE = REPO_ROOT / "data_private"
OUT = PRIVATE / "train" / "assignment_v1"
CKU = PRIVATE / "knowledge" / "cku_v3_1.jsonl"
GOLD = PRIVATE / "selection" / "gold_qa_v1" / "gold_qa_final.jsonl"
OVERRIDES = PRIVATE / "knowledge" / "term_overrides.json"  # concepts always written in English
PROMPT_FILE = "prompts/codex_assignment_qa.md"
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
SINGLE = (
    ("definition", "definition_ko"),
    ("mechanism", "mechanism_ko"),
    ("reason", "purpose_ko"),
)
FORMS = ("ko", "en", "abbr")
CLOSE_TO_GOLD = 0.6  # stricter than the 0.8 near-duplicate rule: Gold must stay unseen
CLOSE_TO_OTHERS = 0.8


def tri(s: str) -> set[str]:
    s = "".join(ch for ch in s.lower() if ch.isalnum())
    return {s[i : i + 3] for i in range(max(1, len(s) - 2))}


def dice(a: set, b: set) -> float:
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0


def plan(cards: dict, concepts: dict, gold: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed)
    gold_pairs = {frozenset(g["concepts"]) for g in gold if len(g["concepts"]) == 2}
    gold_single = {(g["concepts"][0], g["type"]) for g in gold if len(g["concepts"]) == 1}
    items = []
    for cid in sorted(cards):
        card = cards[cid]
        for qtype, field in SINGLE:
            if card.get(field) and (cid, qtype) not in gold_single:
                items.append({"type": qtype, "concepts": [cid]})
        # one of limitation / misconception, alternating, when available
        options = [
            t
            for t, f in (("limitation", "limitations_ko"), ("misconception", "misconceptions_ko"))
            if card.get(f)
        ]
        if options:
            qtype = options[len(items) % len(options)]
            if (cid, qtype) not in gold_single:
                items.append({"type": qtype, "concepts": [cid]})
    contrast, related = set(), set()
    for cid, c in cards.items():
        for x in c.get("contrast_with") or []:
            o = x.get("concept_id") if isinstance(x, dict) else None
            if o in cards and o != cid:
                contrast.add(frozenset((cid, o)))
    for cid, c in concepts.items():
        for o in c.get("related_ids") or []:
            if o in cards and cid in cards and o != cid:
                related.add(frozenset((cid, o)))
    for pair in sorted(contrast - gold_pairs, key=sorted):
        items.append({"type": "comparison", "concepts": sorted(pair)})
    for pair in sorted(related - contrast - gold_pairs, key=sorted):
        items.append({"type": "relation", "concepts": sorted(pair)})
    rng.shuffle(items)
    for i, it in enumerate(items):
        it["qa_id"] = f"asg-{i + 1:05d}"
        it["form"] = FORMS[i % len(FORMS)]
    return items


def card_text(card: dict) -> str:
    lines = [f"- concept_id: {card['concept_id']}"]
    for f in CARD_FIELDS:
        if card.get(f):
            lines.append(f"- {f}: {json.dumps(card[f], ensure_ascii=False)}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--reasoning", default="high")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--repair-from",
        type=Path,
        help="earlier output dir: keep its en-form items, regenerate ko/abbr-form items under the "
        "term rules below and the items flagged in its verify/claude_verification_*.jsonl",
    )
    ap.add_argument(
        "--targeted",
        action="store_true",
        help="with --repair-from: regenerate only the flagged items and the ko-form items that touch a "
        "concept listed in term_overrides.json (instead of every ko/abbr-form item)",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="with --repair-from: keep items already regenerated in --out (e.g. after a usage limit) "
        "and generate only the missing ones; the previous partial file is kept as qa.partial.jsonl",
    )
    args = ap.parse_args(argv)
    partial = {}
    if args.resume and (args.out / "qa.jsonl").exists():
        (args.out / "qa.jsonl").rename(args.out / "qa.partial.jsonl")
    if args.resume and (args.out / "qa.partial.jsonl").exists():
        partial = {
            json.loads(x)["qa_id"]: json.loads(x) for x in open(args.out / "qa.partial.jsonl")
        }
    if (args.out / "qa.jsonl").exists():
        raise SystemExit(f"{args.out}/qa.jsonl exists; never overwritten")
    cards = {json.loads(x)["concept_id"]: json.loads(x) for x in open(CKU)}
    concepts = {
        c["concept_id"]: c
        for c in json.loads((PRIVATE / "knowledge/concept_map.json").read_text())["concepts"]
    }
    gold = [json.loads(x) for x in open(GOLD)]
    public = json.loads((PRIVATE / "professor/public_qa_v2.json").read_text())["qa_pairs"]
    gold_grams = [tri(g["question"]) for g in gold]
    other_grams = [tri(q) for q, _ in public] + [
        tri(q) for q in load_professor_notebook().questions
    ]
    other_grams += [tri(it["question_ko"]) for it in load_eval().values()]
    english_only = (
        set(json.loads(OVERRIDES.read_text())["english"]) if OVERRIDES.exists() else set()
    )
    items = plan(cards, concepts, gold, args.seed)[: args.limit]
    results: dict[str, dict] = {}
    notes: dict[str, str] = {}
    redo_ids = None
    if args.repair_from:
        prior = [json.loads(x) for x in open(args.repair_from / "qa.jsonl")]
        flagged = {}
        for path in sorted((args.repair_from / "verify").glob("claude_verification_*.jsonl")):
            for v in (json.loads(x) for x in open(path)):
                if v["verdict"] != "correct" or not v["question_ok"] or not v["style_ok"]:
                    flagged[v["qa_id"]] = v.get("issue") or "검증에서 수정 필요"
        items, redo_ids = [], set()
        for r in prior:
            it = {
                "qa_id": r["qa_id"],
                "type": r["question_type"],
                "concepts": r["concepts"],
                "form": r["question_form"],
            }
            items.append(it)
            if args.targeted:
                redo = it["qa_id"] in flagged or (
                    it["form"] == "ko" and english_only & set(it["concepts"])
                )
            else:
                redo = it["form"] in ("ko", "abbr") or it["qa_id"] in flagged
            if redo:
                redo_ids.add(it["qa_id"])
                if it["qa_id"] in flagged:
                    notes[it["qa_id"]] = flagged[it["qa_id"]]
            else:
                results[it["qa_id"]] = {
                    "question": r["question_ko"],
                    "answer": r["answer_preserved_ko"],
                }
    for qa_id, r in partial.items():  # resumed: already regenerated under the new rules
        if redo_ids and qa_id in redo_ids and r.get("repaired"):
            results[qa_id] = {"question": r["question_ko"], "answer": r["answer_preserved_ko"]}
            redo_ids.discard(qa_id)
            notes.pop(qa_id, None)
    # term-form rules: abbreviations only where the concept map has one; Korean only as the
    # concept map's Korean name, and English when that name is not in common use
    for it in items:
        abbrs = [a for c in it["concepts"] for a in concepts.get(c, {}).get("abbreviations") or []]
        if it["form"] == "abbr" and not abbrs:
            it["form"] = "en"
        if it["form"] == "abbr":
            it["term_hint"] = "약어로 쓸 것: " + ", ".join(dict.fromkeys(abbrs))
        elif it["form"] == "ko":
            names = [
                f"{concepts[c]['canonical_term']}(영어 원어 그대로)"
                if c in english_only
                else f"{concepts[c].get('ko_name') or concepts[c]['canonical_term']}(영어: {concepts[c]['canonical_term']})"
                for c in it["concepts"]
                if c in concepts
            ]
            it["term_hint"] = (
                "한국어명으로 쓸 것: "
                + ", ".join(names)
                + ". 그 한국어명이 실제로 잘 쓰이지 않는 직역이면 영어 원어를 쓸 것. 새 한국어 조어를 만들지 말 것"
            )

    examples = "\n".join(f"질문: {q}\n답: {a}" for q, a in public)
    body = (REPO_ROOT / PROMPT_FILE).read_text(encoding="utf-8").split("\n---\n", 1)[1].strip()
    head = f"[형식 예시]\n{examples}\n\n{body}\n\n문항:\n"

    def call(chunk):
        parts = []
        for it in chunk:
            cards_txt = "\n".join(f"[지식 카드]\n{card_text(cards[c])}" for c in it["concepts"])
            extra = f"\n[이전 결과의 문제] {notes[it['qa_id']]}" if it["qa_id"] in notes else ""
            if it.get("term_hint"):
                extra = f"\n[표기 용어] {it['term_hint']}" + extra
            parts.append(
                f"[qa_id] {it['qa_id']}\n[질문 유형] {it['type']}\n[질문 표기] {it['form']}\n"
                f"[개념] {', '.join(it['concepts'])}\n{cards_txt}{extra}"
            )
        return chunk, call_codex(head + "\n\n".join(parts) + "\n", args.model, args.reasoning)

    def problems(qa_id: str, q: str, a: str) -> list[str]:
        out = []
        if not q.endswith("?"):
            out.append("질문은 물음표로 끝나는 한 문장")
        w, s = word_count(a), sentence_count(a)
        if not (8 <= w <= 30) or s > 2:
            out.append(f"답은 1~2문장 12~22어절(현재 {w}어절 {s}문장)")
        if re.search(r"(니다|요)\.?$", a.strip()):
            out.append('답은 평서형 "~다"로 끝낼 것')
        g = tri(q)
        if max((dice(g, x) for x in gold_grams), default=0) >= CLOSE_TO_GOLD:
            out.append("평가 문항과 비슷함, 다른 측면을 물을 것")
        elif max((dice(g, x) for x in other_grams), default=0) >= CLOSE_TO_OTHERS:
            out.append("기존 문항과 너무 비슷함, 다른 측면을 물을 것")
        else:
            for other_id, r in results.items():  # near-duplicate of another generated item
                if other_id != qa_id and dice(g, tri(r["question"])) >= CLOSE_TO_OTHERS:
                    out.append("다른 생성 문항과 너무 비슷함")
                    break
        return out

    todo = [it for it in items if redo_ids is None or it["qa_id"] in redo_ids]
    print(f"items: {len(items)}, to generate: {len(todo)}", flush=True)
    for rnd in range(1, args.rounds + 1):
        if not todo:
            break
        chunks = [todo[i : i + 10] for i in range(0, len(todo), 10)]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for chunk, raw in pool.map(call, chunks):
                try:
                    parsed = extract_json_array(raw["text"])
                except (ValueError, json.JSONDecodeError):
                    parsed = []
                ids = {it["qa_id"] for it in chunk}
                for x in parsed:
                    if x.get("qa_id") in ids and x.get("question") and x.get("answer"):
                        results[x["qa_id"]] = {
                            "question": x["question"].strip(),
                            "answer": x["answer"].strip(),
                        }
        todo = []
        for it in items:
            if redo_ids is not None and it["qa_id"] not in redo_ids:
                continue  # kept items from the earlier run are not regenerated
            r = results.get(it["qa_id"])
            p = ["응답 누락"] if not r else problems(it["qa_id"], r["question"], r["answer"])
            if p:
                notes[it["qa_id"]] = "; ".join(p)
                todo.append(it)
        print(f"round {rnd}: {len(results)} answered, {len(todo)} to redo", flush=True)

    failed = {it["qa_id"] for it in todo}
    generator = {
        "tool": "codex",
        "model": args.model,
        "reasoning": args.reasoning,
        "prompt": PROMPT_FILE,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    kept = []
    with (args.out / "qa.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            if it["qa_id"] in failed or it["qa_id"] not in results:
                continue
            r = results[it["qa_id"]]
            rec = {
                "qa_id": it["qa_id"],
                "concept_id": it["concepts"][0],
                "concepts": it["concepts"],
                "domain": concepts.get(it["concepts"][0], {}).get("domain"),
                "question_type": it["type"],
                "question_form": it["form"],
                "repaired": bool(
                    (redo_ids and it["qa_id"] in redo_ids)
                    or partial.get(it["qa_id"], {}).get("repaired")
                ),
                "question_ko": r["question"],
                "answer_preserved_ko": r["answer"],
                "evidence": [
                    {"cku": c, "version": cards[c].get("version")} for c in it["concepts"]
                ],
                "basis": "cku",
                "generator": generator,
            }
            kept.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    types = sorted({k["question_type"] for k in kept})
    summary = {
        "planned": len(items),
        "kept": len(kept),
        "dropped": [{"qa_id": i, "reason": notes.get(i)} for i in sorted(failed)],
        "by_type": {t: sum(1 for k in kept if k["question_type"] == t) for t in types},
        "concepts_covered": len({c for k in kept for c in k["concepts"]}),
        "answer_words_mean": round(
            sum(word_count(k["answer_preserved_ko"]) for k in kept) / len(kept), 2
        )
        if kept
        else None,
        "cku": str(CKU.relative_to(REPO_ROOT)),
        "repair_from": str(args.repair_from.resolve().relative_to(REPO_ROOT))
        if args.repair_from
        else None,
        "regenerated": len(redo_ids) if redo_ids else None,
        "gold_excluded": str(GOLD.relative_to(REPO_ROOT)),
        "sha256_qa": hashlib.sha256((args.out / "qa.jsonl").read_bytes()).hexdigest(),
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "dropped"}, ensure_ascii=False, indent=1
        )
    )
    print(f"dropped: {len(failed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
