"""Professor-style Gold QA: questions and reference answers in the format of the professor's public QA.

Design: docs/research/selection_validation.md §7. The professor's public QA (private file) are the
format examples; the knowledge comes from the CKU cards. Question-type mix follows the public QA
(comparison 40%, mechanism 30%, definition 20%, reason 10%). Comparison items use CKU contrast pairs.
Seen-concept items (100) are split dev/report; unseen-concept items (20) are reported separately.

Never uses the public QA as items; any generated question close to them, to the evaluation set or to
the training questions (character 3-gram Dice >= 0.8) is regenerated, then dropped if still close.

    uv run python -m ktide.gold_qa [--limit N --out DIR]   # default data_private/selection/gold_qa_v1
"""

from __future__ import annotations

import argparse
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
OUT = PRIVATE / "selection" / "gold_qa_v1"
PROMPT_FILE = "prompts/codex_gold_qa.md"
MIX = {"comparison": 40, "mechanism": 30, "definition": 20, "reason": 10}
MIX_UNSEEN = {"comparison": 8, "mechanism": 6, "definition": 4, "reason": 2}
CARD_FIELDS = (
    "core_answer_ko",
    "definition_ko",
    "mechanism_ko",
    "purpose_ko",
    "limitations_ko",
    "contrast_with",
    "formula",
)


def tri(s: str) -> set[str]:
    s = "".join(ch for ch in s.lower() if ch.isalnum())
    return {s[i : i + 3] for i in range(max(1, len(s) - 2))}


def dice(a: set, b: set) -> float:
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0


def plan_items(cards, concepts, unseen, seed, skip_pairs=frozenset()) -> list[dict]:
    """skip_pairs: concept pairs the public QA already compare (not re-asked)."""
    rng = random.Random(seed)
    domain = {c["concept_id"]: c["domain"] for c in concepts}

    def pairs(pool_ok):
        out = set()
        for cid, c in cards.items():
            for x in c.get("contrast_with") or []:
                o = x.get("concept_id") if isinstance(x, dict) else None
                if o in cards and pool_ok(cid, o) and frozenset((cid, o)) not in skip_pairs:
                    out.add(tuple(sorted((cid, o))))
        return sorted(out)

    def spread(ids, n):  # round-robin over domains so every domain is represented
        by = {}
        for i in sorted(ids):
            by.setdefault(domain.get(i[0] if isinstance(i, tuple) else i, "?"), []).append(i)
        for v in by.values():
            rng.shuffle(v)
        order, keys = [], sorted(by)
        while len(order) < n and any(by.values()):
            for k in keys:
                if by[k] and len(order) < n:
                    order.append(by[k].pop())
        return order

    items = []
    for part, mix, ok_pair, ok_single in (
        (
            "seen",
            MIX,
            lambda a, b: a not in unseen and b not in unseen,
            lambda c: c not in unseen,
        ),
        ("unseen", MIX_UNSEEN, lambda a, b: a in unseen or b in unseen, lambda c: c in unseen),
    ):
        used = set()
        for pair in spread(pairs(ok_pair), mix["comparison"]):
            items.append({"part": part, "type": "comparison", "concepts": list(pair)})
            used |= set(pair)
        singles = [c for c in cards if ok_single(c)]
        fresh = [c for c in singles if c not in used] or singles
        k = mix["mechanism"] + mix["definition"] + mix["reason"]
        chosen = spread(fresh, k)
        if len(chosen) < k:  # reuse concepts when the pool is small (unseen part)
            chosen += spread([c for c in singles if c not in chosen], k - len(chosen))
        types = ["mechanism"] * mix["mechanism"] + ["definition"] * mix["definition"]
        types += ["reason"] * mix["reason"]
        rng.shuffle(types)
        for cid, t in zip(chosen, types, strict=False):
            items.append({"part": part, "type": t, "concepts": [cid]})
    for i, it in enumerate(items):
        it["gold_qa_id"] = f"gq-{i + 1:03d}"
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
    args = ap.parse_args(argv)
    if (args.out / "gold_qa.jsonl").exists():
        raise SystemExit(f"{args.out}/gold_qa.jsonl exists; never overwritten")
    cards = {
        json.loads(x)["concept_id"]: json.loads(x) for x in open(PRIVATE / "knowledge/cku_v3.jsonl")
    }
    concepts = json.loads((PRIVATE / "knowledge/concept_map.json").read_text())["concepts"]
    unseen = set(json.loads((PRIVATE / "evalset/plan_v1.json").read_text())["unseen_concepts"])
    public = json.loads((PRIVATE / "professor/public_qa_v2.json").read_text())["qa_pairs"]
    blocked = [q for q, _ in public] + list(load_professor_notebook().questions)
    blocked += [it["question_ko"] for it in load_eval().values()]
    blocked += [
        json.loads(x)["question_ko"] for x in open(PRIVATE / "train/m1_lecture_only/qa.jsonl")
    ]
    blocked_grams = [tri(q) for q in blocked]
    from ktide.public_audit import concept_terms, matcher

    match = matcher(concept_terms())
    skip = set()
    for q, a in public:  # every concept pair a public QA touches
        hit = match(q + " " + a)
        skip |= {frozenset((x, y)) for x in hit for y in hit if x != y}
    items = plan_items(cards, concepts, unseen, args.seed, frozenset(skip))[: args.limit]

    examples = "\n".join(f"질문: {q}\n답: {a}" for q, a in public)
    body = (REPO_ROOT / PROMPT_FILE).read_text(encoding="utf-8").split("\n---\n", 1)[1].strip()
    head = f"[형식 예시]\n{examples}\n\n{body}\n\n문항:\n"
    notes: dict[str, str] = {}

    def call(chunk):
        parts = []
        for it in chunk:
            cards_txt = "\n".join(f"[지식 카드]\n{card_text(cards[c])}" for c in it["concepts"])
            extra = (
                f"\n[이전 결과의 문제] {notes[it['gold_qa_id']]}"
                if it["gold_qa_id"] in notes
                else ""
            )
            parts.append(
                f"[gold_qa_id] {it['gold_qa_id']}\n[질문 유형] {it['type']}\n"
                f"[개념] {', '.join(it['concepts'])}\n{cards_txt}{extra}"
            )
        return chunk, call_codex(head + "\n\n".join(parts) + "\n", args.model, args.reasoning)

    def problems(q: str, a: str) -> list[str]:
        out = []
        if not q.endswith("?"):
            out.append("질문은 물음표로 끝나는 한 문장")
        w, s = word_count(a), sentence_count(a)
        if not (10 <= w <= 25) or s > 2:
            out.append(f"답은 1~2문장 13~22어절(현재 {w}어절 {s}문장)")
        if re.search(r"(니다|요)\.?$", a.strip()):
            out.append('답은 평서형 "~다"로 끝낼 것')
        close = max((dice(tri(q), g) for g in blocked_grams), default=0)
        if close >= 0.8:
            out.append("기존 문항과 너무 비슷함, 다른 측면을 물을 것")
        return out

    results: dict[str, dict] = {}
    todo = list(items)
    for rnd in range(1, args.rounds + 1):
        if not todo:
            break
        chunks = [todo[i : i + 10] for i in range(0, len(todo), 10)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for chunk, raw in pool.map(call, chunks):
                try:
                    parsed = extract_json_array(raw["text"])
                except (ValueError, json.JSONDecodeError):
                    parsed = []
                ids = {it["gold_qa_id"] for it in chunk}
                for x in parsed:
                    if x.get("gold_qa_id") in ids and x.get("question") and x.get("answer"):
                        results[x["gold_qa_id"]] = {
                            "question": x["question"].strip(),
                            "answer": x["answer"].strip(),
                        }
        todo = []
        for it in items:
            r = results.get(it["gold_qa_id"])
            p = ["응답 누락"] if not r else problems(r["question"], r["answer"])
            if p:
                notes[it["gold_qa_id"]] = "; ".join(p)
                todo.append(it)
        print(f"round {rnd}: {len(results)} answered, {len(todo)} to redo")

    rng = random.Random(args.seed)
    seen_ids = [it["gold_qa_id"] for it in items if it["part"] == "seen"]
    rng.shuffle(seen_ids)
    dev = set(seen_ids[: len(seen_ids) // 2])
    args.out.mkdir(parents=True, exist_ok=True)
    kept, dropped = [], []
    with (args.out / "gold_qa.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            r = results.get(it["gold_qa_id"])
            if not r or it["gold_qa_id"] in {t["gold_qa_id"] for t in todo}:
                dropped.append(
                    {"gold_qa_id": it["gold_qa_id"], "reason": notes.get(it["gold_qa_id"])}
                )
                continue
            rec = {
                **it,
                **r,
                "split": "unseen"
                if it["part"] == "unseen"
                else ("dev" if it["gold_qa_id"] in dev else "report"),
                "words": word_count(r["answer"]),
                "max_similarity_to_existing": round(
                    max(dice(tri(r["question"]), g) for g in blocked_grams), 4
                ),
                "generator": {
                    "tool": "codex",
                    "model": args.model,
                    "reasoning": args.reasoning,
                    "prompt": PROMPT_FILE,
                },
                "verification": None,
            }
            kept.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = {
        "planned": len(items),
        "kept": len(kept),
        "dropped": dropped,
        "by_type": {t: sum(1 for k in kept if k["type"] == t) for t in MIX},
        "by_split": {
            s: sum(1 for k in kept if k["split"] == s) for s in ("dev", "report", "unseen")
        },
        "answer_words_mean": round(sum(k["words"] for k in kept) / len(kept), 2) if kept else None,
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
