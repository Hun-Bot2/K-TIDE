"""Intent matrix QA (assignment v1.5): one canonical answer per (concept, intent), asked
through short question templates.

Why: the v1.4 data already holds the right limitation answer for most failed Dev items, but
the model does not reach it from short course-style questions ("X의 한계 한 가지는?" never
appears in v1.4) or from the Korean term. Each concept gets six intents (definition, purpose,
mechanism, advantage, limitation, consequence). Every question form of one intent shares one
answer, and the intents of one concept have different answers, so similar wording with a
different intent maps to a different answer (the data-side idea of contrastive instruction
tuning; the loss is unchanged).

Steps (no teacher calls; answers are written by a manual writer, --manual-by):
  --export-todo DIR   chunks of (concept, intent) with the CKU field and v1.4 candidates
  --apply-manual JSON [{"key": "cid:intent", "answer": "..."} | {"key": ..., "pick": i}
                      | {"key": ..., "skip": "reason"}]  (skip: the intent does not fit the
                      concept, e.g. "Data Leakage를 쓰는 이유는?")
                      same answer checks as align_qa; accepted answers go to answers.jsonl
  (no flag)           write qa.jsonl from the accepted answers and the templates

Held out: (concept, type) of single-concept Gold items, as in augment_qa. Questions close to
Gold (0.6) or to any other eval item (0.8) are dropped.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path

from ktide.evalset.score import load_eval
from ktide.evalset.split_check import norm
from ktide.train_data.align_qa import form_problems, korean_names, term_problems
from ktide.train_data.assignment_qa import GOLD, PRIVATE
from ktide.train_data.augment_qa import Checker, gold_single

CKU = PRIVATE / "knowledge" / "cku_v3_1.jsonl"
CONCEPTS = PRIVATE / "knowledge" / "concept_map.json"
V14 = [
    PRIVATE / "train" / "assignment_v1_4" / "qa.jsonl",
    PRIVATE / "train" / "assignment_v1_4" / "extra.jsonl",
    PRIVATE / "train" / "assignment_v1_4_cov" / "qa.jsonl",
]
OUT = PRIVATE / "train" / "assignment_v1_5_matrix"
CHUNK = 60
PER_INTENT = 3  # questions per (concept, intent)

# intent -> (v1.4 question_type for candidates, CKU field, Gold type held out)
INTENTS = {
    "definition": ("definition", "definition_ko", "definition"),
    "purpose": ("reason", "purpose_ko", "reason"),
    "mechanism": ("mechanism", "mechanism_ko", "mechanism"),
    "advantage": (None, "purpose_ko", None),
    "limitation": ("limitation", "limitations_ko", None),
    "consequence": ("consequence", "purpose_ko", None),
}
PURPOSE_WORDS = ("이유", "목적", "왜", "역할", "필요")

# {t}: term; particles are filled from the term's final sound
TEMPLATES = {
    "definition": ["{t}{란} 무엇인가?", "{t}{란}?", "{t}의 정의는?", "{t}{는} 무엇을 뜻하는가?"],
    "purpose": [
        "{t}{를} 쓰는 이유는?", "{t}의 목적은?", "{t}{는} 왜 필요한가?", "{t}{는} 왜 쓰는가?"
    ],
    "mechanism": ["{t}{는} 어떻게 작동하는가?", "{t}의 작동 원리는?", "{t}{는} 어떻게 동작하는가?"],
    "advantage": ["{t}의 장점은?", "{t}의 장점 한 가지는?", "{t}{를} 쓰면 무엇이 좋은가?"],
    "limitation": [
        "{t}의 한계 한 가지는?", "{t}의 한계는?", "{t}의 단점은?", "{t}의 한계는 무엇인가?"
    ],
    "consequence": [
        "{t}{가} 없으면 어떻게 되는가?",
        "{t}{를} 쓰지 않으면 어떤 문제가 생기는가?",
        "{t}{를} 빼면 어떻게 되는가?",
    ],
}
PARTICLES = {"란": ("이란", "란"), "는": ("은", "는"), "를": ("을", "를"), "가": ("이", "가")}


def has_final(term: str) -> bool:
    """Whether the term, read aloud in Korean, ends in a consonant (batchim)."""
    t = term.strip().rstrip(")").split("(")[0].strip() or term
    ch = t[-1]
    if "가" <= ch <= "힣":
        return (ord(ch) - 0xAC00) % 28 != 0
    if ch.isdigit():
        return ch in "0136789"  # 영 일 삼 육 칠 팔 구
    if t.isupper() and len(t) <= 6 or not t[-1].isalpha():
        return ch.upper() in "LMNR"  # letter names: 엘 엠 엔 알
    w = t.lower()
    return w.endswith(("l", "m", "n", "ng", "c", "k"))


def fill(template: str, term: str) -> str:
    out = template.replace("{t}", term)
    final = has_final(term)
    for key, (with_final, without) in PARTICLES.items():
        out = out.replace("{" + key + "}", with_final if final else without)
    return out


def term_forms(m: dict) -> list[str]:
    en, ko = m["canonical_term"], (m.get("ko_name") or "").strip()
    forms = [en, *(a for a in (m.get("abbreviations") or []) if a != en)]
    if ko and ko != en and not ko.isascii():
        forms += [ko, f"{ko}({en})"]
    return forms


def read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def plan(cards: dict, held_out: set) -> list[str]:
    keys = []
    for cid, card in cards.items():
        for intent, (_, field, gold_type) in INTENTS.items():
            if gold_type and (cid, gold_type) in held_out:
                continue
            if intent == "mechanism" and not card.get(field):
                continue
            if intent == "limitation" and not card.get(field):
                continue
            keys.append(f"{cid}:{intent}")
    return keys


def candidates(rows: list[dict]) -> dict:
    """(concept, v1.4 type) -> answers, most frequent first."""
    out = collections.defaultdict(collections.Counter)
    for r in rows:
        if r.get("aug") == "term_ko" or not r.get("concepts"):
            continue
        t = r["question_type"]
        if t == "reason" and not any(w in r["question_ko"] for w in PURPOSE_WORDS):
            continue
        out[(r["concepts"][0], t)][r["answer_preserved_ko"]] += 1
    return {k: [a for a, _ in c.most_common(3)] for k, c in out.items()}


def check(key: str, answer: str, concepts: dict, chk: Checker) -> list[str]:
    cid, intent = key.split(":")
    q = fill(TEMPLATES[intent][0], concepts[cid]["canonical_term"])
    return (
        chk.answer(answer)
        + form_problems(q, answer)
        + term_problems(answer, korean_names([cid], concepts))
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--export-todo", type=Path, help="directory for todo chunks")
    ap.add_argument("--apply-manual", type=Path)
    ap.add_argument("--manual-by", default="claude-opus-5-5")
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    cards = {r["concept_id"]: r for r in read(CKU)}
    concepts = {c["concept_id"]: c for c in json.loads(CONCEPTS.read_text())["concepts"]}
    gold = read(GOLD)
    held_out = gold_single(gold)
    keys = plan(cards, held_out)
    rows14 = [r for p in V14 for r in read(p)]
    cand = candidates(rows14)
    chk = Checker([], [], [])

    acc_path = out / "answers.jsonl"
    accepted = {r["key"]: r for r in read(acc_path)} if acc_path.exists() else {}

    def cands(key):
        cid, intent = key.split(":")
        t = INTENTS[intent][0]
        return cand.get((cid, t), []) if t else []

    if args.apply_manual:
        items = json.loads(args.apply_manual.read_text(encoding="utf-8"))
        failed = []
        with acc_path.open("a", encoding="utf-8") as f:
            for it in items:
                key = it["key"]
                if key not in keys:
                    failed.append((key, "unknown key"))
                    continue
                if "skip" in it:
                    rec = {"key": key, "skip": it["skip"],
                           "by": {"tool": "claude-code", "model": args.manual_by}}
                    accepted[key] = rec
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    continue
                if "pick" in it:
                    answer, source = cands(key)[it["pick"]], f"v1_4_pick{it['pick']}"
                else:
                    answer, source = it["answer"].strip(), "manual"
                p = check(key, answer, concepts, chk)
                if p:
                    failed.append((key, "; ".join(p)))
                    continue
                rec = {"key": key, "answer": answer, "source": source,
                       "by": {"tool": "claude-code", "model": args.manual_by}}
                accepted[key] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"applied {len(items)}: accepted {len(accepted)}/{len(keys)}; failed {len(failed)}")
        for k, p in failed:
            print(f"  {k}: {p}")
        return 0

    todo = [k for k in keys if k not in accepted]
    if args.export_todo:
        args.export_todo.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(todo), CHUNK):
            lines = []
            for key in todo[i : i + CHUNK]:
                cid, intent = key.split(":")
                card, m = cards[cid], concepts[cid]
                field = INTENTS[intent][1]
                ko = m.get("ko_name") or ""
                lines.append(
                    f"[key] {key}\n[용어] {m['canonical_term']} / {ko}\n"
                    f"[정의] {card.get('definition_ko')}\n"
                    + (f"[CKU {field}] {card.get(field)}\n" if field != "definition_ko" else "")
                    + "".join(f"[후보 {j}] {a}\n" for j, a in enumerate(cands(key)))
                )
            (args.export_todo / f"chunk_{i // CHUNK:02d}.txt").write_text(
                "\n".join(lines), encoding="utf-8"
            )
        print(f"todo {len(todo)} of {len(keys)} in {(len(todo) + CHUNK - 1) // CHUNK} chunks")
        return 0

    if todo:
        print(f"note: {len(todo)} keys without an answer are skipped")
    if (out / "qa.jsonl").exists():
        raise SystemExit(f"{out}/qa.jsonl exists; never overwritten")
    ev = load_eval()
    gold_q = [g["question"] for g in gold]
    other_q = [it["question_ko"] for it in ev.values() if it.get("split") != "gold_qa"]
    guard = Checker(gold_q, other_q, [])
    rng = random.Random(args.seed)
    rows, dropped, seen = [], collections.Counter(), set()
    for key in keys:
        if key not in accepted or "skip" in accepted[key]:
            continue
        cid, intent = key.split(":")
        qs = [fill(t, f) for t in TEMPLATES[intent] for f in term_forms(concepts[cid])]
        rng.shuffle(qs)
        kept = []
        for q in qs:
            if norm(q) in seen:  # term forms that differ only in punctuation (Q/K/V vs Q·K·V)
                continue
            p = guard.question(q)
            if p:
                dropped[p[0][:12]] += 1
                continue
            kept.append(q)
            seen.add(norm(q))
            if len(kept) == PER_INTENT:
                break
        for j, q in enumerate(kept):
            rows.append({
                "qa_id": f"m-{cid}-{intent}-{j}",
                "question_ko": q,
                "answer_preserved_ko": accepted[key]["answer"],
                "concepts": [cid],
                "concept_id": cid,
                "question_type": intent,
                "aug": "matrix",
                "basis": "cku_v3_1+v1_4",
                "generator": accepted[key]["by"] | {"source": accepted[key]["source"]},
            })
    with (out / "qa.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "keys": len(keys),
        "answered": sum(k in accepted and "skip" not in accepted[k] for k in keys),
        "skipped": sum("skip" in accepted.get(k, {}) for k in keys),
        "rows": len(rows),
        "per_intent": collections.Counter(r["question_type"] for r in rows),
        "dropped_questions": dropped,
        "held_out_gold_pairs": len(held_out),
        "sha256": hashlib.sha256((out / "qa.jsonl").read_bytes()).hexdigest(),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
