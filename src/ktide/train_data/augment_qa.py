"""Assignment QA v1.3 augmentation: more ways to reach the same course knowledge.

Diagnosis (2026-12-10, diag v1, F2 on Dev): for about half of the failed limitation/consequence
questions the fact was in the training QA, but the model did not retrieve it when the question
was phrased differently. "Why" facts were not answered when asked as "what goes wrong without
it". Some CKU limitation/misconception/formula fields were never turned into QA.

Three tasks, one teacher prompt each (prompts/codex_assignment_aug.md):
  A paraphrase  every v1.2 row -> two new questions in different forms, answer kept verbatim
  B inversion   every v1.2 "reason" row -> a consequence question and an answer restated from
                the same facts (the teacher may decline when the inverse does not follow)
  C cku_field   CKU v3.1 limitation / misconception / formula fields that no v1.2 QA asks about
                -> one QA each (types limitation / misconception / calculation). Concept x type
                combinations held out for the Gold QA stay excluded, as in v1.2.

Inputs are the v1.2 training QA and the CKU cards only; evaluation references are never shown.
Every generated question is checked like v1.2: near-duplicates of Gold QA (Dice >= 0.6) or of
evaluation/professor questions and other training questions (>= 0.8) are sent back for a
different question, then dropped. A questions must also differ from their source question
(Dice < 0.7) and from each other.

Rows carry ``source_qa_id`` (A, B). Training appends these rows to the training split only and
drops rows whose source is a validation row (ktide.train.data, --extra-train), so validation
answers never leak into training.

    uv run python -m ktide.train_data.augment_qa [--tasks A B C] [--limit N]
Output (private): data_private/train/assignment_v1_3_aug/qa.jsonl, summary.json, raw/ (every
teacher reply), accepted.jsonl (resume cache; a rerun skips accepted items).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ktide.evalset.score import load_eval
from ktide.judge import call_codex, extract_json_array
from ktide.metrics import WORD_LIMIT, word_count
from ktide.professor import REPO_ROOT, load_professor_notebook
from ktide.train_data.assignment_qa import (
    CKU,
    CLOSE_TO_GOLD,
    CLOSE_TO_OTHERS,
    GOLD,
    OVERRIDES,
    PRIVATE,
    card_text,
    dice,
    tri,
)

SRC = PRIVATE / "train" / "assignment_v1_2" / "qa.jsonl"
OUT = PRIVATE / "train" / "assignment_v1_3_aug"
INVENTORY = PRIVATE / "research" / "coverage_v1" / "unit_inventory.jsonl"
PROMPT_FILE = "prompts/codex_assignment_aug.md"
FORMS = ("short", "situation", "purpose", "contrast", "term")
CLOSE_TO_SOURCE = 0.7
C_FIELDS = {
    "limitations_ko": "limitation",
    "misconceptions_ko": "misconception",
    "formula": "calculation",
}
BATCH = {"A": 15, "B": 10, "C": 10}


def task_prompts() -> dict[str, str]:
    parts = (REPO_ROOT / PROMPT_FILE).read_text(encoding="utf-8").split("\n---\n")
    _, a, b, c = parts
    return {"A": a.strip(), "B": b.strip(), "C": c.strip()}


def gold_single(gold: list[dict]) -> set[tuple[str, str]]:
    return {(g["concepts"][0], g["type"]) for g in gold if len(g["concepts"]) == 1}


def plan(src: list[dict], inventory: list[dict], held_out: set) -> list[dict]:
    items = [{"id": f"p-{r['qa_id']}", "task": "A", "src": r} for r in src]
    items += [
        {"id": f"i-{r['qa_id']}", "task": "B", "src": r}
        for r in src
        if r["question_type"] == "reason"
    ]
    for u in inventory:
        qtype = C_FIELDS.get(u["field"])
        if qtype and not u["same_type_qa_ids"] and (u["concept_id"], qtype) not in held_out:
            items.append({"id": f"c-{u['unit_id']}", "task": "C", "unit": u, "type": qtype})
    return items


def term_line(cids: list[str], concepts: dict, english_only: set) -> str:
    out = []
    for c in cids:
        m = concepts.get(c)
        if not m:
            continue
        names = [f"영어 {m['canonical_term']}"]
        if m.get("ko_name") and c not in english_only:
            names.append(f"한국어 {m['ko_name']}")
        if m.get("abbreviations"):
            names.append("약어 " + ", ".join(m["abbreviations"]))
        out.append(f"{c}: " + " / ".join(names))
    return "; ".join(out)


def item_text(it: dict, cards: dict, concepts: dict, english_only: set, note: str) -> str:
    extra = f"\n[이전 결과의 문제] {note}" if note else ""
    if it["task"] in ("A", "B"):
        r = it["src"]
        text = (
            f"[qa_id] {it['id']}\n[개념] {', '.join(r['concepts'])}\n"
            f"[표기] {term_line(r['concepts'], concepts, english_only)}\n"
            f"[기존 질문] {r['question_ko']}\n[모범 답] {r['answer_preserved_ko']}"
        )
        if it["task"] == "B":
            text += "\n" + "\n".join(
                f"[지식 카드]\n{card_text(cards[c])}" for c in r["concepts"] if c in cards
            )
        return text + extra
    u = it["unit"]
    return (
        f"[qa_id] {it['id']}\n[질문 유형] {it['type']}\n[개념] {u['concept_id']}\n"
        f"[표기] {term_line([u['concept_id']], concepts, english_only)}\n"
        f"[대상 내용] {json.dumps(u['reference'], ensure_ascii=False)}\n"
        f"[지식 카드]\n{card_text(cards[u['concept_id']])}{extra}"
    )


class Checker:
    """Question checks shared by all tasks (v1.2 rules) plus answer format checks."""

    def __init__(self, gold_q: list[str], other_q: list[str], train_q: list[str]):
        self.gold = [tri(q) for q in gold_q]
        self.other = [tri(q) for q in other_q]
        self.train = [tri(q) for q in train_q]
        self.lock = threading.Lock()

    def question(self, q: str, extra: list[set] = ()) -> list[str]:
        if not q.endswith("?"):
            return ["질문은 물음표로 끝나는 한 문장"]
        g = tri(q)
        if max((dice(g, x) for x in self.gold), default=0) >= CLOSE_TO_GOLD:
            return ["평가 문항과 비슷함, 다른 측면이나 표현으로 물을 것"]
        if max((dice(g, x) for x in self.other), default=0) >= CLOSE_TO_OTHERS:
            return ["기존 문항과 너무 비슷함, 다른 표현으로 물을 것"]
        if max((dice(g, x) for x in [*self.train, *extra]), default=0) >= CLOSE_TO_OTHERS:
            return ["다른 학습 문항과 너무 비슷함"]
        return []

    def answer(self, a: str) -> list[str]:
        out = []
        w = word_count(a)
        if not 1 <= w <= WORD_LIMIT:
            out.append(f"답은 {WORD_LIMIT}어절 이하(현재 {w}어절)")
        if re.search(r"((?<!아)니다|요)\.?$", a.strip()):  # 아니다 is plain form
            out.append('답은 평서형 "~다"로 끝낼 것')
        return out

    def accept(self, q: str) -> None:
        with self.lock:
            self.train.append(tri(q))


def check_a(x: dict, src_q: str, chk: Checker) -> tuple[list[dict], list[str]]:
    """Valid questions of one A reply (at most two, distinct forms) and the problems found."""
    good, problems, forms = [], [], set()
    src = tri(src_q)
    for q in x.get("questions") or []:
        text, form = (q.get("question") or "").strip(), q.get("form")
        if form not in FORMS or form in forms:
            problems.append("form은 목록 중 서로 다른 두 가지")
            continue
        if (not good and form != "short") or (good and form == "short"):
            problems.append("첫 질문은 short, 두 번째는 short가 아닌 형태")
            continue
        if dice(tri(text), src) >= CLOSE_TO_SOURCE:
            problems.append("기존 질문과 표현이 너무 비슷함, 묻는 각도를 바꿀 것")
            continue
        p = chk.question(text, [tri(g["question"]) for g in good])
        if p:
            problems += p
            continue
        forms.add(form)
        good.append({"form": form, "question": text})
    return good[:2], problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--tasks", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"])
    ap.add_argument("--limit", type=int, help="items per task (pilot)")
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--reasoning", default="high")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)

    out = args.out
    (out / "raw").mkdir(parents=True, exist_ok=True)
    if (out / "qa.jsonl").exists():
        raise SystemExit(f"{out}/qa.jsonl exists; never overwritten")
    src = [json.loads(x) for x in SRC.read_text(encoding="utf-8").splitlines() if x.strip()]
    cards = {json.loads(x)["concept_id"]: json.loads(x) for x in open(CKU, encoding="utf-8")}
    concepts = {
        c["concept_id"]: c
        for c in json.loads((PRIVATE / "knowledge/concept_map.json").read_text())["concepts"]
    }
    english_only = (
        set(json.loads(OVERRIDES.read_text())["english"]) if OVERRIDES.exists() else set()
    )
    gold = [json.loads(x) for x in open(GOLD, encoding="utf-8")]
    inventory = [json.loads(x) for x in open(INVENTORY, encoding="utf-8")]
    public = json.loads((PRIVATE / "professor/public_qa_v2.json").read_text())["qa_pairs"]
    other_q = [q for q, _ in public] + list(load_professor_notebook().questions)
    other_q += [it["question_ko"] for it in load_eval().values()]

    items = [it for it in plan(src, inventory, gold_single(gold)) if it["task"] in args.tasks]
    if args.limit:
        items = [
            it for t in args.tasks for it in [x for x in items if x["task"] == t][: args.limit]
        ]

    accepted: dict[str, dict] = {}
    cache = out / "accepted.jsonl"
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            accepted[r["id"]] = r
    skipped: dict[str, str] = {}
    chk = Checker(
        [g["question"] for g in gold],
        other_q,
        [r["question_ko"] for r in src]
        + [q["question"] for r in accepted.values() for q in r.get("questions", [])],
    )
    prompts = task_prompts()
    examples = "\n".join(f"질문: {q}\n답: {a}" for q, a in public)
    notes: dict[str, str] = {}
    limited = threading.Event()
    n_calls = [0]

    def call(task_chunk):
        task, chunk = task_chunk
        if limited.is_set():
            return task, chunk, None
        body = "\n\n".join(
            item_text(it, cards, concepts, english_only, notes.get(it["id"], "")) for it in chunk
        )
        prompt = f"[형식 예시]\n{examples}\n\n{prompts[task]}\n\n문항:\n{body}\n"
        reply = call_codex(prompt, args.model, args.reasoning)
        with chk.lock:
            n_calls[0] += 1
            name = f"{task}_{n_calls[0]:04d}.json"
        (out / "raw" / name).write_text(
            json.dumps({"ids": [it["id"] for it in chunk], **reply}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        if "usage limit" in (reply.get("text", "") + reply.get("stderr_tail", "")).lower():
            limited.set()
        return task, chunk, reply

    def handle(task, chunk, reply) -> None:
        try:
            parsed = {x.get("qa_id"): x for x in extract_json_array(reply["text"])}
        except (ValueError, json.JSONDecodeError, TypeError):
            parsed = {}
        for it in chunk:
            x = parsed.get(it["id"])
            if x is None:
                notes[it["id"]] = "응답 누락"
                continue
            if task == "A":
                good, problems = check_a(x, it["src"]["question_ko"], chk)
                if len(good) == 2:
                    for g in good:
                        chk.accept(g["question"])
                    accepted[it["id"]] = {"id": it["id"], "task": "A", "questions": good}
                    notes.pop(it["id"], None)
                else:
                    notes[it["id"]] = "; ".join(dict.fromkeys(problems)) or "질문 두 개가 필요"
                continue
            q, a = (x.get("question") or "").strip(), (x.get("answer") or "").strip()
            if task == "B" and not q and not a:
                skipped[it["id"]] = "teacher: inverse does not follow from the facts"
                notes.pop(it["id"], None)
                continue
            problems = chk.question(q) + chk.answer(a)
            if problems:
                notes[it["id"]] = "; ".join(problems)
                continue
            chk.accept(q)
            accepted[it["id"]] = {"id": it["id"], "task": task, "question": q, "answer": a}
            notes.pop(it["id"], None)

    todo = [it for it in items if it["id"] not in accepted]
    print(f"items: {len(items)}, already accepted: {len(items) - len(todo)}", flush=True)
    for rnd in range(1, args.rounds + 1):
        todo = [it for it in todo if it["id"] not in accepted and it["id"] not in skipped]
        if not todo or limited.is_set():
            break
        chunks = [
            (t, group[i : i + BATCH[t]])
            for t in args.tasks
            for group in [[it for it in todo if it["task"] == t]]
            for i in range(0, len(group), BATCH[t])
        ]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for task, chunk, reply in pool.map(call, chunks):
                if reply is not None:
                    handle(task, chunk, reply)
        cache.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in accepted.values()),
            encoding="utf-8",
        )
        left = [it for it in todo if it["id"] not in accepted and it["id"] not in skipped]
        print(f"round {rnd}: accepted {len(accepted)}, left {len(left)}", flush=True)
    if limited.is_set():
        print("STOPPED: teacher usage limit reached; rerun later (accepted items are kept)")
        return 1

    generator = {
        "tool": "codex",
        "model": args.model,
        "reasoning": args.reasoning,
        "prompt": PROMPT_FILE,
    }
    rows = []
    for it in items:
        r = accepted.get(it["id"])
        if not r:
            continue
        if it["task"] in ("A", "B"):
            s = it["src"]
            base = {
                "concept_id": s["concept_id"],
                "concepts": s["concepts"],
                "domain": s.get("domain"),
                "source_qa_id": s["qa_id"],
                "evidence": s.get("evidence"),
                "basis": s.get("basis"),
            }
            if it["task"] == "A":
                for k, q in enumerate(r["questions"], 1):
                    rows.append(
                        base
                        | {
                            "qa_id": f"{it['id']}-{k}",
                            "aug": "paraphrase",
                            "question_type": s["question_type"],
                            "question_form": q["form"],
                            "question_ko": q["question"],
                            "answer_preserved_ko": s["answer_preserved_ko"],
                        }
                    )
            else:
                rows.append(
                    base
                    | {
                        "qa_id": it["id"],
                        "aug": "inversion",
                        "question_type": "consequence",
                        "question_ko": r["question"],
                        "answer_preserved_ko": r["answer"],
                    }
                )
        else:
            u = it["unit"]
            card = cards[u["concept_id"]]
            rows.append(
                {
                    "qa_id": it["id"],
                    "concept_id": u["concept_id"],
                    "concepts": [u["concept_id"]],
                    "domain": concepts.get(u["concept_id"], {}).get("domain"),
                    "aug": "cku_field",
                    "unit_id": u["unit_id"],
                    "question_type": it["type"],
                    "question_ko": r["question"],
                    "answer_preserved_ko": r["answer"],
                    "evidence": [{"cku": u["concept_id"], "version": card.get("version")}],
                    "basis": "cku",
                }
            )
    for row in rows:
        row["generator"] = generator
    with (out / "qa.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    planned = {t: sum(it["task"] == t for it in items) for t in args.tasks}
    done = {
        t: sum(r["task"] == t for r in accepted.values() if r["id"] in {i["id"] for i in items})
        for t in args.tasks
    }
    summary = {
        "source": str(SRC.relative_to(REPO_ROOT)),
        "cku": str(CKU.relative_to(REPO_ROOT)),
        "inventory": str(INVENTORY.relative_to(REPO_ROOT)),
        "planned_items": planned,
        "accepted_items": done,
        "declined_by_teacher": sorted(skipped),
        "dropped": sorted(
            it["id"] for it in items if it["id"] not in accepted and it["id"] not in skipped
        ),
        "rows": len(rows),
        "rows_by_aug": {
            a: sum(r["aug"] == a for r in rows) for a in ("paraphrase", "inversion", "cku_field")
        },
        "teacher_calls": n_calls[0],
        "sha256_qa": hashlib.sha256((out / "qa.jsonl").read_bytes()).hexdigest(),
        "generator": generator,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k not in ("dropped", "declined_by_teacher")},
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
