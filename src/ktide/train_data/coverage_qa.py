"""Assignment QA v1.4 coverage: comparison, numeric calculation and yes/no judgment questions.

Evaluation questions are 17% comparison, but training rows were 4%; 48 of the 88 CKU contrast
pairs had no training row. No training row asked for a numeric calculation (only formula
descriptions). Yes/no questions need an answer that starts with the verdict.

Tasks (prompts/codex_assignment_coverage.md, common rules + one body each), inputs = CKU cards:
  M comparison  every CKU contrast pair -> two QA (a short "A와 B의 차이는?" + another angle)
  N calculation every CKU card with a formula -> two numeric problems; the teacher also returns a
                Python arithmetic check expression, evaluated here; the answer must contain its
                value (otherwise the item is sent back)
  J judgment    every CKU misconception -> one yes/no question with a verdict-first answer
Concept x type pairs held out for the Gold QA are skipped. Questions get the v1.2 near-duplicate
checks; answers get the v1.4 answer checks (ktide.train_data.align_qa).

    uv run python -m ktide.train_data.coverage_qa [--tasks M N J] [--limit N]
Output (private): data_private/train/assignment_v1_4_cov/ (qa.jsonl, summary.json, raw/,
accepted.jsonl)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ktide.evalset.score import load_eval
from ktide.judge import call_codex, extract_json_array
from ktide.professor import REPO_ROOT, load_professor_notebook
from ktide.train_data.align_qa import english_terms, form_problems, korean_names, term_problems
from ktide.train_data.assignment_qa import CKU, GOLD, PRIVATE, card_text, tri
from ktide.train_data.augment_qa import Checker, gold_single

V12 = PRIVATE / "train" / "assignment_v1_2" / "qa.jsonl"
V13 = PRIVATE / "train" / "assignment_v1_3_aug" / "qa.jsonl"
OUT = PRIVATE / "train" / "assignment_v1_4_cov"
PROMPT_FILE = "prompts/codex_assignment_coverage.md"
BATCH = {"M": 8, "N": 6, "J": 10}
TYPE = {"M": "comparison", "N": "calculation", "J": "misconception"}
SAFE = re.compile(r"^[0-9eE.+\-*/() ,]*$")
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def task_prompts() -> dict[str, str]:
    _, common, m, n, j = (REPO_ROOT / PROMPT_FILE).read_text(encoding="utf-8").split("\n---\n")
    return {
        t: f"{common.strip()}\n\n{body.strip()}" for t, body in zip("MNJ", (m, n, j), strict=True)
    }


def eval_check(expr: str) -> float | None:
    """Value of a plain arithmetic expression with log/exp/sqrt; None if not allowed or invalid."""
    stripped = re.sub(r"\b(log|exp|sqrt)\b", "", expr)
    if not expr.strip() or not SAFE.match(stripped):
        return None
    try:
        v = eval(  # noqa: S307 — restricted to digits, operators and three math functions
            expr, {"__builtins__": {}}, {"log": math.log, "exp": math.exp, "sqrt": math.sqrt}
        )
    except Exception:  # noqa: BLE001
        return None
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else None


def answer_has_value(answer: str, value: float) -> bool:
    for s in NUM.findall(answer.replace(",", "")):
        x = float(s)
        decimals = len(s.split(".")[1]) if "." in s else 0
        if abs(x - value) <= max(0.5 * 10**-decimals, 1e-9) + 1e-9 or math.isclose(
            x, value, rel_tol=0.01
        ):
            return True
    return False


def plan(cards: dict, held_out: set) -> list[dict]:
    items, seen = [], set()
    for cid, card in cards.items():
        for x in card.get("contrast_with") or []:
            other = x.get("concept_id")
            pair = tuple(sorted([cid, other]))
            if other not in cards or pair in seen:
                continue
            if (cid, "comparison") in held_out and (other, "comparison") in held_out:
                continue
            seen.add(pair)
            diffs = [
                y.get("difference_ko")
                for a, b in (pair, pair[::-1])
                for y in cards[a].get("contrast_with") or []
                if y.get("concept_id") == b
            ]
            items.append(
                {
                    "id": f"m-{pair[0]}--{pair[1]}",
                    "task": "M",
                    "concepts": list(pair),
                    "diff": [d for d in diffs if d],
                }
            )
    for cid, card in cards.items():
        if card.get("formula") and (cid, "calculation") not in held_out:
            items.append({"id": f"n-{cid}", "task": "N", "concepts": [cid]})
    for cid, card in cards.items():
        mis = card.get("misconceptions_ko") or []
        mis = [mis] if isinstance(mis, str) else mis
        if (cid, "misconception") in held_out:
            continue
        for k, text in enumerate(mis, 1):
            items.append({"id": f"j-{cid}-{k}", "task": "J", "concepts": [cid], "mis": text})
    return items


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--tasks", nargs="+", choices=list("MNJ"), default=list("MNJ"))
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
    cards = {json.loads(x)["concept_id"]: json.loads(x) for x in open(CKU, encoding="utf-8")}
    concepts = {
        c["concept_id"]: c
        for c in json.loads((PRIVATE / "knowledge/concept_map.json").read_text())["concepts"]
    }
    gold = [json.loads(x) for x in open(GOLD, encoding="utf-8")]
    public = json.loads((PRIVATE / "professor/public_qa_v2.json").read_text())["qa_pairs"]
    other_q = [q for q, _ in public] + list(load_professor_notebook().questions)
    other_q += [it["question_ko"] for it in load_eval().values()]
    train_q = [
        json.loads(x)["question_ko"]
        for p in (V12, V13)
        for x in p.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    items = [it for it in plan(cards, gold_single(gold)) if it["task"] in args.tasks]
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
    chk = Checker(
        [g["question"] for g in gold],
        other_q,
        train_q + [q["question"] for r in accepted.values() for q in r.get("qa", [])],
    )
    prompts = task_prompts()
    examples = "\n".join(f"질문: {q}\n답: {a}" for q, a in public)
    notes: dict[str, str] = {}
    skipped: dict[str, str] = {}
    limited = threading.Event()
    n_calls = [0]

    def item_text(it: dict) -> str:
        head = (
            f"[qa_id] {it['id']}\n[영어 용어] {english_terms(it['concepts'], concepts)}\n"
            + "\n".join(f"[지식 카드]\n{card_text(cards[c])}" for c in it["concepts"])
        )
        if it["task"] == "M":
            head += f"\n[차이] {json.dumps(it['diff'], ensure_ascii=False)}"
        if it["task"] == "J":
            head += f"\n[오해] {it['mis']}"
        note = notes.get(it["id"])
        return head + (f"\n[이전 결과의 문제] {note}" if note else "")

    def call(task_chunk):
        task, chunk = task_chunk
        if limited.is_set():
            return task, chunk, None
        body = "\n\n".join(item_text(it) for it in chunk)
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

    def check_qa(it: dict, q: str, a: str, extra: list) -> list[str]:
        names = korean_names(it["concepts"], concepts)
        return (
            chk.question(q, extra) + chk.answer(a) + form_problems(q, a) + term_problems(a, names)
        )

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
            if task == "J":
                pairs = [{"question": x.get("question") or "", "answer": x.get("answer") or ""}]
            else:
                pairs = x.get("items") or []
            pairs = [
                {k: (str(v) if v is not None else "").strip() for k, v in p.items()} for p in pairs
            ]
            if not pairs or all(not p.get("question") and not p.get("answer") for p in pairs):
                skipped[it["id"]] = "teacher declined"
                notes.pop(it["id"], None)
                continue
            good, problems = [], []
            for p in pairs[:2]:
                q, a = p.get("question", ""), p.get("answer", "")
                pr = check_qa(it, q, a, [tri(g["question"]) for g in good])
                if task == "N" and not pr:
                    v = eval_check(p.get("check", ""))
                    if v is None:
                        pr = ["check는 숫자와 + - * / ** ( ), log, exp, sqrt만 쓴 Python 산술식"]
                    elif not answer_has_value(a, v):
                        pr = [f"답의 수치가 check 값({v:.4g})과 다름, 다시 계산할 것"]
                if pr:
                    problems += pr
                else:
                    extra = {"check": p["check"]} if task == "N" else {}
                    good.append({"question": q, "answer": a, **extra})
            need = 1 if task == "J" else 2
            if len(good) >= need:
                for g in good:
                    chk.accept(g["question"])
                accepted[it["id"]] = {"id": it["id"], "task": task, "qa": good}
                notes.pop(it["id"], None)
            else:
                notes[it["id"]] = "; ".join(dict.fromkeys(problems)) or "문항 수 부족"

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
        left = sum(it["id"] not in accepted and it["id"] not in skipped for it in items)
        print(f"round {rnd}: accepted {len(accepted)}, left {left}", flush=True)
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
        for k, g in enumerate(r["qa"], 1):
            c0 = it["concepts"][0]
            rows.append(
                {
                    "qa_id": f"{it['id']}-{k}",
                    "concept_id": c0,
                    "concepts": it["concepts"],
                    "domain": concepts.get(c0, {}).get("domain"),
                    "aug": f"coverage_{TYPE[it['task']]}",
                    "question_type": TYPE[it["task"]],
                    "question_ko": g["question"],
                    "answer_preserved_ko": g["answer"],
                    **({"check": g["check"]} if "check" in g else {}),
                    "evidence": [
                        {"cku": c, "version": cards[c].get("version")} for c in it["concepts"]
                    ],
                    "basis": "cku",
                    "generator": generator,
                }
            )
    with (out / "qa.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "cku": str(CKU.relative_to(REPO_ROOT)),
        "planned_items": {t: sum(it["task"] == t for it in items) for t in args.tasks},
        "accepted_items": {t: sum(r["task"] == t for r in accepted.values()) for t in args.tasks},
        "declined_by_teacher": sorted(skipped),
        "dropped": sorted(
            it["id"] for it in items if it["id"] not in accepted and it["id"] not in skipped
        ),
        "rows": len(rows),
        "rows_by_type": {t: sum(r["question_type"] == t for r in rows) for t in TYPE.values()},
        "teacher_calls": n_calls[0],
        "sha256_qa": hashlib.sha256((out / "qa.jsonl").read_bytes()).hexdigest(),
        "generator": generator,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k not in ("dropped",)},
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
