"""Assignment QA v1.4: answers fitted to their question, English terms, Korean-term questions.

Qualitative review (2026-12-10) of the v1.3 data and the model trained on it:
  - v1.3 paraphrases kept the answer verbatim while the question form changed; about 27% of a
    random sample no longer answered the question as asked ("purpose?" -> "~ is a method").
    The trained model reproduced the same mismatch on evaluation questions.
  - Human ratings penalised answers that skip the verdict of a yes/no question and answers whose
    ending does not fit the question.
  - The professor penalises awkward English->Korean translated terms; technical terms stay English.
  - Questions using the Korean name of a term were answered correctly about half as often.

One teacher pass over every v1.2 and v1.3 row (prompts/codex_assignment_align.md) returns
  answer             the existing facts restated so they answer the question as asked, with
                     English technical terms ("" when the question asks for facts the answer lacks)
  question_ko_term   the same question with a common Korean name for its English term ("" if none)
Answers are checked: word limit, "~다" ending, a verdict first for yes/no questions, no
"because/in order to" ending for definition questions, no Korean name of the row's own concepts.
Korean-term questions get the v1.2 near-duplicate checks against Gold/evaluation/training questions.

Outputs (private) in data_private/train/assignment_v1_4/:
  qa.jsonl    the 906 v1.2 rows in the same order (the validation split stays the same); a row whose
              answer could not be realigned keeps its v1.2 answer (align_status says which)
  extra.jsonl v1.3 rows with realigned answers (rows the teacher declined are dropped) plus the
              Korean-term questions (aug "term_ko"), all with source_qa_id for --extra-train
  summary.json, raw/ (every teacher reply), accepted.jsonl (resume cache)

    uv run python -m ktide.train_data.align_qa [--limit N]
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
from ktide.professor import REPO_ROOT, load_professor_notebook
from ktide.train_data.assignment_qa import GOLD, PRIVATE
from ktide.train_data.augment_qa import Checker

V12 = PRIVATE / "train" / "assignment_v1_2" / "qa.jsonl"
V13 = PRIVATE / "train" / "assignment_v1_3_aug" / "qa.jsonl"
OUT = PRIVATE / "train" / "assignment_v1_4"
PROMPT_FILE = "prompts/codex_assignment_align.md"
BATCH = 15

WH = re.compile(r"무엇|어떻게|어떤|어느|왜|무슨|얼마|몇|어디|언제|누구|차이|이유")
YESNO_END = re.compile(r"[가까]\?$")
VERDICT = re.compile(r"^(아니다|그렇다|맞다|아니요|예[,.]|항상 그렇|반드시 그렇|그렇지 않)")
ASPECT = re.compile(
    r"(이유|목적|원인|역할|차이|한계|장점|단점|이점|문제|효과|결과|기준|방법|조건|핵심|목표|"
    r"아이디어|특징|용도|과정|구성|값|단위|대상|근거|기능|약점|전제|단계|순서|공식|요소|출력|입력)$"
)
DEFINITION = re.compile(r"(\S+?)(이란|란|은|는) 무엇인가\?$")
REASON_END = re.compile(r"(때문이다|위해서다)\.?$")


def is_yes_no(q: str) -> bool:
    return bool(YESNO_END.search(q.strip())) and not WH.search(q)


def form_problems(q: str, a: str) -> list[str]:
    out = []
    if is_yes_no(q) and not VERDICT.match(a.strip()):
        out.append('예/아니오 질문이므로 "아니다." 또는 "그렇다."로 시작할 것')
    m = DEFINITION.search(q.strip())
    if m and not ASPECT.search(m.group(1)) and REASON_END.search(a.strip()):
        out.append('정의 질문이므로 "~때문이다/~위해서다"가 아니라 정의로 끝낼 것')
    return out


def korean_names(cids: list[str], concepts: dict) -> list[tuple[str, str]]:
    """(Korean name, English term) of the row's concepts whose Korean name differs from it."""
    out = []
    for c in cids:
        m = concepts.get(c)
        if not m:
            continue
        en, ko = m["canonical_term"], (m.get("ko_name") or "").strip()
        if len(ko) >= 3 and ko != en and not ko.isascii():
            out.append((ko, en))
    return out


def term_problems(a: str, names: list[tuple[str, str]]) -> list[str]:
    hit = [f"{ko}→{en}" for ko, en in names if ko in a]
    return [f"전문 용어는 영어 원어로 쓸 것: {', '.join(hit)}"] if hit else []


def english_terms(cids: list[str], concepts: dict) -> str:
    out = []
    for c in cids:
        m = concepts.get(c)
        if m:
            out.append(", ".join([m["canonical_term"], *(m.get("abbreviations") or [])]))
    return "; ".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--limit", type=int, help="first N rows of each file (pilot)")
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--reasoning", default="high")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument(
        "--export-todo", type=Path, help="write the rows not yet accepted (for a manual writer)"
    )
    ap.add_argument(
        "--apply-manual",
        type=Path,
        help="JSON array in the teacher's output format, written by --manual-by; same checks",
    )
    ap.add_argument("--manual-by", default="claude-opus-5-5")
    args = ap.parse_args(argv)

    out = args.out
    (out / "raw").mkdir(parents=True, exist_ok=True)
    if (out / "qa.jsonl").exists():
        raise SystemExit(f"{out}/qa.jsonl exists; never overwritten")

    def read(p):
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]

    main_rows, aug_rows = read(V12), read(V13)
    if args.limit:
        main_rows, aug_rows = main_rows[: args.limit], aug_rows[: args.limit]
    rows = main_rows + aug_rows
    concepts = {
        c["concept_id"]: c
        for c in json.loads((PRIVATE / "knowledge/concept_map.json").read_text())["concepts"]
    }
    gold = [json.loads(x) for x in open(GOLD, encoding="utf-8")]
    public = json.loads((PRIVATE / "professor/public_qa_v2.json").read_text())["qa_pairs"]
    other_q = [q for q, _ in public] + list(load_professor_notebook().questions)
    other_q += [it["question_ko"] for it in load_eval().values()]

    accepted: dict[str, dict] = {}
    cache = out / "accepted.jsonl"
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            accepted[r["id"]] = r
    chk = Checker(
        [g["question"] for g in gold],
        other_q,
        [r["question_ko"] for r in read(V12) + read(V13)]
        + [r["term_q"] for r in accepted.values() if r.get("term_q")],
    )
    prompt_body = (REPO_ROOT / PROMPT_FILE).read_text(encoding="utf-8").split("\n---\n", 1)[1]
    examples = "\n".join(f"질문: {q}\n답: {a}" for q, a in public)
    notes: dict[str, str] = {}
    term_notes: dict[str, str] = {}
    limited = threading.Event()
    n_calls = [0]

    def item_text(r: dict) -> str:
        note = "; ".join(x for x in (notes.get(r["qa_id"]), term_notes.get(r["qa_id"])) if x)
        return (
            f"[qa_id] {r['qa_id']}\n[질문] {r['question_ko']}\n"
            f"[영어 용어] {english_terms(r.get('concepts') or [], concepts)}\n"
            f"[기존 답] {r['answer_preserved_ko']}"
            + (f"\n[이전 결과의 문제] {note}" if note else "")
        )

    def call(chunk):
        if limited.is_set():
            return chunk, None
        body = "\n\n".join(item_text(r) for r in chunk)
        prompt = f"[형식 예시]\n{examples}\n\n{prompt_body.strip()}\n\n문항:\n{body}\n"
        reply = call_codex(prompt, args.model, args.reasoning)
        with chk.lock:
            n_calls[0] += 1
            name = f"R_{n_calls[0]:04d}.json"
        (out / "raw" / name).write_text(
            json.dumps({"ids": [r["qa_id"] for r in chunk], **reply}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        if "usage limit" in (reply.get("text", "") + reply.get("stderr_tail", "")).lower():
            limited.set()
        return chunk, reply

    def handle(chunk, reply, by: dict | None = None) -> None:
        try:
            parsed = {x.get("qa_id"): x for x in extract_json_array(reply["text"])}
        except (ValueError, json.JSONDecodeError, TypeError):
            parsed = {}
        for r in chunk:
            x = parsed.get(r["qa_id"])
            if x is None:
                notes[r["qa_id"]] = "응답 누락"
                continue
            a = (x.get("answer") or "").strip()
            tq = (x.get("question_ko_term") or "").strip()
            names = korean_names(r.get("concepts") or [], concepts)
            if a:
                problems = chk.answer(a) + form_problems(r["question_ko"], a)
                problems += term_problems(a, names)
                if problems:
                    notes[r["qa_id"]] = "; ".join(problems)
                    continue
            term_ok = ""
            if tq:
                tp = chk.question(tq)
                if tp:
                    term_notes[r["qa_id"]] = "question_ko_term: " + "; ".join(tp)
                    tq = ""
                else:
                    term_ok = tq
                    chk.accept(tq)
            prev = accepted.get(r["qa_id"], {})
            accepted[r["qa_id"]] = {
                "id": r["qa_id"],
                "answer": a,
                "term_q": term_ok or prev.get("term_q", ""),
                **({"by": by} if by else {}),
            }
            notes.pop(r["qa_id"], None)
            if term_ok:
                term_notes.pop(r["qa_id"], None)

    todo = [r for r in rows if r["qa_id"] not in accepted]
    print(f"rows: {len(rows)}, already accepted: {len(rows) - len(todo)}", flush=True)
    if args.export_todo:
        args.export_todo.write_text(
            "\n\n".join(item_text(r) for r in todo) + "\n", encoding="utf-8"
        )
        print(f"wrote {len(todo)} rows to {args.export_todo}")
        return 0
    if args.apply_manual:
        by = {"tool": "claude-code", "model": args.manual_by, "prompt": PROMPT_FILE}
        reply = {"text": args.apply_manual.read_text(encoding="utf-8")}
        ids = {x.get("qa_id") for x in extract_json_array(reply["text"])}
        chunk = [r for r in todo if r["qa_id"] in ids]
        handle(chunk, reply, by)
        cache.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in accepted.values()),
            encoding="utf-8",
        )
        bad = {k: v for k, v in notes.items() if k in ids}
        print(f"applied {len(chunk)}: accepted now {len(accepted)}; failed checks {len(bad)}")
        for k, v in bad.items():
            print(f"  {k}: {v}")
        return 0
    for rnd in range(1, args.rounds + 1):
        todo = [r for r in todo if r["qa_id"] not in accepted]
        if not todo or limited.is_set():
            break
        chunks = [todo[i : i + BATCH] for i in range(0, len(todo), BATCH)]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for chunk, reply in pool.map(call, chunks):
                if reply is not None:
                    handle(chunk, reply)
        cache.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in accepted.values()),
            encoding="utf-8",
        )
        left = len(rows) - len(accepted)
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
    main_out, extra_out = [], []
    status_count: dict[str, int] = {}

    def status(s):
        status_count[s] = status_count.get(s, 0) + 1
        return s

    for r in main_rows:
        acc = accepted.get(r["qa_id"])
        row = dict(r)
        row["answer_v1_2"] = r["answer_preserved_ko"]
        if acc and acc["answer"]:
            row["answer_preserved_ko"] = acc["answer"]
            row["generator_align"] = acc.get("by") or generator
            row["align_status"] = status(
                "main_kept_same" if acc["answer"] == r["answer_preserved_ko"] else "main_rewritten"
            )
        else:
            row["align_status"] = status("main_declined_kept" if acc else "main_failed_kept")
        main_out.append(row)
    for r in aug_rows:
        acc = accepted.get(r["qa_id"])
        if not acc or not acc["answer"]:
            status("aug_declined_dropped" if acc else "aug_failed_dropped")
            continue
        row = dict(r)
        row["answer_v1_3"] = r["answer_preserved_ko"]
        row["answer_preserved_ko"] = acc["answer"]
        row["align_status"] = status(
            "aug_kept_same" if acc["answer"] == r["answer_preserved_ko"] else "aug_rewritten"
        )
        row["generator_align"] = acc.get("by") or generator
        extra_out.append(row)
    main_ids = {r["qa_id"] for r in main_rows}
    final_answer = {r["qa_id"]: r["answer_preserved_ko"] for r in main_out + extra_out}
    for r in main_rows + aug_rows:
        acc = accepted.get(r["qa_id"])
        if not acc or not acc.get("term_q") or r["qa_id"] not in final_answer:
            continue
        extra_out.append(
            {
                "qa_id": f"k-{r['qa_id']}",
                "concept_id": r.get("concept_id"),
                "concepts": r.get("concepts"),
                "domain": r.get("domain"),
                "source_qa_id": r["qa_id"] if r["qa_id"] in main_ids else r.get("source_qa_id"),
                "aug": "term_ko",
                "question_type": r.get("question_type"),
                "question_form": "term_ko",
                "question_ko": acc["term_q"],
                "answer_preserved_ko": final_answer[r["qa_id"]],
                "evidence": r.get("evidence"),
                "basis": r.get("basis"),
                "generator": acc.get("by") or generator,
            }
        )
        status("term_ko_added")

    for name, data in (("qa.jsonl", main_out), ("extra.jsonl", extra_out)):
        with (out / name).open("w", encoding="utf-8") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "sources": [str(V12.relative_to(REPO_ROOT)), str(V13.relative_to(REPO_ROOT))],
        "rows_in": {"main": len(main_rows), "aug": len(aug_rows)},
        "rows_out": {"main": len(main_out), "extra": len(extra_out)},
        "status": status_count,
        "teacher_calls": n_calls[0],
        "manual_rows": sum(1 for a in accepted.values() if a.get("by")),
        "sha256": {
            n: hashlib.sha256((out / n).read_bytes()).hexdigest()
            for n in ("qa.jsonl", "extra.jsonl")
        },
        "generator": generator,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
