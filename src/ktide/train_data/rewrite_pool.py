"""Teacher rewriting of stage-1 pool rows (DistilQwen2.5 black-box KD, rewriting step only).

Experiment (2026-12-08, user decision): does teacher rewriting of the public pool help, and is one
teacher enough or should two (GPT, Claude) be combined? DistilQwen2.5 §3.1: a rewriting agent
rewrites instructions "faithful to the original intent and task category" and the teacher
generates the responses (CoT encouraged only for complex tasks); a verification agent checks
factual correctness. The paper gives no prompts, no per-agent ablation and no one-vs-many-teacher
comparison (teachers were split by language: Qwen-max for Chinese, GPT-4/4o otherwise).

Here: one teacher call per batch does rewriting + response + a correctness self-check, in the
row's own language (no translation, no answer-length or format change toward the course style),
so only the "teacher rewriting" factor differs from the as-is pool. Expansion and selection agents
are not used.

Sample: ``--n`` domain rows (``source_role == "domain"``), stratified by source, fixed seed. All
teachers rewrite the same rows, so arms are paired.

Output (private): data_private/train/stage1_rewrite_v1/<teacher>/qa.jsonl, one row per input row
with ``provenance: "llm_teacher"``, the teacher model, prompt version and the original ``qa_id``;
raw teacher replies go to raw/ (kept, never overwritten). Existing rows are skipped on rerun.

Arms (``--build-arms``): the rows every listed teacher rewrote, minus rows whose rewrite is over
MAX_TOKENS or whose rewritten question is a near-duplicate (Dice >= 0.8) of an evaluation, Gold QA
or professor question; the same original rows go to the as-is arm, so arms stay paired.
Output: data_private/train/stage1_rw_v1/<arm>/qa.jsonl + summary.json (rows, tokens per arm).

Claude as teacher was stopped on 2026-12-08: its safeguards rejected most batches (the request is
to produce training data for another model). We do not work around that; arms use GPT only.

Usage:
    uv run python -m ktide.train_data.rewrite_pool --teacher gpt --n 12            # pilot
    uv run python -m ktide.train_data.rewrite_pool --teacher gpt --n 5000 --workers 4
    uv run python -m ktide.train_data.rewrite_pool --build-arms --teachers gpt
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ktide.judge import call_claude, call_codex
from ktide.professor import REPO_ROOT

POOL = REPO_ROOT / "data_private" / "train" / "stage1_pool_v1" / "qa.jsonl"
OUT = REPO_ROOT / "data_private" / "train" / "stage1_rewrite_v1"
ARMS = REPO_ROOT / "data_private" / "train" / "stage1_rw_v1"
PROMPT_VERSION = "rw-v1"
SEED = 0
TEACHERS = {"gpt": ("codex", "gpt-6.2-sol"), "claude": ("claude", "claude-opus-5-5")}

PROMPT = """You are the rewriting agent of an instruction-data distillation pipeline.
For each item below (an instruction and its original response from a public ML/NLP dataset):
1. Rewrite the instruction to improve its quality and clarity, staying faithful to the original
   intent and task category. Keep the same language as the original.
2. Write your own high-quality response to the rewritten instruction, in the same language.
   Be factually correct and complete but not padded. Use step-by-step reasoning only for complex
   tasks (math, code, multi-step logic). The original response is a reference, not a template:
   fix any errors it contains. Do not add citations, links or references.
3. Check your response for factual errors before answering.
Return ONLY a JSON array, one object per item, in input order:
[{"id": "...", "instruction": "...", "response": "...", "fixed_original_error": true/false}]

Items:
"""


def sample(rows: list[dict], n: int, seed: int = SEED) -> list[dict]:
    """Stratified by source, proportional to source size, deterministic."""
    domain = [r for r in rows if r["source_role"] == "domain"]
    by = defaultdict(list)
    for r in domain:
        by[r["source"]].append(r)
    rng = random.Random(seed)
    picked = []
    for src in sorted(by):
        group = sorted(by[src], key=lambda r: r["qa_id"])
        k = round(n * len(group) / len(domain))
        picked += rng.sample(group, min(k, len(group)))
    picked.sort(key=lambda r: r["qa_id"])
    return picked[:n]


def parse_array(text: str) -> list:
    """The reply's JSON array. Responses may contain code fences (```python), so the whole text is
    tried first and only an outer fence (the reply starting with ```) is stripped."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text[: text.rfind("```")] if text.rstrip().endswith("```") else text
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < 0:
        raise ValueError("no JSON array in reply")
    return json.loads(text[start : end + 1])


def batch_prompt(batch: list[dict]) -> str:
    items = [
        {"id": r["qa_id"], "instruction": r["question_ko"], "original_response": r["answer_ko"]}
        for r in batch
    ]
    return PROMPT + json.dumps(items, ensure_ascii=False, indent=1)


def call(teacher: str, prompt: str) -> dict:
    backend, model = TEACHERS[teacher]
    if backend == "codex":
        return call_codex(prompt, model, "medium")
    return call_claude(prompt, "You are a careful data-rewriting assistant.", prompt, model)


def merge(batch: list[dict], reply: dict, teacher: str) -> list[dict]:
    try:
        items = {x["id"]: x for x in parse_array(reply.get("text", "")) if isinstance(x, dict)}
    except Exception:
        return []
    out = []
    for r in batch:
        x = items.get(r["qa_id"]) or {}
        q = str(x.get("instruction", "")).strip()
        a = str(x.get("response", "")).strip()
        if not q or not a:
            continue
        out.append(
            {
                "qa_id": f"{r['qa_id']}-{teacher}",
                "orig_qa_id": r["qa_id"],
                "source": r["source"],
                "source_role": r["source_role"],
                "language": r["language"],
                "concepts": r["concepts"],
                "concept_id": r["concept_id"],
                "touches_unseen": r["touches_unseen"],
                "question_ko": q,
                "answer_ko": a,
                "fixed_original_error": bool(x.get("fixed_original_error")),
                "provenance": "llm_teacher",
                "teacher": TEACHERS[teacher][1],
                "prompt_version": PROMPT_VERSION,
                "basis": "teacher_rewrite",
            }
        )
    return out


def recover(todo: list[dict], raw_dir: Path, teacher: str) -> list[dict]:
    """Rows for still-missing ids found in saved teacher replies (first valid reply wins)."""
    left = {r["qa_id"]: r for r in todo}
    out = []
    for raw in sorted(raw_dir.glob("*.json")):
        if not left:
            break
        try:
            reply = json.loads(raw.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for row in merge(list(left.values()), reply, teacher):
            if left.pop(row["orig_qa_id"], None) is not None:
                out.append(row)
    return out


def build_arms(teachers: list[str], src: Path = OUT, out: Path = ARMS) -> dict:
    from transformers import AutoTokenizer

    from ktide.evalset.split_check import norm
    from ktide.train_data.stage1_pool import MAX_TOKENS, LeakIndex, eval_questions

    if out.exists():
        raise SystemExit(f"{out} exists; arms are never overwritten (make a new version)")
    pool = {json.loads(line)["qa_id"]: json.loads(line) for line in POOL.open(encoding="utf-8")}
    rewritten = {
        t: {(r := json.loads(line))["orig_qa_id"]: r for line in (src / t / "qa.jsonl").open()}
        for t in teachers
    }
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    leak = LeakIndex(eval_questions())
    n_tokens = lambda r: len(tok(r["question_ko"] + "\n" + r["answer_ko"])["input_ids"])  # noqa: E731
    common = sorted(set.intersection(*(set(v) for v in rewritten.values())))
    keep = []
    dropped = {"over_max_tokens": 0, "eval_near_duplicate": 0, "internal_duplicate": 0}
    seen_questions: list[set[str]] = [set() for _ in range(len(teachers) + 1)]
    for qid in common:
        rows = [rewritten[t][qid] for t in teachers]
        if any(n_tokens(r) > MAX_TOKENS for r in rows):
            dropped["over_max_tokens"] += 1
        elif any(leak.max_dice(r["question_ko"]) >= 0.8 for r in rows):
            dropped["eval_near_duplicate"] += 1
        else:
            questions = [norm(r["question_ko"]) for r in [pool[qid], *rows]]
            if any(
                question in seen for question, seen in zip(questions, seen_questions, strict=True)
            ):
                dropped["internal_duplicate"] += 1
                continue
            keep.append(qid)
            for question, seen in zip(questions, seen_questions, strict=True):
                seen.add(question)
    arms = {"asis": [pool[q] for q in keep]}
    arms |= {t: [rewritten[t][q] for q in keep] for t in teachers}
    summary = {"teachers": teachers, "rewritten": {t: len(v) for t, v in rewritten.items()},
               "common": len(common), "dropped": dropped, "rows": len(keep), "arms": {}}
    for name, rows in arms.items():
        (out / name).mkdir(parents=True)
        with (out / name / "qa.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        toks = sorted(n_tokens(r) for r in rows)
        summary["arms"][name] = {"rows": len(rows), "tokens_total": sum(toks),
                                 "tokens_median": toks[len(toks) // 2] if toks else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--teacher", choices=sorted(TEACHERS))
    ap.add_argument("--n", type=int, help="rows (same rows for every teacher)")
    ap.add_argument("--build-arms", action="store_true")
    ap.add_argument("--teachers", nargs="+", choices=sorted(TEACHERS), default=["gpt"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    if args.build_arms:
        build_arms(args.teachers)
        return
    if not args.teacher or not args.n:
        ap.error("--teacher and --n are required unless --build-arms")

    rows = [json.loads(line) for line in POOL.open(encoding="utf-8")]
    picked = sample(rows, args.n)
    out_dir = args.out / args.teacher
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "qa.jsonl"
    done = set()
    if out_file.exists():
        done = {json.loads(line)["orig_qa_id"] for line in out_file.open(encoding="utf-8")}
    todo = [r for r in picked if r["qa_id"] not in done]
    recovered = recover(todo, out_dir / "raw", args.teacher)
    if recovered:  # replies saved by an earlier run that stopped before writing them
        with out_file.open("a", encoding="utf-8") as f:
            for row in recovered:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        got_ids = {r["orig_qa_id"] for r in recovered}
        done |= got_ids
        todo = [r for r in todo if r["qa_id"] not in got_ids]
        print(f"recovered {len(recovered)} rows from saved replies")
    batches = [todo[i : i + args.batch] for i in range(0, len(todo), args.batch)]
    print(f"{args.teacher}: {len(picked)} sampled, {len(done)} done, {len(batches)} batches to run")

    limited = threading.Event()  # set once the teacher reports a usage limit: stop calling

    def ask(batch):
        if limited.is_set():
            return []
        reply = call(args.teacher, batch_prompt(batch))
        if "usage limit" in (reply.get("text", "") + reply.get("stderr_tail", "")).lower():
            limited.set()
            return []
        raw = out_dir / "raw" / f"{batch[0]['qa_id']}_{len(batch)}.json"
        if raw.exists():  # keep every reply; never overwrite an earlier one
            stamp = f"{time.strftime('%Y%m%d-%H%M%S')}_{threading.get_ident()}"
            raw = raw.with_name(f"{raw.stem}_{stamp}.json")
        raw.write_text(json.dumps(reply, ensure_ascii=False, default=str), encoding="utf-8")
        return merge(batch, reply, args.teacher)

    def work(batch):
        """One call per batch; rows the reply misses (e.g. a refused or cut-off batch) are
        retried one at a time, once. Rows that still fail are returned as missing."""
        got = ask(batch)
        if len(got) < len(batch) and len(batch) > 1 and not limited.is_set():
            have = {g["orig_qa_id"] for g in got}
            for r in batch:
                if r["qa_id"] not in have:
                    got += ask([r])
        have = {g["orig_qa_id"] for g in got}
        return got, [r["qa_id"] for r in batch if r["qa_id"] not in have]

    ok, missing = 0, []
    with ThreadPoolExecutor(args.workers) as pool, out_file.open("a", encoding="utf-8") as f:
        futures = [pool.submit(work, b) for b in batches]
        for fut in as_completed(futures):  # write each batch as soon as it finishes
            got, miss = fut.result()
            for row in got:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            ok += len(got)
            missing += miss
    if limited.is_set():
        print("STOPPED: teacher usage limit reached; rerun later to continue (done rows are kept)")
    elif missing:
        (out_dir / "missing.txt").write_text("\n".join(missing) + "\n", encoding="utf-8")
    print(f"wrote {ok} rows, {len(missing)} still missing (missing.txt) -> {out_file}")


if __name__ == "__main__":
    main()
