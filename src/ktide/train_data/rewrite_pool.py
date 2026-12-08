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

Usage:
    uv run python -m ktide.train_data.rewrite_pool --teacher gpt --n 12            # pilot
    uv run python -m ktide.train_data.rewrite_pool --teacher claude --n 5000 --workers 4
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ktide.judge import call_claude, call_codex, extract_json_array
from ktide.professor import REPO_ROOT

POOL = REPO_ROOT / "data_private" / "train" / "stage1_pool_v1" / "qa.jsonl"
OUT = REPO_ROOT / "data_private" / "train" / "stage1_rewrite_v1"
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
        items = {x["id"]: x for x in extract_json_array(reply["text"]) if isinstance(x, dict)}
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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--teacher", choices=sorted(TEACHERS), required=True)
    ap.add_argument("--n", type=int, required=True, help="rows (same rows for every teacher)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    rows = [json.loads(line) for line in POOL.open(encoding="utf-8")]
    picked = sample(rows, args.n)
    out_dir = args.out / args.teacher
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "qa.jsonl"
    done = set()
    if out_file.exists():
        done = {json.loads(line)["orig_qa_id"] for line in out_file.open(encoding="utf-8")}
    todo = [r for r in picked if r["qa_id"] not in done]
    batches = [todo[i : i + args.batch] for i in range(0, len(todo), args.batch)]
    print(f"{args.teacher}: {len(picked)} sampled, {len(done)} done, {len(batches)} batches to run")

    def ask(batch):
        reply = call(args.teacher, batch_prompt(batch))
        raw = out_dir / "raw" / f"{batch[0]['qa_id']}_{len(batch)}.json"
        if not raw.exists():
            raw.write_text(json.dumps(reply, ensure_ascii=False, default=str), encoding="utf-8")
        return merge(batch, reply, args.teacher)

    def work(batch):
        """One call per batch; rows the reply misses (e.g. a refused or cut-off batch) are
        retried one at a time, once. Rows that still fail are returned as missing."""
        got = ask(batch)
        if len(got) < len(batch) and len(batch) > 1:
            have = {g["orig_qa_id"] for g in got}
            for r in batch:
                if r["qa_id"] not in have:
                    got += ask([r])
        have = {g["orig_qa_id"] for g in got}
        return got, [r["qa_id"] for r in batch if r["qa_id"] not in have]

    ok, missing = 0, []
    with ThreadPoolExecutor(args.workers) as pool, out_file.open("a", encoding="utf-8") as f:
        for got, miss in pool.map(work, batches):
            for row in got:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            ok += len(got)
            missing += miss
    if missing:
        (out_dir / "missing.txt").write_text("\n".join(missing) + "\n", encoding="utf-8")
    print(f"wrote {ok} rows, {len(missing)} still missing (missing.txt) -> {out_file}")


if __name__ == "__main__":
    main()
