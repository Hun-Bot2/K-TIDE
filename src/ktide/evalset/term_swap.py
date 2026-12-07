"""Judge term-form probe: does the judge score English term spelling higher by itself?

Makes a counterfactual copy of a run's answers in which ONLY the spelling of technical terms
changes, then the copy is scored with the same judge (ktide.evalset.score). Content stays fixed,
so any score difference between the original and the copy comes from term spelling alone.

    to_ko: English terms/acronyms -> Korean (applied to M2 answers, which keep English terms)
    to_en: Korean terms -> designated English terms (applied to M1 answers, which translate them)

The rewrite is done by an LLM under a strict "change term spelling only" instruction. Every item
gets an automatic fidelity check (token overlap outside terms, required-term hits before/after);
items the rewriter dropped are left out (never filled in). Output is a new run directory under
runs/judge_probe/ with predictions.json, so the normal scorer works on it unchanged.

Usage:
    uv run python -m ktide.evalset.term_swap runs/main/M2/<run> --direction to_ko
    uv run python -m ktide.evalset.score runs/judge_probe/<new dir> --repeats 2 --split during_development
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import time
from pathlib import Path

from ktide.evalset.score import batches, load_eval, pmap, split_label, term_preserved
from ktide.judge import call_codex, extract_json_array
from ktide.professor import REPO_ROOT

PROBE_ROOT = REPO_ROOT / "runs" / "judge_probe"
CKU = REPO_ROOT / "data_private" / "knowledge" / "cku_v3.jsonl"

RULES = {
    "to_ko": (
        "각 답변에서 영어로 쓰인 전문 용어와 약어(예: Tokenizer, LoRA, BLEU, Self-Attention)를 "
        "한국어 용어로 바꾸세요. 널리 쓰이는 한국어 번역어가 있으면 번역어를, 없으면 한글 음차를 쓰고, "
        "약어는 한국어 풀이로 쓰세요. 괄호 병기 없이 한국어만 남깁니다."
    ),
    "to_en": (
        "각 답변에서 한국어로 쓰인 전문 용어를 [영어 용어] 목록의 영어 원어로 바꾸세요. "
        "목록에 없는 일반 단어는 바꾸지 않습니다. 괄호 병기 없이 영어 원어만 남깁니다."
    ),
}

PROMPT = """당신은 표기 변환기입니다. 아래 답변들의 내용은 그대로 두고 전문 용어의 표기만 바꿉니다.

규칙:
- {rule}
- 용어 표기 외에는 아무것도 바꾸지 마세요. 내용 추가·삭제·교정·요약·어순 변경 금지. 틀린 내용도 그대로 둡니다.
- 용어가 바뀌면서 필요한 조사(은/는, 이/가, 을/를 등)만 문법에 맞게 고칩니다.
- 바꿀 용어가 없으면 원문을 그대로 출력합니다.

출력은 마크다운 없이 순수 JSON 배열만:
[{{"item_id": "...", "answer": "..."}}]

문항:
"""


def cku_terms() -> dict[str, list[str]]:
    out = {}
    if not CKU.is_file():
        return out
    for line in CKU.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        t = row.get("terminology") or {}
        names = [t.get("canonical_term"), t.get("full_form"), *t.get("aliases_en", [])]
        out[row["concept_id"]] = [n for n in names if n]
    return out


def unchanged_ratio(before: str, after: str, terms: list[str]) -> float:
    """Share of whitespace tokens kept verbatim, ignoring tokens that contain a listed term."""

    def tokens(text):
        low = [t.lower() for t in terms]
        return [w for w in text.split() if not any(t in w.lower() for t in low)]

    a, b = tokens(before), tokens(after)
    if not a:
        return 1.0
    match = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    return round(sum(block.size for block in match.get_matching_blocks()) / len(a), 4)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--direction", choices=sorted(RULES), required=True)
    ap.add_argument("--split", default="during_development")
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--reasoning", default="medium")
    ap.add_argument("--limit", type=int, help="first N items only (prompt check)")
    args = ap.parse_args(argv)

    source = args.run_dir.resolve()
    items = load_eval()
    concept_terms = cku_terms()
    preds = json.loads((source / "predictions.json").read_text(encoding="utf-8"))
    rows = [
        p
        for p in preds
        if p["question_id"] in items
        and split_label(items[p["question_id"]].get("split")) == split_label(args.split)
    ]
    rows = rows[: args.limit] if args.limit else rows
    if not rows:
        raise SystemExit(f"no answers in split {args.split!r}")

    def terms_for(item_id):
        it = items[item_id]
        return list(
            dict.fromkeys(it.get("required_terms", []) + concept_terms.get(it["concept_id"], []))
        )

    prompt_head = PROMPT.format(rule=RULES[args.direction])

    def call(chunk):
        body = "\n\n".join(
            f"[item_id] {p['question_id']}\n[영어 용어] {', '.join(terms_for(p['question_id'])) or '-'}"
            f"\n[답변] {p['answer']}"
            for p in chunk
        )
        return call_codex(prompt_head + body + "\n", args.model, args.reasoning)

    chunks = list(batches(rows, args.batch))
    swapped = {}
    for chunk, raw in zip(chunks, pmap(call, chunks), strict=True):
        try:
            res = extract_json_array(raw["text"])
        except (ValueError, json.JSONDecodeError):
            continue
        ids = {p["question_id"] for p in chunk}
        for x in res:
            if x.get("item_id") in ids and isinstance(x.get("answer"), str) and x["answer"].strip():
                swapped[x["item_id"]] = x["answer"].strip()

    condition = source.parent.name
    out = (
        PROBE_ROOT
        / f"{condition}-{args.direction}"
        / (f"{time.strftime('%Y%m%d-%H%M%S')}_{source.name}")
    )
    out.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier probe
    new_preds, checks = [], []
    for p in rows:
        if p["question_id"] not in swapped:
            continue
        after = swapped[p["question_id"]]
        required = items[p["question_id"]].get("required_terms", [])
        new_preds.append({**p, "answer": after})
        checks.append(
            {
                "item_id": p["question_id"],
                "changed": after != p["answer"],
                "unchanged_ratio": unchanged_ratio(p["answer"], after, terms_for(p["question_id"])),
                "required_terms_before": term_preserved(p["answer"], required),
                "required_terms_after": term_preserved(after, required),
                "before": p["answer"],
                "after": after,
            }
        )
    (out / "predictions.json").write_text(
        json.dumps(new_preds, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (out / "swap_check.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    ratios = sorted(c["unchanged_ratio"] for c in checks)
    summary = {
        "source_run": str(source.relative_to(REPO_ROOT)),
        "direction": args.direction,
        "split": split_label(args.split),
        "rewriter": {"tool": "codex", "model": args.model, "reasoning": args.reasoning},
        "prompt_sha256": hashlib.sha256(prompt_head.encode()).hexdigest(),
        "n_source": len(rows),
        "n_swapped": len(new_preds),
        "n_dropped": len(rows) - len(new_preds),
        "n_changed": sum(c["changed"] for c in checks),
        "unchanged_ratio_median": ratios[len(ratios) // 2] if ratios else None,
        "unchanged_ratio_min": ratios[0] if ratios else None,
    }
    (out / "config.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"PROBE_DIR={out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
