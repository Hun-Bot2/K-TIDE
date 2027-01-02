"""SFT dataset construction with assistant-only loss masking.

Each QA becomes one chat: [system = the fixed evaluation system prompt, user = question,
assistant = answer]. The model is trained on the assistant answer tokens and the closing
<|im_end|> token only; system and user tokens are masked with -100.

The system prompt is the same one used at evaluation (fixed by the task, never tuned).

Usage (sanity check of masking on real data):
    uv run python -m ktide.train.data --qa data_private/train/m1_lecture_only/qa.jsonl --variant translated --check
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ANSWER_FIELDS = {"translated": "answer_translated_ko", "preserved": "answer_preserved_ko"}
IGNORE = -100


def load_qa(paths: list[Path], variant: str) -> list[dict]:
    field = ANSWER_FIELDS[variant]
    rows = []
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            question = r.get("question_ko") or r.get("question")
            answer = (
                r.get(field) or r.get("answer_ko") or r.get("answer")
            )  # extra/canonical files may carry a single normalized answer field
            if question and answer:
                rows.append(
                    {
                        "id": r.get("qa_id") or r.get("row_id") or r.get("id"),
                        "concept_id": r.get("concept_id"),
                        "question_type": r.get("question_type") or r.get("raw_question_type"),
                        "source_qa_id": r.get("source_qa_id"),
                        "question": question.strip(),
                        "answer": answer.strip(),
                    }
                )
    return rows


def encode(tokenizer, system_prompt: str, question: str, answer: str, max_len: int) -> dict:
    prompt_msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": answer}]
    prompt_ids = tokenizer.apply_chat_template(
        prompt_msgs, tokenize=True, add_generation_prompt=True
    )
    full_ids = tokenizer.apply_chat_template(full_msgs, tokenize=True, add_generation_prompt=False)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("chat template prefix mismatch: cannot mask the prompt safely")
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    # keep the answer and its closing <|im_end|>; drop the trailing newline the template adds
    last = max(i for i, t in enumerate(full_ids) if t == im_end)
    full_ids = full_ids[: last + 1]
    labels = [IGNORE] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    if len(full_ids) > max_len:
        raise ValueError(f"example longer than max_len ({len(full_ids)} > {max_len})")
    return {"input_ids": full_ids, "labels": labels, "attention_mask": [1] * len(full_ids)}


def split_rows(rows: list[dict], val_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Seeded shuffle, then the first n_val rows are validation (the split every run used)."""
    rng = random.Random(seed)
    rows = rows[:]
    rng.shuffle(rows)
    n_val = max(1, int(len(rows) * val_ratio)) if len(rows) > 20 else 0
    return rows[n_val:], rows[:n_val]


def oversample(rows: list[dict], types: list[str], factor: int) -> list[dict]:
    """Repeat rows whose question_type is in `types` so each appears `factor` times in total."""
    if factor < 1:
        raise ValueError("factor must be >= 1")
    wanted = set(types)
    extra = [r for r in rows if r.get("question_type") in wanted] * (factor - 1)
    return rows + extra


def add_extra(
    train: list[dict],
    val: list[dict],
    extra: list[dict],
    *,
    strict_isolation: bool = False,
    dice_threshold: float = 0.60,
) -> tuple[list[dict], int]:
    """Append augmentation rows to the training split. Rows derived from a validation row
    (source_qa_id) are dropped so its answer never reaches training.

    When `strict_isolation=True` (recommended for all new runs), also blocks rows sharing an
    exact normalized answer or question character 3-gram Dice >= `dice_threshold` with `val`.
    Returns (rows, n_dropped)."""
    val_ids = {r["id"] for r in val if r.get("id") is not None}
    kept = [r for r in extra if r.get("source_qa_id") not in val_ids]
    if strict_isolation and val:
        from ktide.framework.decontamination import char_ngrams, dice_similarity, norm_text

        val_ans = {norm_text(r["answer"]) for r in val if norm_text(r.get("answer", ""))}
        val_grams = [char_ngrams(r["question"], 3) for r in val]
        strictly_kept = []
        for r in kept:
            if norm_text(r.get("answer", "")) in val_ans:
                continue
            rg = char_ngrams(r.get("question", ""), 3)
            if any(dice_similarity(rg, vg) >= dice_threshold for vg in val_grams):
                continue
            strictly_kept.append(r)
        kept = strictly_kept
    return train + kept, len(extra) - len(kept)


def build(
    tokenizer,
    system_prompt: str,
    rows: list[dict],
    max_len: int,
    val_ratio: float,
    seed: int,
    oversample_types: list[str] | None = None,
    oversample_factor: int = 1,
    extra_rows: list[dict] | None = None,
    stats: dict | None = None,
):
    """Encode the train/validation split. Oversampling and extra (augmentation) rows touch the
    training rows only, after the split, so the validation rows stay the same as without them."""
    train, val = split_rows(rows, val_ratio, seed)
    if oversample_types and oversample_factor > 1:
        train = oversample(train, oversample_types, oversample_factor)
    if extra_rows:
        n_before = len(train)
        train, dropped = add_extra(train, val, extra_rows)
        if stats is not None:
            stats.update(extra_added=len(train) - n_before, extra_dropped_val_source=dropped)
    enc = lambda rs: [  # noqa: E731
        encode(tokenizer, system_prompt, r["question"], r["answer"], max_len) for r in rs
    ]
    return enc(train), enc(val)


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch

        n = max(len(b["input_ids"]) for b in batch)
        out = {"input_ids": [], "labels": [], "attention_mask": []}
        for b in batch:
            pad = n - len(b["input_ids"])
            out["input_ids"].append(b["input_ids"] + [self.pad_id] * pad)
            out["labels"].append(b["labels"] + [IGNORE] * pad)
            out["attention_mask"].append(b["attention_mask"] + [0] * pad)
        return {k: torch.tensor(v) for k, v in out.items()}


def check(tokenizer, system_prompt: str, rows: list[dict]) -> None:
    """Token-level masking test: only the answer and <|im_end|> are trained."""
    r = rows[0]
    e = encode(tokenizer, system_prompt, r["question"], r["answer"], 4096)
    trained = [t for t, lab in zip(e["input_ids"], e["labels"], strict=True) if lab != IGNORE]
    decoded = tokenizer.decode(trained)
    assert decoded == r["answer"] + "<|im_end|>", f"masking mismatch: {decoded!r}"
    assert system_prompt not in decoded and r["question"] not in decoded
    lengths = [
        len(encode(tokenizer, system_prompt, x["question"], x["answer"], 4096)["input_ids"])
        for x in rows
    ]
    print(
        f"masking OK; {len(rows)} examples; tokens max={max(lengths)} mean={sum(lengths) / len(lengths):.0f}"
    )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", type=Path, nargs="+", required=True)
    ap.add_argument("--variant", choices=list(ANSWER_FIELDS), required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer

    from ktide.professor import load_professor_notebook

    tok = AutoTokenizer.from_pretrained(args.model)
    rows = load_qa(args.qa, args.variant)
    check(tok, load_professor_notebook().system_prompt, rows)


if __name__ == "__main__":
    main()
