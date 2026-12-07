"""Stage-1 knowledge pool from public ML/NLP QA (used as-is, no teacher rewriting).

Two-stage plan (2026-12-07): stage 1 trains on public concept QA in its original wording and
language to add knowledge; stage 2 restores the Korean 1-2 sentence answer format on the course
QA. This module builds the stage-1 pool from the parquet files the audit already downloaded
(``~/.cache/ktide_public_audit``, see ``ktide.public_audit`` and docs/research/dataset_audit.md).

Sources (license allows training and model release; priority order for duplicate questions):
  raghu298/ml-interview-sft-dataset            all rows (ML interview QA)
  smolify/smolified-ml-interview-teacher-...   all rows, one answer per distinct question
  khrisham/deep-learning-domain-qa             all splits (card empty: provenance unknown, kept
                                               separable via the ``source`` field)
  whoashish115/AI-Glossary-Reference           ML/NLP categories, plus any row matching a course
                                               concept; question = fixed template "What is X?"
  lcw99/DistilQwen_100k_korean                 only rows whose instruction matches a course concept
  alibaba-pai/DistilQwen_100k                  only concept-matched rows not already taken in Korean
General Korean slice (``source_role: general``): random rows (seed 0) of DistilQwen_100k_korean
that match no course concept, topping the pool up to TARGET rows. It keeps Korean present in a
mostly English stage 1 and can be dropped by filtering on ``source_role``.
Excluded: GLAN, Wikipedia QnA (license/scope unclear), qasper (paper reading, no concept answers),
KoQuality (source licenses separate), benchmarks (evaluation only).

Cleanup is mechanical only: khrisham's fixed "Topic/Difficulty/Question:" wrapper is cut to the
question, and ml-interview quiz rows whose options are missing ("The correct answer is: b)") are
dropped. For the general DistilQwen sets a concept counts only through a non-everyday term (the
audit's AMBIGUOUS words such as "zero" or "attention" produced off-topic matches there) and the
question must contain an ML/NLP context word (the audit's CUE list); a spot check without it found
about half off-topic (racing "F1", drywall "anchors").
Filters: empty or over-long rows (question + answer > MAX_TOKENS Qwen tokens), exact duplicate
questions (normalized), and near-duplicates (char-3-gram Dice >= 0.8) of any evaluation, Gold QA
or professor public question. Rows matching unseen evaluation concepts are kept for the course
track and flagged (``touches_unseen``) so a research variant can drop them.

Output (private): data_private/train/stage1_pool_v1/qa.jsonl (+ summary.json). Each row has
``question_ko``/``answer_ko`` because the training loader reads those field names; the text may be
English (see ``language``).

Usage:
    uv run --with pyarrow python -m ktide.train_data.stage1_pool [--out DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from ktide.professor import REPO_ROOT
from ktide.public_audit import AMBIGUOUS, CACHE, CUE, concept_terms, matcher, trigrams

PRIVATE = REPO_ROOT / "data_private"
OUT = PRIVATE / "train" / "stage1_pool_v1"
MAX_TOKENS = 1024
TARGET = 20_000
GENERAL_SOURCE = "lcw99/DistilQwen_100k_korean"
LEAK_DICE = 0.8
GLOSSARY_CATEGORIES = {
    "Machine Learning",
    "Deep Learning",
    "Natural Language Processing",
    "Generative AI",
    "Optimization",
    "Probabilistic Methods",
    "Signal & Information Theory",
    "Models & Architectures",
    "Information Retrieval",
    "Evaluation & Metrics",
}
# source id -> (cache folder, language, rule)
SOURCES = {
    "raghu298/ml-interview-sft-dataset": ("raghu298__ml-interview-sft-dataset", "en", "all"),
    "smolify/smolified-ml-interview-teacher-distillation": (
        "smolify__smolified-ml-interview-teacher-distillation",
        "en",
        "all",
    ),
    "khrisham/deep-learning-domain-qa": ("khrisham__deep-learning-domain-qa", "en", "all"),
    "whoashish115/AI-Glossary-Reference": ("whoashish115__AI-Glossary-Reference", "en", "glossary"),
    "lcw99/DistilQwen_100k_korean": ("lcw99__DistilQwen_100k_korean", "ko", "matched"),
    "alibaba-pai/DistilQwen_100k": ("alibaba-pai__DistilQwen_100k", "en", "matched"),
}


def norm(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_source(source: str) -> tuple[list[dict], list[dict]]:
    """Raw (question, answer, extra) rows of one source, plus the files read."""
    import pyarrow.parquet as pq

    folder, _, _ = SOURCES[source]
    paths = sorted((CACHE / folder).glob("*.parquet"))
    if not paths:
        raise SystemExit(
            f"{source}: no cached parquet in {CACHE / folder} (run ktide.public_audit)"
        )
    rows, files = [], []
    for path in paths:
        files.append({"file": path.name, "sha256": sha256(path)})
        split = path.name.split("-")[1]
        for i, r in enumerate(pq.read_table(path).to_pylist()):
            ref = f"{split}:{i}"
            if source.startswith("raghu298"):
                rows.append({"q": r["question"], "a": r["answer"], "ref": ref})
            elif source.startswith("smolify"):
                rows.append({"q": r["user"], "a": r["assistant"], "ref": ref})
            elif source.startswith("khrisham"):
                # every instruction wraps the question in a fixed "Topic/Difficulty" template
                q = r["instruction"].split("Question:", 1)[-1]
                rows.append({"q": q, "a": r["response"], "ref": ref})
            elif source.startswith("whoashish115"):
                rows.append(
                    {
                        "q": f"What is {r['term']}?",
                        "a": r["definition"],
                        "ref": r["id"],
                        "term": r["term"],
                        "category": r["category"],
                    }
                )
            elif source.startswith("lcw99"):
                rows.append(
                    {
                        "q": r["instruction_kr"],
                        "a": r["output_kr"],
                        "ref": ref,
                        "index": r.get("_dataset_index"),
                        "q_en": r["instruction"],
                    }
                )
            else:
                rows.append({"q": r["instruction"], "a": r["output"], "ref": ref})
    for r in rows:
        r["q"], r["a"] = str(r["q"] or "").strip(), str(r["a"] or "").strip()
    return rows, files


def eval_questions() -> list[str]:
    from ktide.evalset.score import load_eval

    out = [it.get("question_ko") or it.get("question") or "" for it in load_eval().values()]
    public = PRIVATE / "professor" / "public_qa_v2.json"
    if public.exists():
        pairs = json.loads(public.read_text(encoding="utf-8"))["qa_pairs"]  # [question, answer]
        out += [pair[0] for pair in pairs]
    return [q for q in out if q]


class LeakIndex:
    """Char-3-gram Dice against a fixed question list, with an inverted index for speed."""

    def __init__(self, questions: list[str]):
        self.grams = [trigrams(q) for q in questions]
        self.index: dict[str, set[int]] = {}
        for i, g in enumerate(self.grams):
            for t in g:
                self.index.setdefault(t, set()).add(i)

    def max_dice(self, text: str) -> float:
        g = trigrams(text)
        counts: Counter = Counter()
        for t in g:
            for i in self.index.get(t, ()):
                counts[i] += 1
        best = 0.0
        for i, shared in counts.items():
            best = max(best, 2 * shared / (len(g) + len(self.grams[i])))
        return best


def build(out: Path) -> dict:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    terms = concept_terms()
    match = matcher(terms)
    # general instruction data: count a concept only through a non-everyday term
    strict = matcher(
        {
            c: {k: {x for x in t[k] if x.lower() not in AMBIGUOUS} for k in ("latin", "korean")}
            for c, t in terms.items()
        }
    )
    unseen = set(json.loads((PRIVATE / "evalset/plan_v1.json").read_text())["unseen_concepts"])
    leak = LeakIndex(eval_questions())

    kept, seen_q, taken_index = [], set(), set()
    general_candidates = []
    stats, files = {}, {}
    for source, (_, lang, rule) in SOURCES.items():
        rows, files[source] = read_source(source)
        s = Counter(raw=len(rows))
        for r in rows:
            if not r["q"] or not r["a"]:
                s["empty"] += 1
                continue
            if r["a"].startswith("The correct answer is"):  # quiz rows without their options
                s["quiz_fragment"] += 1
                continue
            if rule == "matched":  # general data: non-everyday term AND an ML/NLP context word
                concepts = strict(r["q"]) if CUE.search(r["q"]) else []
            else:
                concepts = match(r["q"])
            if rule == "glossary" and r["category"] not in GLOSSARY_CATEGORIES and not concepts:
                s["off_topic"] += 1
                continue
            if rule == "matched" and not concepts:
                s["not_matched"] += 1
                if source == GENERAL_SOURCE:
                    general_candidates.append(r)
                continue
            if source == "lcw99/DistilQwen_100k_korean":
                taken_index.add(norm(r["q_en"]))
            if source == "alibaba-pai/DistilQwen_100k" and norm(r["q"]) in taken_index:
                s["taken_in_korean"] += 1
                continue
            key = norm(r["q"])
            if key in seen_q:
                s["duplicate_question"] += 1
                continue
            n_tok = len(tokenizer(r["q"] + "\n" + r["a"])["input_ids"])
            if n_tok > MAX_TOKENS:
                s["too_long"] += 1
                continue
            dice = leak.max_dice(r["q"])
            if dice >= LEAK_DICE:
                s["eval_near_duplicate"] += 1
                continue
            seen_q.add(key)
            s["kept"] += 1
            kept.append(row(kept, source, r, lang, concepts, unseen, n_tok, dice, "domain"))
        stats[source] = dict(s)
        print(source, dict(s))

    # general Korean slice up to TARGET rows
    import random

    random.Random(0).shuffle(general_candidates)
    s = Counter(candidates=len(general_candidates))
    need = max(0, TARGET - len(kept))
    for r in general_candidates:
        if s["kept"] >= need:
            break
        key = norm(r["q"])
        if not r["q"] or not r["a"] or key in seen_q:
            s["skipped_empty_or_duplicate"] += 1
            continue
        n_tok = len(tokenizer(r["q"] + "\n" + r["a"])["input_ids"])
        if n_tok > MAX_TOKENS:
            s["too_long"] += 1
            continue
        dice = leak.max_dice(r["q"])
        if dice >= LEAK_DICE:
            s["eval_near_duplicate"] += 1
            continue
        seen_q.add(key)
        s["kept"] += 1
        kept.append(row(kept, GENERAL_SOURCE, r, "ko", [], unseen, n_tok, dice, "general"))
    stats["general_slice"] = dict(s)
    print("general slice", dict(s))
    return finish(out, kept, stats, files, terms, unseen)


def row(kept, source, r, lang, concepts, unseen, n_tok, dice, role) -> dict:
    return {
        "qa_id": f"s1-{len(kept) + 1:05d}",
        "source": source,
        "source_role": role,
        "source_ref": r["ref"],
        "language": lang,
        "concepts": concepts,
        "concept_id": concepts[0] if concepts else None,
        "touches_unseen": any(c in unseen for c in concepts),
        "question_ko": r["q"],
        "answer_ko": r["a"],
        "tokens": n_tok,
        "max_eval_dice": round(dice, 3),
        "basis": "public_as_is",
    }


def finish(out, kept, stats, files, terms, unseen) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    qa = out / "qa.jsonl"
    qa.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    concept_rows = Counter(c for r in kept for c in r["concepts"])
    seen_concepts = [c for c in terms if c not in unseen]
    summary = {
        "rows": len(kept),
        "by_source": dict(Counter(r["source"] for r in kept)),
        "by_language": dict(Counter(r["language"] for r in kept)),
        "by_role": dict(Counter(r["source_role"] for r in kept)),
        "concept_matched_rows": sum(1 for r in kept if r["concepts"]),
        "touches_unseen_rows": sum(1 for r in kept if r["touches_unseen"]),
        "concepts_ge1": sum(1 for c in terms if concept_rows[c] >= 1),
        "concepts_ge5": sum(1 for c in terms if concept_rows[c] >= 5),
        "seen_concepts_without_rows": sorted(c for c in seen_concepts if not concept_rows[c]),
        "tokens_total": sum(r["tokens"] for r in kept),
        "tokens_median": sorted(r["tokens"] for r in kept)[len(kept) // 2] if kept else None,
        "filters": stats,
        "settings": {"max_tokens": MAX_TOKENS, "leak_dice": LEAK_DICE, "target": TARGET},
        "glossary_categories": sorted(GLOSSARY_CATEGORIES),
        "source_files": files,
        "sha256_qa": sha256(qa),
        "note": "keyword concept matches are candidates, not verified relevance",
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    if (args.out / "qa.jsonl").exists():
        raise SystemExit(f"{args.out} exists; data versions are never overwritten (use --out)")
    s = build(args.out)
    print(
        json.dumps(
            {
                k: s[k]
                for k in (
                    "rows",
                    "by_source",
                    "by_language",
                    "concepts_ge1",
                    "concepts_ge5",
                    "tokens_total",
                    "tokens_median",
                )
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
