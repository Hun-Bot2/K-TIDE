"""Audit public QA / instruction datasets against the course concepts (CKU 199).

Downloads the parquet files published by the Hugging Face datasets-server (only datasets whose
license allows training and model release were selected for download; see
docs/research/dataset_audit.md) and measures, per dataset:
  rows analysed (full or a stated sample), question/answer length, answer-format fit
  (<=30 words, <=2 sentences), token counts (Qwen2.5 tokenizer), exact duplicate questions,
  concept matches (keyword match of CKU terms in the question), concept coverage, matches on the
  25 unseen evaluation concepts (must be excluded), and near-duplicates of evaluation questions.

Keyword matches are candidates, not verified relevance; a sample of matches is written for manual
precision checks. Aggregates go to data_private/audit/public_datasets.json, samples next to it.

Usage (pyarrow is only needed here):
    uv run --with pyarrow python -m ktide.public_audit [--only <dataset id>] [--max-rows N]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import urllib.request
from pathlib import Path

from ktide.professor import REPO_ROOT

PRIVATE = REPO_ROOT / "data_private"
OUT = PRIVATE / "audit" / "public_datasets.json"
SAMPLES = PRIVATE / "audit" / "public_dataset_matches"
CACHE = Path.home() / ".cache" / "ktide_public_audit"

# id -> (question field, answer field, language, max parquet files to read or None for all)
DATASETS = {
    "lcw99/DistilQwen_100k_korean": ("instruction_kr", "output_kr", "ko", None),
    "alibaba-pai/DistilQwen_100k": ("instruction", "output", "en", None),
    "daekeun-ml/GLAN-qna-kr-300k": ("question", "answer", "ko", None),
    "DILAB-HYU/KoQuality": ("instruction", "output", "ko", None),
    "lcw99/wikipedia-korean-20240501-1million-qna": ("question", "answer", "ko", 1),
    "raghu298/ml-interview-sft-dataset": ("question", "answer", "en", None),
    "whoashish115/AI-Glossary-Reference": ("term", "definition", "en", None),
    "smolify/smolified-ml-interview-teacher-distillation": ("user", "assistant", "en", None),
    "khrisham/deep-learning-domain-qa": ("instruction", "response", "en", None),
    "allenai/qasper": ("@qasper", None, "en", None),
}


def parquet_files(dataset: str) -> list[dict]:
    url = f"https://datasets-server.huggingface.co/parquet?dataset={dataset}"
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)["parquet_files"]


def fetch(dataset: str, limit: int | None) -> tuple[list[Path], int, int]:
    files = parquet_files(dataset)
    files = [f for f in files if f["split"] in ("train", "validation", "test")]
    total = len(files)
    chosen = files[:limit] if limit else files
    paths = []
    for f in chosen:
        dest = CACHE / dataset.replace("/", "__") / f"{f['config']}-{f['split']}-{f['filename']}"
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(f["url"], dest)
        paths.append(dest)
    return paths, len(chosen), total


def load_rows(dataset: str, paths: list[Path], qf, af) -> list[dict]:
    import pyarrow.parquet as pq

    rows = []
    for path in paths:
        table = pq.read_table(path).to_pylist()
        for r in table:
            if qf == "@qasper":
                qas = r.get("qas") or {}
                for q in qas.get("question", []) or []:
                    rows.append({"q": q, "a": ""})
                continue
            if qf is None:  # chat format: first user turn / first assistant turn
                msgs = r.get("messages") or r.get("conversations") or []
                user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
                asst = next(
                    (m.get("content", "") for m in msgs if m.get("role") == "assistant"), ""
                )
                rows.append({"q": user or "", "a": asst or ""})
                continue
            rows.append({"q": str(r.get(qf) or ""), "a": str(r.get(af) or "")})
    return rows


def concept_terms() -> dict[str, dict]:
    concepts = json.loads((PRIVATE / "knowledge/concept_map.json").read_text())["concepts"]
    translations = json.loads(
        (PRIVATE / "train/m1_lecture_only/term_translations.json").read_text()
    )
    out = {}
    for c in concepts:
        latin = {c["canonical_term"], *c.get("aliases_en", []), *c.get("abbreviations", [])}
        korean = {c.get("ko_name") or "", *c.get("aliases_ko", [])}
        if c["canonical_term"] in translations:
            korean.add(translations[c["canonical_term"]])
        latin = {t.strip() for t in latin if t and t.strip()}
        latin = {t for t in latin if len(t) >= 3 or (t.isupper() and len(t) >= 2)}
        korean = {t.strip() for t in korean if t and t.strip()}
        korean = {t for t in korean if len(t) >= 2 and re.search(r"[가-힣]", t)}
        out[c["concept_id"]] = {"latin": latin, "korean": korean}
    return out


# everyday words that are also course terms: count them only next to an ML/NLP cue word
AMBIGUOUS = {
    "accuracy",
    "precision",
    "recall",
    "attention",
    "zero",
    "momentum",
    "bias",
    "regularization",
    "corpus",
    "decoding",
    "smoothing",
    "entropy",
    "backoff",
    "epoch",
    "vocabulary",
    "normalization",
    "sampling",
    "dropout",
    "hallucination",
    "chain rule",
    "dot product",
    "inference",
    "retrieval",
    "정확도",
    "정밀도",
    "재현율",
    "주의",
    "편향",
    "정규화",
    "말뭉치",
    "모멘텀",
    "어휘",
    "확률",
    "샘플링",
    "디코딩",
    "엔트로피",
    "환각",
    "추론",
    "검색",
    "내적",
    "형태소",
    "연쇄 법칙",
}
CUE = re.compile(
    r"(?i)(?<![A-Za-z])(model|learning|neural|network|token|nlp|language model|training|dataset|"
    r"machine learning|deep learning|transformer|classifier|gradient|loss|llm|embedding)"
    r"(?![A-Za-z])"
    r"|모델|학습|신경망|토큰|자연어|언어 모델|분류기|머신러닝|딥러닝|손실|기울기|데이터셋|임베딩"
)


def matcher(terms: dict[str, dict]):
    """Combined regexes per term kind; ambiguous everyday words need an ML/NLP cue in the text."""
    exact, folded, korean = {}, {}, {}
    for cid, t in terms.items():
        for term in t["latin"]:
            key = term if term.isupper() else term.lower()
            (exact if term.isupper() else folded).setdefault(key, set()).add(cid)
        for term in t["korean"]:
            korean.setdefault(term, set()).add(cid)

    def alt(keys):
        return "|".join(re.escape(k) for k in sorted(keys, key=len, reverse=True))

    pats = [
        (re.compile(rf"(?<![A-Za-z0-9])(?:{alt(exact)})(?![A-Za-z0-9])"), exact, False),
        (
            re.compile(rf"(?<![A-Za-z0-9])(?:{alt(folded)})(?![A-Za-z0-9])", re.IGNORECASE),
            folded,
            True,
        ),
        (re.compile(alt(korean)), korean, False),
    ]

    def match(text: str) -> list[str]:
        cue = None
        hit = set()
        for pattern, table, fold in pats:
            for m in pattern.findall(text):
                key = m.lower() if fold else m
                if key.lower() in AMBIGUOUS:
                    if cue is None:
                        cue = bool(CUE.search(text))
                    if not cue:
                        continue
                hit |= table[key]
        return sorted(hit)

    return match


def trigrams(text: str) -> set[str]:
    s = "".join(ch for ch in text.lower() if ch.isalnum())
    return {s[i : i + 3] for i in range(max(1, len(s) - 2))}


def words(text: str) -> int:
    return len(text.split())


def sentences(text: str) -> int:
    return max(1, len([p for p in re.split(r"(?<=[.!?。])\s+|\n+", text.strip()) if p.strip()]))


def pct(values: list[float], q: float):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def audit(dataset: str, max_rows: int | None, tokenizer, eval_items, unseen, match) -> dict:
    qf, af, lang, limit = DATASETS[dataset]
    paths, used, total = fetch(dataset, limit)
    rows = load_rows(dataset, paths, qf, af)
    n_all = len(rows)
    if max_rows and n_all > max_rows:
        rows = random.Random(0).sample(rows, max_rows)
    qs = [r["q"] for r in rows]
    ans = [r["a"] for r in rows]
    tok_sample = random.Random(1).sample(rows, min(5000, len(rows)))
    qtok = [len(tokenizer(r["q"])["input_ids"]) for r in tok_sample]
    atok = [len(tokenizer(r["a"])["input_ids"]) for r in tok_sample if r["a"]]
    matches = [match(q) for q in qs]
    matched = [i for i, m in enumerate(matches) if m]
    per_concept: dict[str, int] = {}
    for m in matches:
        for cid in m:
            per_concept[cid] = per_concept.get(cid, 0) + 1
    seen_hits = {c: n for c, n in per_concept.items() if c not in unseen}
    unseen_rows = sum(1 for m in matches if any(c in unseen for c in m))
    # leakage: near-duplicates of evaluation questions among concept-matched rows
    leak = 0
    if lang == "ko":
        eval_grams = [trigrams(q) for q in eval_items]
        for i in matched:
            g = trigrams(qs[i])
            if any(2 * len(g & e) / (len(g) + len(e)) >= 0.8 for e in eval_grams):
                leak += 1
    with_answer = [a for a in ans if a]
    fmt_ok = [a for a in with_answer if words(a) <= 30 and sentences(a) <= 2]
    preserved = None
    if lang == "ko" and matched:
        latin_hits = sum(1 for i in matched if re.search(r"[A-Za-z]{2,}", ans[i] or ""))
        preserved = round(latin_hits / len(matched), 4)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    pick = random.Random(2).sample(matched, min(40, len(matched)))
    (SAMPLES / f"{dataset.replace('/', '__')}.json").write_text(
        json.dumps(
            [{"concepts": matches[i], "q": qs[i][:400], "a": ans[i][:400]} for i in pick],
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    return {
        "dataset": dataset,
        "language": lang,
        "parquet_files_read": f"{used}/{total}",
        "rows_loaded": n_all,
        "rows_analysed": len(rows),
        "scope": "full" if used == total and len(rows) == n_all else "sample",
        "question_chars_median": statistics.median(len(q) for q in qs) if qs else None,
        "answer_chars_median": statistics.median(len(a) for a in with_answer)
        if with_answer
        else None,
        "answer_words_median": statistics.median(words(a) for a in with_answer)
        if with_answer
        else None,
        "answer_words_p90": pct([words(a) for a in with_answer], 0.9),
        "answer_format_fit_rate": round(len(fmt_ok) / len(with_answer), 4) if with_answer else None,
        "tokens_sampled_rows": len(tok_sample),
        "question_tokens_mean": round(statistics.mean(qtok), 1) if qtok else None,
        "answer_tokens_mean": round(statistics.mean(atok), 1) if atok else None,
        "answer_tokens_total_estimate": round(statistics.mean(atok) * len(with_answer))
        if atok
        else None,
        "exact_duplicate_questions": len(qs) - len(set(qs)),
        "concept_matched_rows": len(matched),
        "concept_matched_rate": round(len(matched) / len(rows), 4) if rows else None,
        "concepts_hit_ge1": sum(1 for n in seen_hits.values() if n >= 1),
        "concepts_hit_ge5": sum(1 for n in seen_hits.values() if n >= 5),
        "concepts_hit_ge20": sum(1 for n in seen_hits.values() if n >= 20),
        "unseen_concept_rows": unseen_rows,
        "eval_near_duplicates_in_matched": leak if lang == "ko" else None,
        "matched_answers_with_latin_terms": preserved,
        "per_concept_matches": dict(sorted(per_concept.items(), key=lambda kv: -kv[1])),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--only")
    ap.add_argument("--max-rows", type=int, default=None)
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer

    from ktide.evalset.score import load_eval

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    items = load_eval()
    eval_questions = [it["question_ko"] for it in items.values()]
    unseen = set(json.loads((PRIVATE / "evalset/plan_v1.json").read_text())["unseen_concepts"])
    match = matcher(concept_terms())
    report = json.loads(OUT.read_text()) if OUT.exists() else {}
    for dataset in DATASETS:
        if args.only and dataset != args.only:
            continue
        try:
            report[dataset] = audit(
                dataset, args.max_rows, tokenizer, eval_questions, unseen, match
            )
            r = report[dataset]
            print(
                dataset,
                r["scope"],
                r["rows_analysed"],
                "matched",
                r["concept_matched_rows"],
                "concepts>=5",
                r["concepts_hit_ge5"],
                "fmt",
                r["answer_format_fit_rate"],
            )
        except Exception as error:  # noqa: BLE001 - record and continue with the next dataset
            report[dataset] = {
                "dataset": dataset,
                "error": f"{type(error).__name__}: {error}"[:300],
            }
            print(dataset, "ERROR", report[dataset]["error"])
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
