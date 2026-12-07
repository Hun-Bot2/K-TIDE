"""Gold Relevance Set for validating public-data selection.

Design: docs/research/selection_validation.md §2.

Draws a stratified sample from the candidate pool BEFORE any selection method is fixed, so every
method (random, keyword, semantic, proposed) is later scored against the same labels.

Population: the priority candidate datasets (rows already downloaded by ktide.public_audit), after
basic quality checks (non-empty question/answer, exact duplicate questions removed).
Strata: dataset x keyword match (CKU terms in the question) x semantic bin (max cosine of the
question and the CKU cards, multilingual-e5-small). Signals are independent of any final threshold.
Every stratum keeps its population size N_h, so precision/recall can be estimated with weights.
Each stratum is split at random into a development half (for choosing thresholds) and a reporting
half (for the numbers we publish).

Outputs (data_private/selection/gold_v1/):
    population.json      stratum sizes N_h, per-dataset revisions and file hashes, settings
    gold_items.jsonl     sampled rows: provenance, signals, stratum, split (hidden from labeler)
    blind_items.jsonl    id + question + answer only (what the independent labeler sees)

Usage:
    uv run --with pyarrow --with sentence-transformers python -m ktide.gold_set
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from ktide.professor import REPO_ROOT
from ktide.public_audit import CACHE, concept_terms, matcher

OUT = REPO_ROOT / "data_private" / "selection" / "gold_v1"
PRIVATE = REPO_ROOT / "data_private"
MODEL = "intfloat/multilingual-e5-small"
# dataset -> (question field, answer field)
POOL = {
    "khrisham/deep-learning-domain-qa": ("instruction", "response"),
    "smolify/smolified-ml-interview-teacher-distillation": ("user", "assistant"),
    "whoashish115/AI-Glossary-Reference": ("term", "definition"),
    "lcw99/DistilQwen_100k_korean": ("instruction_kr", "output_kr"),
}
# per dataset: (keyword matched?, semantic bin) -> sample size; 100 per dataset
ALLOC = {
    (True, "high"): 20,
    (True, "mid"): 15,
    (True, "low"): 15,
    (False, "high"): 25,
    (False, "mid"): 15,
    (False, "low"): 10,
}
HIGH_Q, MID_Q = 0.90, 0.60  # semantic bins by within-dataset quantile: top 10%, next 30%, rest


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def revisions(dataset: str) -> dict:
    from huggingface_hub import HfApi

    api = HfApi()
    refs = api.list_repo_refs(dataset, repo_type="dataset")
    return {
        "main": api.dataset_info(dataset).sha,
        "refs/convert/parquet": next((c.target_commit for c in refs.converts), None),
    }


def load_pool(dataset: str) -> tuple[list[dict], dict]:
    import pyarrow.parquet as pq

    qf, af = POOL[dataset]
    folder = CACHE / dataset.replace("/", "__")
    files = sorted(folder.glob("*.parquet"))
    if not files:
        raise SystemExit(f"{dataset}: no cached parquet; run ktide.public_audit first")
    rows, seen, meta = [], set(), {"files": {}}
    dropped = {"empty": 0, "duplicate_question": 0}
    for path in files:
        meta["files"][path.name] = sha256_file(path)
        config, split = path.name.split("-")[:2]
        for i, r in enumerate(pq.read_table(path, columns=[qf, af]).to_pylist()):
            q, a = str(r.get(qf) or "").strip(), str(r.get(af) or "").strip()
            if not q or not a:
                dropped["empty"] += 1
                continue
            if q in seen:
                dropped["duplicate_question"] += 1
                continue
            seen.add(q)
            rows.append(
                {
                    "dataset": dataset,
                    "config": config,
                    "split": split,
                    "file": path.name,
                    "row_index": i,
                    "question": q,
                    "answer": a,
                }
            )
    meta["dropped"] = dropped
    meta["rows_after_quality"] = len(rows)
    return rows, meta


def concept_texts() -> tuple[list[str], list[str]]:
    cards = {
        json.loads(line)["concept_id"]: json.loads(line)
        for line in open(PRIVATE / "knowledge/cku_v3.jsonl")
    }
    concepts = json.loads((PRIVATE / "knowledge/concept_map.json").read_text())["concepts"]
    ids, texts = [], []
    for c in concepts:
        card = cards.get(c["concept_id"], {})
        definition = card.get("definition_ko") or card.get("core_answer_ko") or ""
        ids.append(c["concept_id"])
        texts.append(f"passage: {c['canonical_term']} ({c.get('ko_name') or ''}): {definition}")
    return ids, texts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args(argv)
    if (OUT / "gold_items.jsonl").exists():
        raise SystemExit(f"{OUT} already has a gold set; never overwritten (bump the version)")
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL)
    cids, ctexts = concept_texts()
    cemb = model.encode(ctexts, normalize_embeddings=True, batch_size=64)
    match = matcher(concept_terms())
    unseen = set(json.loads((PRIVATE / "evalset/plan_v1.json").read_text())["unseen_concepts"])
    rng = random.Random(args.seed)
    population = {
        "version": "gold_v1",
        "seed": args.seed,
        "model": MODEL,
        "bins": {"high": f">= q{HIGH_Q}", "mid": f">= q{MID_Q}", "low": "rest"},
        "allocation_per_dataset": {f"{k[0]}|{k[1]}": v for k, v in ALLOC.items()},
        "datasets": {},
    }
    items = []
    for dataset in POOL:
        rows, meta = load_pool(dataset)
        meta["revisions"] = revisions(dataset)
        qemb = model.encode(
            [f"query: {r['question'][:1000]}" for r in rows],
            normalize_embeddings=True,
            batch_size=128,
            show_progress_bar=True,
        )
        sims = qemb @ cemb.T
        best = sims.argmax(axis=1)
        score = sims.max(axis=1)
        hi, mid = np.quantile(score, HIGH_Q), np.quantile(score, MID_Q)
        strata: dict[tuple, list[int]] = {}
        for i, r in enumerate(rows):
            r["keyword_cku"] = match(r["question"])
            r["semantic_score"] = round(float(score[i]), 4)
            r["semantic_cku"] = cids[int(best[i])]
            sbin = "high" if score[i] >= hi else "mid" if score[i] >= mid else "low"
            key = (bool(r["keyword_cku"]), sbin)
            strata.setdefault(key, []).append(i)
        sizes = {f"{k[0]}|{k[1]}": len(v) for k, v in sorted(strata.items())}
        # take the allocation from each stratum; if a stratum is too small, take all of it
        sampled = {}
        for key, n in ALLOC.items():
            members = strata.get(key, [])
            sampled[key] = rng.sample(members, min(n, len(members)))
        short = sum(ALLOC.values()) - sum(len(v) for v in sampled.values())
        if short:  # give the shortfall to the largest strata, proportionally to what is left
            spare = sorted(
                ((len(strata[k]) - len(sampled[k]), k) for k in strata if k in sampled),
                reverse=True,
            )
            for _left, key in spare:
                if short <= 0:
                    break
                extra = [i for i in strata[key] if i not in set(sampled[key])]
                add = rng.sample(extra, min(short, len(extra)))
                sampled[key] += add
                short -= len(add)
        for key, idx in sampled.items():
            half = len(idx) // 2
            order = idx[:]
            rng.shuffle(order)
            for j, i in enumerate(order):
                r = rows[i]
                content = hashlib.sha256(f"{r['question']}\n{r['answer']}".encode()).hexdigest()
                items.append(
                    {
                        "gold_id": hashlib.sha256(
                            f"{dataset}|{r['file']}|{r['row_index']}".encode()
                        ).hexdigest()[:12],
                        "source": {
                            "dataset": dataset,
                            "url": f"https://huggingface.co/datasets/{dataset}",
                            "revision_main": meta["revisions"]["main"],
                            "revision_parquet": meta["revisions"]["refs/convert/parquet"],
                            "config": r["config"],
                            "split": r["split"],
                            "file": r["file"],
                            "file_sha256": meta["files"][r["file"]],
                            "row_index": r["row_index"],
                        },
                        "question": r["question"],
                        "answer": r["answer"],
                        "content_sha256": content,
                        "signals": {
                            "keyword_cku": r["keyword_cku"],
                            "keyword_unseen": any(c in unseen for c in r["keyword_cku"]),
                            "semantic_cku": r["semantic_cku"],
                            "semantic_score": r["semantic_score"],
                        },
                        "stratum": f"{dataset}|{key[0]}|{key[1]}",
                        "gold_split": "dev" if j < half else "report",
                    }
                )
        population["datasets"][dataset] = {
            **meta,
            "strata_sizes": sizes,
            "semantic_bin_edges": [round(float(mid), 4), round(float(hi), 4)],
        }
        print(dataset, meta["rows_after_quality"], sizes)
    rng.shuffle(items)  # labeling order is random, not grouped by stratum
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "population.json").write_text(
        json.dumps(population, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    with (OUT / "gold_items.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with (OUT / "blind_items.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            f.write(
                json.dumps(
                    {"gold_id": it["gold_id"], "question": it["question"], "answer": it["answer"]},
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"gold items: {len(items)} -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
