"""Replay the portfolio comparison from local archives. Print aggregates only."""

import json
from pathlib import Path
from zipfile import ZipFile

from ktide.train.task_metric import paired_bootstrap
from ktide.train_data.assignment_qa import dice, tri


def load_run(folder, split):
    (path,) = Path("runs", folder).glob(f"*/eval_ref_{split}*claude_r1.json")
    grades = json.loads(path.read_text())
    preds = json.loads((path.parent / "predictions.json").read_text())
    by_id = {p["question_id"]: p for p in preds}
    assert len(by_id) == len(preds) and grades.keys() <= by_id.keys()
    assert all(g["verdict"] in {"correct", "partial", "incorrect"} for g in grades.values())
    return {k: (by_id[k]["question"], g["verdict"] == "correct") for k, g in grades.items()}


def audit_overlap(split, base, a0):
    with ZipFile("data_private/colab/ktide_bundle_adaptive_v1.zip") as bundle:
        rows = [
            json.loads(line)
            for f in bundle.namelist()
            if f.startswith("data_private/train/") and f.endswith(".jsonl")
            for line in bundle.read(f).splitlines()
        ]
    train_q = {r["question_ko"] for r in rows}
    grams = list(map(tri, train_q))
    queries = [q for q, _ in base.values()]
    near = [max(dice(tri_q, t) for t in grams) for tri_q in map(tri, queries)]
    print(split, "Dice>=0.6", sum(d >= 0.6 for d in near))
    if split != "test_unseen":
        return
    reviewed = Path("data_private/evalset/reviewed_v1.jsonl").read_text().splitlines()
    items = {r["item_id"]: r for r in map(json.loads, reviewed) if r["split"] == "test_unseen"}
    assert items.keys() == base.keys()
    assert all(items[k]["question_ko"] == base[k][0] for k in base)
    concepts = {r["concept_id"] for r in items.values()}
    for close in (False, True):
        ids = [k for k, d in zip(base, near, strict=True) if (d >= 0.6) == close]
        print(
            "Dice>=0.6", close, len(ids), sum(base[k][1] for k in ids), sum(a0[k][1] for k in ids)
        )
    print(
        "bundle",
        len(rows),
        "concepts shared/total",
        len(concepts & {r["concept_id"] for r in rows}),
        len(concepts),
        "exact",
        sum(q in train_q for q in queries),
        "Dice>=0.6",
        sum(d >= 0.6 for d in near),
    )


def main():
    for split, size in [
        ("during_development", 156),
        ("gold_qa", 120),
        ("test_unseen", 50),
        ("mytest", 120),
        ("chal", 100),
    ]:
        probe = split in {"mytest", "chal"}
        prefix = f"probe/{split}_" if probe else ""
        key = "mytest" if probe else split
        base = load_run(prefix + "base_qwen" if probe else "readme_cmp/base_qwen", key)
        a0 = load_run((prefix or "adaptive1/") + "lr3e-5_cooldown_e6", key)
        assert len(base) == size and base.keys() == a0.keys()
        assert all(base[k][0] == a0[k][0] for k in base)
        b, a = ([int(run[k][1]) for k in sorted(base)] for run in (base, a0))
        print(split, size, sum(b), sum(a), paired_bootstrap(a, b, n=10000, seed=42)["ci95"])
        audit_overlap(split, base, a0)


if __name__ == "__main__":
    main()
