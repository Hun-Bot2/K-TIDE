"""Cheap in-training task metric for checkpoint decisions, and the paired bootstrap.

Why: validation loss and reference NLL did not track Judge accuracy (diag v1: loss was lowest
at about 2 epochs while Judge accuracy kept rising up to 6 epochs). Calling the LLM judge after
every epoch is not possible inside the notebook, so training decisions use a proxy that was
checked against existing Codex verdicts on Dev (5 runs x 156 items, 2026-12-11):
- item level: AUC 0.86 for "correct" vs the rest
- run level: the same order as the Codex correct counts (5 of 5 runs)
- paired: for the same item, the higher-proxy answer is the Codex-correct one in 83% of the
  pairs where exactly one is correct
The proxy is the mean of character chrF (beta 2) against the reference answer and key-point
coverage (share of each key point's character bigrams found in the answer).

The proxy only steers training (halting, early stopping, cooldown). The final pick among the
saved candidates uses the Codex judge with the paired bootstrap (Koehn 2004, §5).

Usage (local, writes the Dev-only reference file for the notebook):
    uv run python -m ktide.train.task_metric --build-refs <out.json> --train <qa.jsonl ...>
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import random
import re
import statistics
from pathlib import Path

VERDICT = re.compile(r"\s*(아니다|아니요|그렇지 않다|같지 않다|그렇다|맞다|예[.,])")
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def _ngrams(s: str, n: int) -> collections.Counter:
    s = s.replace(" ", "")
    return collections.Counter(s[i : i + n] for i in range(len(s) - n + 1))


def chrf(hyp: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    ps, rs = [], []
    for n in range(1, max_n + 1):
        h, r = _ngrams(hyp, n), _ngrams(ref, n)
        if not h or not r:
            continue
        m = sum((h & r).values())
        ps.append(m / sum(h.values()))
        rs.append(m / sum(r.values()))
    if not ps:
        return 0.0
    p, r = statistics.mean(ps), statistics.mean(rs)
    return 0.0 if p + r == 0 else (1 + beta**2) * p * r / (beta**2 * p + r)


def key_point_coverage(hyp: str, key_points: list[str]) -> float:
    h = _ngrams(hyp, 2)
    cov = []
    for k in key_points:
        kg = _ngrams(k, 2)
        if kg:
            cov.append(sum((kg & h).values()) / sum(kg.values()))
    return statistics.mean(cov) if cov else 0.0


def item_score(answer: str, ref: dict) -> float:
    return 0.5 * chrf(answer, ref["reference"]) + 0.5 * key_point_coverage(answer, ref["key_points"])


def summarize(answers: dict[str, str], refs: list[dict]) -> tuple[dict, dict[str, float]]:
    """Aggregate metrics and per-item scores. `answers` maps item id -> answer text."""
    per = {r["id"]: item_score(answers[r["id"]], r) for r in refs}
    out = {"proxy": statistics.mean(per.values())}
    clean = [per[r["id"]] for r in refs if r.get("clean")]
    if clean:
        out["proxy_clean"] = statistics.mean(clean)
    by_type = collections.defaultdict(list)
    for r in refs:
        by_type[r["question_type"]].append(per[r["id"]])
    out |= {f"proxy_type/{t}": statistics.mean(v) for t, v in sorted(by_type.items())}
    texts = [answers[r["id"]] for r in refs]
    out["over_40_eojeol"] = sum(len(a.split()) > 40 for a in texts) / len(texts)
    judg = [answers[r["id"]] for r in refs if r["question_type"] == "judgment"]
    if judg:
        out["judgment_verdict_first"] = sum(bool(VERDICT.match(a)) for a in judg) / len(judg)
    calc = [r for r in refs if r["question_type"] == "calculation"]
    if calc:
        hit = 0
        for r in calc:
            want = NUMBER.findall(r["reference"])
            hit += bool(want) and want[0] in NUMBER.findall(answers[r["id"]])
        out["calculation_number_hit"] = hit / len(calc)
    return out, per


def paired_bootstrap(a: list[float], b: list[float], n: int = 2000, seed: int = 0) -> dict:
    """Koehn (2004) paired bootstrap: resample items with replacement, compare both systems on
    the same resample. Returns the share of resamples where a beats b and the 95% interval of
    the summed difference."""
    assert len(a) == len(b) and a
    rng = random.Random(seed)
    idx = range(len(a))
    wins, diffs = 0, []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        d = sum(a[i] - b[i] for i in s)
        diffs.append(d)
        wins += d > 0
    diffs.sort()
    return {"p_a_better": wins / n, "diff": sum(a) - sum(b),
            "ci95": (diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1])}


def build_refs(out: Path, train_files: list[Path], gold_threshold: float = 0.6) -> dict:
    """Dev-only references for the notebook. Test and Gold references are never written, so
    the final test sets stay outside the training run. `clean` marks Dev items whose closest
    training question has character-trigram dice below 0.6."""
    from ktide.evalset.score import load_eval
    from ktide.train_data.augment_qa import dice, tri

    ev = load_eval()
    train_q = {
        json.loads(line)["question_ko"].strip()
        for f in train_files
        for line in f.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    tq = [tri(q) for q in train_q]
    refs = []
    for iid, it in sorted(ev.items()):
        if it.get("split") != "dev":
            continue
        kps = it.get("key_points_ko") or []
        if isinstance(kps, str):
            kps = ast.literal_eval(kps)
        best = max(dice(tri(it["question_ko"]), t) for t in tq)
        refs.append({"id": iid, "question": it["question_ko"], "question_type": it["question_type"],
                     "reference": it["reference_answer_ko"], "key_points": list(kps),
                     "clean": best < gold_threshold})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(refs, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"dev": len(refs), "clean": sum(r["clean"] for r in refs)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-refs", type=Path, required=True)
    ap.add_argument("--train", type=Path, nargs="+", required=True)
    args = ap.parse_args(argv)
    print(json.dumps(build_refs(args.build_refs, args.train)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
