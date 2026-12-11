"""Final pick among the adaptive-run candidates by Codex Dev verdicts (paired bootstrap).

Steps (local):
  1. import   results ZIP of notebooks/<date>/adaptive_v1.ipynb -> runs/<experiment>/<candidate>/<run>
  2. judge    uv run python -m ktide.evalset.score <run> --split dev --skip-rubric --repeats 1
  3. pick     strict accuracy (correct = 1) per Dev item; the leader is compared with every other
              candidate by the paired bootstrap (Koehn 2004). Ties in strict accuracy fall back to
              the score (correct + 0.5 partial), then to the Dev proxy rank.
Gold and test splits are judged once, afterwards, for the picked candidate only.

Usage:
    uv run python -m ktide.train.select import <results.zip> [--hf] [--experiment adaptive1]
    uv run python -m ktide.train.select pick runs/adaptive1/*/*/
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path, PurePosixPath

from ktide.professor import REPO_ROOT
from ktide.train.task_metric import paired_bootstrap

HF_REPO = "HunBot/K-TIDE-Dataset"
VERDICTS = "eval_ref_during_development_r1.json"


def import_zip(archive: Path, experiment: str) -> list[Path]:
    """Copy candidates/<name>/run/<run dir>/* out of the ZIP. Existing runs are never touched."""
    with zipfile.ZipFile(archive) as z:
        files: dict[Path, list[tuple[str, Path]]] = {}
        for name in z.namelist():
            p = PurePosixPath(name)
            if len(p.parts) >= 5 and p.parts[0] == "candidates" and p.parts[2] == "run":
                dest = REPO_ROOT / "runs" / experiment / p.parts[1] / p.parts[3]
                files.setdefault(dest, []).append((name, Path(*p.parts[4:])))
        made = []
        for dest, members in files.items():
            if dest.exists():
                print("exists, skipped:", dest)
                continue
            for name, rel in members:
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                (dest / rel).write_bytes(z.read(name))
            made.append(dest)
    return made


def pick(runs: list[Path], n_boot: int = 2000) -> dict:
    table = {}
    for run in runs:
        v = json.loads((run / VERDICTS).read_text(encoding="utf-8"))
        ids = sorted(v)
        table[str(run)] = {
            "ids": ids,
            "strict": [float(v[i]["verdict"] == "correct") for i in ids],
            "score": [{"correct": 1.0, "partial": 0.5}.get(v[i]["verdict"], 0.0) for i in ids],
        }
    first = next(iter(table.values()))["ids"]
    assert all(t["ids"] == first for t in table.values()), "candidates were judged on different items"
    order = sorted(table, key=lambda r: (sum(table[r]["strict"]), sum(table[r]["score"])),
                   reverse=True)
    lead = order[0]
    out = {"pick": lead, "n_items": len(first),
           "ranking": [{"run": r, "strict": sum(table[r]["strict"]), "score": sum(table[r]["score"])}
                       for r in order],
           "vs_pick": {r: paired_bootstrap(table[lead]["strict"], table[r]["strict"], n_boot)
                       for r in order[1:]}}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("import")
    a.add_argument("archive")
    a.add_argument("--hf", action="store_true", help=f"download the archive from {HF_REPO}")
    a.add_argument("--experiment", default="adaptive1")
    b = sub.add_parser("pick")
    b.add_argument("runs", type=Path, nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "import":
        path = Path(args.archive)
        if args.hf:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(HF_REPO, args.archive, repo_type="dataset"))
        for d in import_zip(path, args.experiment):
            print(d)
    else:
        print(json.dumps(pick(args.runs), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
