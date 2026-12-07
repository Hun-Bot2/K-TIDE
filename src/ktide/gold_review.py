"""Local labeler for the Gold Relevance Set user sample (binds to 127.0.0.1 only).

Shows only question and answer (no dataset, scores, stratum or selection decision), following
docs/research/gold_labeling_guide.md. Every label is saved immediately to
data_private/selection/gold_v1/user_labels.json.

    uv run python -m ktide.gold_review subset      # pick the stratified 100-item user sample once
    uv run python -m ktide.gold_review             # http://127.0.0.1:8771
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ktide.professor import REPO_ROOT

GOLD = REPO_ROOT / "data_private" / "selection" / "gold_v1"
SUBSET = GOLD / "user_subset.json"
LABELS = GOLD / "user_labels.json"
HTML = Path(__file__).with_name("gold_review_ui.html")
LOCK = threading.Lock()
FIELDS = {
    "relevant": {"yes", "no", "unsure"},
    "question_type": {
        "definition",
        "mechanism",
        "purpose",
        "limitation",
        "comparison",
        "misconception",
        "result",
        "calculation",
        "other",
    },
    "answer_correct": {"correct", "partial", "wrong", "cannot_judge"},
    "usable": {"yes", "no"},
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def atomic_write(path: Path, obj) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def pick_subset(seed: int = 20261206, n: int = 100) -> list[str]:
    """Stratified: half from the keyword-matched or high-semantic region, half from the rest,
    spread over datasets and over the dev/report halves."""
    items = read_jsonl(GOLD / "gold_items.jsonl")
    rng = random.Random(seed)
    groups: dict[tuple, list[str]] = {}
    for it in items:
        dataset, kw, sbin = it["stratum"].split("|")
        likely = kw == "True" or sbin == "high"
        groups.setdefault((likely, dataset, it["gold_split"]), []).append(it["gold_id"])
    keys = sorted(groups)
    per = {k: n // 2 // len([g for g in keys if g[0] == k[0]]) for k in keys}
    chosen = []
    for k in keys:
        chosen += rng.sample(groups[k], min(per[k], len(groups[k])))
    rest = [it["gold_id"] for it in items if it["gold_id"] not in set(chosen)]
    chosen += rng.sample(rest, max(0, n - len(chosen)))
    rng.shuffle(chosen)
    return chosen


def concepts() -> list[dict]:
    data = json.loads((REPO_ROOT / "data_private/knowledge/concept_map.json").read_text())
    return [
        {"id": c["concept_id"], "en": c["canonical_term"], "ko": c.get("ko_name") or ""}
        for c in data["concepts"]
    ]


class Handler(BaseHTTPRequestHandler):
    items: list = []
    concept_list: list = []

    def log_message(self, *args):
        pass

    def send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self.send(200, HTML.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/items":
            labels = json.loads(LABELS.read_text()) if LABELS.exists() else {}
            return self.send(
                200, {"items": self.items, "concepts": self.concept_list, "labels": labels}
            )
        return self.send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/label":
            return self.send(404, {"error": "not found"})
        try:
            p = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except json.JSONDecodeError:
            return self.send(400, {"error": "bad json"})
        gid = p.get("gold_id")
        if gid not in {i["gold_id"] for i in self.items}:
            return self.send(400, {"error": "unknown item"})
        rec = {"updated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds")}
        for field, allowed in FIELDS.items():
            value = p.get(field)
            if value not in allowed and value not in (None, ""):
                return self.send(400, {"error": f"bad {field}"})
            rec[field] = value or None
        known = {c["id"] for c in self.concept_list}
        rec["cku_ids"] = [c for c in p.get("cku_ids", []) if c in known]
        rec["note"] = (p.get("note") or "").strip()
        with LOCK:
            labels = json.loads(LABELS.read_text()) if LABELS.exists() else {}
            labels[gid] = rec
            atomic_write(LABELS, labels)
        return self.send(200, {"ok": True, "done": len(labels)})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("command", nargs="?", default="serve", choices=["serve", "subset"])
    ap.add_argument("--port", type=int, default=8771)
    args = ap.parse_args(argv)
    if args.command == "subset":
        if SUBSET.exists():
            raise SystemExit(f"{SUBSET} exists; the user sample is fixed once drawn")
        atomic_write(SUBSET, pick_subset())
        print(f"user sample: {len(json.loads(SUBSET.read_text()))} items -> {SUBSET}")
        return 0
    ids = json.loads(SUBSET.read_text())
    blind = {r["gold_id"]: r for r in read_jsonl(GOLD / "blind_items.jsonl")}
    Handler.items = [blind[i] for i in ids]
    Handler.concept_list = concepts()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"http://127.0.0.1:{args.port}  ({len(ids)} items, labels -> {LABELS})")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
