"""Local review of the professor-style Gold QA (binds to 127.0.0.1 only).

The user is the authority for the Gold QA: accept, edit or reject each item. The assistive Claude
verification is hidden until asked for, so it does not anchor the decision. Every decision is saved
immediately to data_private/selection/gold_qa_v1/user_review.json.

    uv run python -m ktide.gold_qa_review            # http://127.0.0.1:8772
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ktide.metrics import sentence_count, word_count
from ktide.professor import REPO_ROOT

DIR = REPO_ROOT / "data_private" / "selection" / "gold_qa_v1"
REVIEW = DIR / "user_review.json"
HTML = Path(__file__).with_name("gold_qa_review_ui.html")
LOCK = threading.Lock()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def atomic_write(path: Path, obj) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def load_items() -> list[dict]:
    verify = {r["gold_qa_id"]: r for r in read_jsonl(DIR / "verify" / "claude_verification.jsonl")}
    concepts = {
        c["concept_id"]: c
        for c in json.loads((REPO_ROOT / "data_private/knowledge/concept_map.json").read_text())[
            "concepts"
        ]
    }
    out = []
    for r in read_jsonl(DIR / "gold_qa.jsonl"):
        out.append(
            {
                "gold_qa_id": r["gold_qa_id"],
                "type": r["type"],
                "split": r["split"],
                "concepts": [
                    f"{concepts[c]['canonical_term']} ({concepts[c].get('ko_name') or c})"
                    if c in concepts
                    else c
                    for c in r["concepts"]
                ],
                "touches_public_qa_concept": r.get("touches_public_qa_concept", False),
                "question": r["question"],
                "answer": r["answer"],
                "answer_words": word_count(r["answer"]),
                "answer_sentences": sentence_count(r["answer"]),
                "verification": verify.get(r["gold_qa_id"]),
            }
        )
    return out


class Handler(BaseHTTPRequestHandler):
    items: list = []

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
            review = json.loads(REVIEW.read_text()) if REVIEW.exists() else {}
            return self.send(200, {"items": self.items, "review": review})
        return self.send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/review":
            return self.send(404, {"error": "not found"})
        try:
            p = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except json.JSONDecodeError:
            return self.send(400, {"error": "bad json"})
        gid, decision = p.get("gold_qa_id"), p.get("decision")
        if gid not in {i["gold_qa_id"] for i in self.items} or decision not in (
            "accept",
            "edit",
            "reject",
        ):
            return self.send(400, {"error": "invalid item or decision"})
        q = (p.get("edited_question") or "").strip()
        a = (p.get("edited_answer") or "").strip()
        rec = {
            "decision": decision,
            "edited_question": q if decision == "edit" else "",
            "edited_answer": a if decision == "edit" else "",
            "answer_check": {"words": word_count(a), "sentences": sentence_count(a)} if a else None,
            "note": (p.get("note") or "").strip(),
            "saw_verification": bool(p.get("saw_verification")),
            "updated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        with LOCK:
            review = json.loads(REVIEW.read_text()) if REVIEW.exists() else {}
            review[gid] = rec
            atomic_write(REVIEW, review)
        return self.send(200, {"ok": True, "done": len(review)})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--port", type=int, default=8772)
    args = ap.parse_args(argv)
    Handler.items = load_items()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"http://127.0.0.1:{args.port}  ({len(Handler.items)} items, decisions -> {REVIEW})")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
