"""Teacher rewrite: paired deterministic sample, provenance on every row, bad replies dropped."""

import json

from ktide.train_data import rewrite_pool as rp


def rows():
    out = []
    for i in range(40):
        role = "general" if i % 4 == 0 else "domain"
        out.append(
            {"qa_id": f"s1-{i:05d}", "source": "a" if i % 2 else "b", "source_role": role,
             "language": "en", "concepts": "[]", "concept_id": None, "touches_unseen": False,
             "question_ko": f"q{i}", "answer_ko": f"a{i}"}
        )
    return out


def test_sample_is_deterministic_and_domain_only():
    a, b = rp.sample(rows(), 10), rp.sample(rows(), 10)
    assert [r["qa_id"] for r in a] == [r["qa_id"] for r in b]
    assert all(r["source_role"] == "domain" for r in a) and len(a) == 10


def test_merge_keeps_provenance_and_drops_missing():
    batch = rp.sample(rows(), 2)
    reply = {"text": json.dumps([{"id": batch[0]["qa_id"], "instruction": "Q", "response": "A"}])}
    got = rp.merge(batch, reply, "gpt")
    assert len(got) == 1
    row = got[0]
    assert row["orig_qa_id"] == batch[0]["qa_id"] and row["provenance"] == "llm_teacher"
    assert row["teacher"] == "gpt-6.2-sol" and row["question_ko"] == "Q"
    assert rp.merge(batch, {"text": "not json"}, "gpt") == []


def test_build_arms_pairs_rows(tmp_path, monkeypatch):
    pool = rows()
    pool_file = tmp_path / "pool.jsonl"
    pool_file.write_text("".join(json.dumps(r) + "\n" for r in pool))
    monkeypatch.setattr(rp, "POOL", pool_file)
    src = tmp_path / "rw"
    (src / "gpt").mkdir(parents=True)
    picked = rp.sample(pool, 4)
    reply = {"text": json.dumps([{"id": r["qa_id"], "instruction": "Q " + r["question_ko"],
                                  "response": "A"} for r in picked[:3]])}
    (src / "gpt" / "qa.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rp.merge(picked, reply, "gpt")))

    class Tok:
        def __call__(self, text):
            return {"input_ids": text.split()}

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: Tok())
    monkeypatch.setattr("ktide.train_data.stage1_pool.eval_questions", lambda: ["zzz unrelated"])
    s = rp.build_arms(["gpt"], src=src, out=tmp_path / "arms")
    asis = [json.loads(x) for x in (tmp_path / "arms/asis/qa.jsonl").open()]
    gpt = [json.loads(x) for x in (tmp_path / "arms/gpt/qa.jsonl").open()]
    assert s["rows"] == 3 and [r["qa_id"] for r in asis] == [r["orig_qa_id"] for r in gpt]


def test_parse_array_with_code_fences_inside():
    item = {"id": "s1-1", "instruction": "Q", "response": "Use:\n```python\nx = 1\n```\nDone."}
    text = json.dumps([item])
    assert rp.parse_array(text) == [item]
    assert rp.parse_array("```json\n" + text + "\n```") == [item]
