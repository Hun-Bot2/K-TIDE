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
