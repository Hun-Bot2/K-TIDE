"""Gold QA split in the scorer: judged alone, written to its own metrics file."""

import json
import types

from ktide.evalset import score


def items():
    dev = {"item_id": "dev-1", "question": "q1", "reference_answer_ko": "r1", "split": "dev"}
    gold = score.gold_items(
        [{"gold_qa_id": "gq-1", "question": "q2", "answer": "r2", "type": "definition"}]
    )
    return {"dev-1": dev, **gold}


def fake_codex(prompt, model, reasoning):
    if "[item_id]" in prompt:  # reference judge
        assert "dev-1" not in prompt and "정답 문장의 핵심" in prompt
        return {"text": json.dumps([{"item_id": "gq-1", "verdict": "correct", "reason": ""}])}
    s = {"accuracy": 5, "relevance": 5, "constraints": 4}
    return {"text": json.dumps([{"question_number": 1, "scores": s, "feedback": ""}])}


def test_gold_split_scored_alone(tmp_path, monkeypatch):
    preds = [
        {"question_id": "dev-1", "question": "q1", "answer": "답 하나다."},
        {"question_id": "gq-1", "question": "q2", "answer": "답 둘이다."},
    ]
    (tmp_path / "predictions.json").write_text(json.dumps(preds), encoding="utf-8")
    (tmp_path / "eval_metrics.json").write_text('{"dev": "kept"}', encoding="utf-8")
    monkeypatch.setattr(score, "load_eval", lambda *a: items())
    monkeypatch.setattr(score, "call_codex", fake_codex)
    monkeypatch.setattr(
        score, "load_professor_notebook", lambda: types.SimpleNamespace(eval_system_prompt="P")
    )
    score.main([str(tmp_path), "--repeats", "1", "--split", "gold_qa", "--workers", "1"])

    assert json.loads((tmp_path / "eval_metrics.json").read_text()) == {"dev": "kept"}
    m = json.loads((tmp_path / "eval_metrics_gold_qa.json").read_text())
    assert m["meta"]["n_items"] == 1 and m["meta"]["n_judged"] == 1
    assert m["reference"]["accuracy"]["split"]["gold_qa"]["mean"] == 1.0
    assert m["rubric"]["total"]["split"]["gold_qa"]["n"] == 1


def test_key_point_override(tmp_path, monkeypatch):
    rows = [{"item_id": "dev-1", "question_ko": "q", "key_points_ko": ["a", "b"]}]
    (tmp_path / "reviewed_v1.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    (tmp_path / "key_points_v1_1.jsonl").write_text(
        json.dumps({"item_id": "dev-1", "key_points_ko": ["a 또는 b"]}), encoding="utf-8"
    )
    monkeypatch.setattr(score, "EVAL", tmp_path)
    monkeypatch.setattr(score, "GOLD_QA", tmp_path / "none.jsonl")
    assert score.load_eval("v1")["dev-1"]["key_points_ko"] == ["a", "b"]
    assert score.load_eval("v1_1")["dev-1"]["key_points_ko"] == ["a 또는 b"]
