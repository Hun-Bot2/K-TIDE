import json

import pytest

from ktide.public_demo import examples, main, run, score


def test_public_split():
    train, test = examples()
    assert (len(train), len(test)) == (128, 32)
    assert (train, test) == examples()

    def keys(rows):
        return {tuple(sorted(r["id"].split("-"))) for r in rows}

    assert not keys(train) & keys(test)
    for rows in (train, test):
        assert len(keys(rows)) * 2 == len(rows)
        assert len(set(r["id"] for r in rows)) == len(rows)
        for r in rows:
            x, y = map(int, r["question"].split(" > "))
            assert r["answer"] == ("참" if x > y else "거짓")


def test_scores_and_coverage(tmp_path, capsys):
    _, test = examples()
    predictions = [dict(id=r["id"], output=r["answer"]) for r in reversed(test)]
    predictions[0]["output"] = "?"
    path = tmp_path / "preds.json"
    path.write_text(json.dumps(predictions))
    main(["score", str(path)])
    assert json.loads(capsys.readouterr().out) == dict(
        n=32, correct=31, invalid=1, accuracy=31 / 32
    )
    for bad in (
        predictions[:-1],
        predictions + [predictions[0]],
        predictions + [dict(id="?", output="")],
    ):
        with pytest.raises(ValueError):
            score(test, bad)


def test_constant_fixture(capsys):
    main(["check"])
    assert "'accuracy': 0.5" in capsys.readouterr().out


def test_no_cpu_training(monkeypatch, tmp_path):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="dedicated CUDA"):
        run("train", tmp_path / "run", None)
    assert not (tmp_path / "run").exists()
