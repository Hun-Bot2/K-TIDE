"""Submission publishing: fixed URL, dry run by default, verification before any upload."""

import pytest

from ktide import publish_model


def test_url_is_fixed():
    assert publish_model.model_zip_url() == (
        "https://huggingface.co/HunBot/K-TIDE-Qwen2.5-1.5B/resolve/main/qwen25_sft_model.zip"
    )


def test_dry_run_does_not_upload(tmp_path, monkeypatch, capsys):
    z = tmp_path / "m.zip"
    z.write_bytes(b"x")
    monkeypatch.setattr(publish_model, "verify", lambda p: {"do_sample": False})

    def no_upload(*a, **k):
        raise AssertionError("uploaded without --yes")

    monkeypatch.setattr("huggingface_hub.HfApi.upload_file", no_upload)
    publish_model.main([str(z)])
    assert "dry run" in capsys.readouterr().out


def test_failed_verification_blocks_upload(tmp_path, monkeypatch):
    z = tmp_path / "m.zip"
    z.write_bytes(b"x")

    def bad(p):
        raise AssertionError("not greedy")

    monkeypatch.setattr(publish_model, "verify", bad)
    fail = lambda *a, **k: pytest.fail("uploaded")  # noqa: E731
    monkeypatch.setattr("huggingface_hub.HfApi.upload_file", fail)
    with pytest.raises(AssertionError):
        publish_model.main([str(z), "--yes"])
