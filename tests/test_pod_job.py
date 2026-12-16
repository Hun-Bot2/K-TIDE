"""Local-only contract tests. No RunPod API, login, instance, or network needed."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ktide.train import pod_job


@pytest.fixture
def certificates(tmp_path):
    if not shutil.which("openssl") or not shutil.which("tar"):
        pytest.skip("OpenSSL and tar required")
    key = tmp_path / "key.pem"
    cert = tmp_path / "cert.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key),
            "-out",
            str(cert),
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=offline-test",
        ],
        check=True,
        capture_output=True,
    )
    return key, cert


def test_sealed_job_roundtrip_and_truncation(tmp_path, certificates, monkeypatch):
    key, cert = certificates
    scratch, volume, dest = [tmp_path / n for n in ["scratch", "volume", "dest"]]
    monkeypatch.setattr(pod_job, "CHUNK", 2048)
    monkeypatch.setenv("RUNPOD_API_KEY", "synthetic-example")
    cmd = [
        sys.executable,
        "-c",
        "import os,pathlib; assert 'RUNPOD_API_KEY' not in os.environ; "
        "p=pathlib.Path(os.environ['KTIDE_JOB_OUT']); (p/'model.bin').write_bytes(b'abc'*8000); "
        "print('log from test')",
    ]
    assert pod_job.run(cmd, scratch, volume, cert, 10) == 0
    assert len(list(volume.glob("0*.cms"))) > 2
    assert all(b"log from test" not in p.read_bytes() for p in volume.iterdir())
    assert pod_job.recover(volume, key, dest)["returncode"] == 0
    assert (dest / "model.bin").read_bytes() == b"abc" * 8000
    assert (dest / "job.log").read_text().strip() == "log from test"
    assert not json.loads((volume / "complete.json").read_text())["request_stop"]
    with pytest.raises(FileExistsError):
        pod_job.recover(volume, key, dest)
    p = volume / "000001.cms"
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError, match="digest"):
        pod_job.recover(volume, key, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize(
    ("code", "expected"), [("raise SystemExit(7)", 7), ("import time;time.sleep(10)", 124)]
)
def test_failure_and_timeout_are_archived(code, expected, certificates, tmp_path):
    key, cert = certificates
    cmd = [sys.executable, "-c", code]
    store = tmp_path / "volume"
    assert pod_job.run(cmd, tmp_path / "job", store, cert, 1) == expected
    receipt = pod_job.recover(store, key, tmp_path / "dest")
    assert receipt["returncode"] == expected
    assert receipt["timed_out"] == (expected == 124)


def test_fail_before_training_for_unsafe_settings(tmp_path, certificates):
    key, cert = certificates

    def call(src, dst, recipient=cert):
        pod_job.run(["never-start"], src, dst, recipient, 1)

    with pytest.raises(ValueError, match="public"):
        call(tmp_path / "out", tmp_path / "arc", key)
    with pytest.raises(FileExistsError):
        call(tmp_path, tmp_path / "arc")
    with pytest.raises(ValueError, match="disjoint"):
        call(tmp_path / "a", tmp_path / "a" / "inside")
    with pytest.raises(ValueError, match="private"):
        call(Path("/workspace/plaintext"), tmp_path / "arc")
    assert not (tmp_path / "out").exists()


def test_symlinks_do_not_escape_archive(tmp_path, certificates):
    _, cert = certificates
    source = tmp_path / "out"
    source.mkdir()
    (source / "invalid").symlink_to(cert)
    with pytest.raises(ValueError, match="regular"):
        pod_job._pack(source, tmp_path, cert)


def test_failed_command_launch_retains_receipt(tmp_path, certificates):
    key, cert = certificates
    assert (
        pod_job.run(["/absent-ktide-command"], tmp_path / "out", tmp_path / "vol", cert, 2) == 127
    )
    assert pod_job.recover(tmp_path / "vol", key, tmp_path / "read")["returncode"] == 127


def wait_argv(tmp_path, certificates):
    _, cert = certificates
    return [
        sys.executable,
        str(Path(pod_job.__file__).resolve()),
        "wait",
        "--output",
        str(tmp_path / "scratch"),
        "--archive",
        str(tmp_path / "archive"),
        "--recipient",
        str(cert),
        "--seconds",
        "10",
    ]


def test_stop_switch_rejected(tmp_path, certificates):
    cmd = wait_argv(tmp_path, certificates)
    p = subprocess.run(
        [*cmd, "--stop-this-pod", "example", "--", "unreachable"], capture_output=True
    )
    assert p.returncode == 2
    assert not (tmp_path / "scratch").exists()


def test_independent_wait_includes_archive(tmp_path, certificates):
    key, _ = certificates
    cmd = wait_argv(tmp_path, certificates)
    job = [*cmd, "--", sys.executable, "-c", "print('private fixture'); raise SystemExit(7)"]
    p = subprocess.run(job, capture_output=True, timeout=15)
    assert p.returncode == 7
    assert b"private fixture" not in p.stdout + p.stderr
    assert json.loads(p.stdout)["returncode"] == 7
    complete = json.loads((tmp_path / "archive/complete.json").read_text())
    assert complete["returncode"] == 7 and complete["request_stop"] is False
    dest = tmp_path / "dest"
    assert pod_job.recover(tmp_path / "archive", key, dest)["returncode"] == 7
    assert (dest / "job.log").read_text().strip() == "private fixture"


def test_losing_waiter_does_not_cancel_worker(tmp_path, certificates):
    import time

    key, _ = certificates
    cmd = wait_argv(tmp_path, certificates)
    mark = tmp_path / "ready"
    complete = tmp_path / "archive" / "complete.json"
    job = [
        *cmd,
        "--",
        sys.executable,
        "-c",
        "from pathlib import Path; import sys,time; Path(sys.argv[1]).touch(); "
        "time.sleep(0.35); print('done')",
        str(mark),
    ]

    def expect(path):
        end = time.monotonic() + 10
        while not path.exists() and time.monotonic() < end:
            time.sleep(0.02)
        assert path.exists()

    with subprocess.Popen(job, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as proc:
        expect(mark)
        assert not complete.exists()
        proc.terminate()
        assert proc.wait(timeout=3) != 0
    expect(complete)
    assert pod_job.recover(tmp_path / "archive", key, tmp_path / "recovered")["returncode"] == 0
    assert (tmp_path / "recovered/job.log").read_text().strip() == "done"


def test_unsupported_link_aliases_fail_before_tar(tmp_path, certificates):
    _, cert = certificates
    src = tmp_path / "out"
    src.mkdir()
    f = src / "a"
    f.write_bytes(b"example")
    (src / "b").hardlink_to(f)
    with pytest.raises(ValueError, match="hard links"):
        pod_job._pack(src, tmp_path, cert)
