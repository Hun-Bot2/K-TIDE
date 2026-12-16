"""One blocking experiment on Linux. No polling service, credentials or model calls.

Use 'wait' over SSH or 'run' inside tmux. Write outputs below KTIDE_JOB_OUT.
Only the recipient certificate goes to the worker. Use the local key to recover.
Power controls stay with the user. This worker never changes the Pod lifecycle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

CHUNK = 32 * 1024 * 1024


def _encrypt(cert: Path, data: bytes) -> bytes:
    return subprocess.run(
        [
            "openssl",
            "cms",
            "-encrypt",
            "-binary",
            "-aes-256-gcm",
            "-outform",
            "DER",
            "-recip",
            str(cert),
            "-keyopt",
            "rsa_padding_mode:oaep",
        ],
        input=data,
        capture_output=True,
        check=True,
        timeout=60,
    ).stdout


def _decrypt(key: Path, data: bytes) -> bytes:
    # Do not release plaintext unless the authentication tag was verified.
    return subprocess.run(
        ["openssl", "cms", "-decrypt", "-binary", "-inform", "DER", "-inkey", str(key)],
        input=data,
        capture_output=True,
        check=True,
        timeout=60,
    ).stdout


def _save(path: Path, data: bytes):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(data).digest():
        raise OSError("archive read-back failed")


def _pack(source: Path, volume: Path, cert: Path):
    # Independent bounded CMS objects avoid multi-GiB DER buffers. The encrypted
    # index pins the length, order and digest of every part of the same tar stream.
    blocks = []
    for p in source.rglob("*"):
        if p.is_symlink() or not (p.is_file() or p.is_dir()):
            raise ValueError("only regular files and directories can be archived")
        if p.is_file() and p.stat().st_nlink > 1:
            raise ValueError("use standalone files, not hard links")
    with subprocess.Popen(
        ["tar", "-cf", "-", "-C", str(source), "."], stdout=subprocess.PIPE
    ) as tar:
        try:
            while data := tar.stdout.read(CHUNK):
                blob = _encrypt(cert, data)
                _save(volume / f"{len(blocks):06d}.cms", blob)
                blocks.append(hashlib.sha256(blob).hexdigest())
            if tar.wait() or not blocks:
                raise OSError("tar failed")
        except BaseException:
            tar.kill()
            raise
    _save(volume / "index.cms", _encrypt(cert, json.dumps(blocks).encode()))


def recover(volume: Path, key: Path, destination: Path):
    """Verify and unpack to a new local directory only after all parts authenticate."""
    if destination.exists():
        raise FileExistsError(destination)
    hashes = json.loads(_decrypt(key, (volume / "index.cms").read_bytes()))
    if not isinstance(hashes, list) or not hashes:
        raise ValueError("empty archive")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)
        with tempfile.TemporaryFile(dir=stage) as stream:
            for i, expected in enumerate(hashes):
                blob = (volume / f"{i:06d}.cms").read_bytes()
                if hashlib.sha256(blob).hexdigest() != expected:
                    raise ValueError("archive part digest mismatch")
                stream.write(_decrypt(key, blob))
            stream.seek(0)
            with tarfile.open(fileobj=stream, mode="r:") as tar:
                for item in tar:
                    if not (item.isfile() or item.isdir()):
                        raise ValueError("unsafe archive entry")
                    tar.extract(item, stage, filter="data")
        receipt = json.loads((stage / "job_receipt.json").read_text())
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)
    return receipt


def _wait(command, out, seconds):
    env = dict(os.environ, KTIDE_JOB_OUT=str(out.resolve()))
    env.pop("RUNPOD_API_KEY", None)
    with (
        (out / "job.log").open("xb") as log,
        subprocess.Popen(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        ) as job,
    ):
        try:
            return job.wait(timeout=seconds), False
        except subprocess.TimeoutExpired:
            try:
                os.killpg(job.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                job.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            # Also close any remaining workers from the same foreground command.
            try:
                os.killpg(job.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            job.wait()
            return 124, True


def run(command, output: Path, volume: Path, cert: Path, seconds: int):
    if not command or seconds <= 0:
        raise ValueError("expected a command and positive time limit")
    if output.exists() or volume.exists():
        raise FileExistsError("choose new output and archive directories")
    src, dst = output.resolve(), volume.resolve()
    if src.is_relative_to(dst) or dst.is_relative_to(src):
        raise ValueError("scratch and archive paths must be disjoint")
    if src.is_relative_to(Path("/workspace")):
        raise ValueError("keep plaintext on private scratch storage")
    if b"PRIVATE KEY" in cert.read_bytes():
        raise ValueError("provide a public certificate only")
    output.mkdir(mode=0o700)
    volume.mkdir(mode=0o700)
    _save(volume / "check.cms", _encrypt(cert, b"archive preflight"))
    start = time.monotonic()
    try:
        result, expired = _wait(command, output, seconds)
    except OSError as exc:
        result, expired = 127, False
        (output / "launch_error.txt").write_text(type(exc).__name__)
    receipt = {
        "returncode": result,
        "timed_out": expired,
        "elapsed": round(time.monotonic() - start, 3),
    }
    _save(output / "job_receipt.json", json.dumps(receipt).encode())
    _pack(output, volume, cert)
    _save(volume / "complete.json", json.dumps(dict(receipt, request_stop=False)).encode())
    print(json.dumps(receipt), flush=True)
    return result if result >= 0 else 128 - result


def _independent_wait(options):
    """Block once while a separate session owns training and backup.

    No SSH stream is held by the worker. If the client disconnects or the
    waiting wrapper dies, the worker can complete even without a reader.
    """
    with tempfile.TemporaryFile() as status:
        proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "run", *options],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=status,
            stderr=subprocess.STDOUT,
        )
        result = proc.wait()
        status.seek(0)
        print(status.read().decode(errors="replace").rstrip(), flush=True)
    return result if result >= 0 else 128 - result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    job = modes.add_parser("run", aliases=["wait"])
    job.add_argument("--output", type=Path, required=True)
    job.add_argument("--archive", type=Path, required=True)
    job.add_argument("--recipient", type=Path, required=True)
    job.add_argument("--seconds", type=int, required=True)
    job.add_argument("command", nargs=argparse.REMAINDER)
    unpack = modes.add_parser("recover")
    unpack.add_argument("--archive", type=Path, required=True)
    unpack.add_argument("--key", type=Path, required=True)
    unpack.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    if args.mode == "wait":
        return _independent_wait(argv[1:])
    if args.mode == "recover":
        print(json.dumps(recover(args.archive, args.key, args.out)))
        return 0
    cmd = args.command
    if cmd[:1] == ["--"]:
        cmd = cmd[1:]
    return run(cmd, args.output, args.archive, args.recipient, args.seconds)


if __name__ == "__main__":
    raise SystemExit(main())
