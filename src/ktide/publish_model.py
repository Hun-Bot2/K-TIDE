"""Publish a packaged model ZIP as the submission model (the file behind MODEL_ZIP_URL).

The training notebooks upload every full run's package to the dataset repo
(`models/<condition>/<data>/<run id>.zip`). After scoring, the chosen package is copied to the
public model repo under a fixed name, so MODEL_ZIP_URL never changes; the repo's commit history
keeps the earlier submissions.

The ZIP is checked with the professor's own `unpack_model` and for greedy decoding before upload.
Without --yes it only prints what it would do (the target repo is public).

Usage:
    uv run python -m ktide.publish_model --hf models/A1/asg-v1.2/<run id>.zip          # dry run
    uv run python -m ktide.publish_model --hf models/A1/asg-v1.2/<run id>.zip --yes
    uv run python -m ktide.publish_model path/to/qwen25_sft_model.zip --yes             # local file
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
from pathlib import Path

HF_REPO = "HunBot/K-TIDE-Dataset"
SUBMISSION_REPO = "HunBot/K-TIDE-Qwen2.5-1.5B"
SUBMISSION_FILE = "qwen25_sft_model.zip"


def model_zip_url(repo: str = SUBMISSION_REPO, name: str = SUBMISSION_FILE) -> str:
    return f"https://huggingface.co/{repo}/resolve/main/{name}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(zpath: Path) -> dict:
    """Unpack with the professor's code and check the decoding settings the notebook will use."""
    import torch
    from transformers import AutoTokenizer, GenerationConfig, Qwen2Config, Qwen2ForCausalLM

    from ktide.check_generation_config import effective
    from ktide.professor import load_professor_notebook

    nb = load_professor_notebook()
    limit = nb.constants["MAX_PACKAGE_BYTES"]
    assert zpath.stat().st_size <= limit, "package exceeds the size limit"
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "m"
        nb.fn("unpack_model")(zpath, target)  # raises if the package is invalid
        conf = Qwen2Config.from_pretrained(target)
        with torch.device("meta"):
            meta = Qwen2ForCausalLM(conf)
        meta.generation_config = GenerationConfig.from_pretrained(target)
        eff = effective(meta, AutoTokenizer.from_pretrained(target))
    assert eff["do_sample"] is False and eff["repetition_penalty"] == 1.0, f"not greedy: {eff}"
    return eff


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("archive", help="local ZIP path, or a path inside the dataset repo with --hf")
    ap.add_argument("--hf", action="store_true", help=f"download the ZIP from {HF_REPO}")
    ap.add_argument("--repo", default=SUBMISSION_REPO)
    ap.add_argument("--yes", action="store_true", help="really upload (the repo is public)")
    args = ap.parse_args(argv)

    if args.hf:
        from huggingface_hub import hf_hub_download

        zpath = Path(hf_hub_download(HF_REPO, args.archive, repo_type="dataset"))
    else:
        zpath = Path(args.archive).expanduser()
    eff = verify(zpath)
    digest = sha256(zpath)
    print(f"package: {zpath} ({zpath.stat().st_size // 2**20} MB, sha256 {digest[:16]}...)")
    print("professor unpack_model: ok | greedy:", eff["do_sample"] is False)
    print(f"target: {args.repo}/{SUBMISSION_FILE}")
    if not args.yes:
        print("dry run: add --yes to upload")
        return

    from huggingface_hub import HfApi

    source = args.archive if args.hf else zpath.name
    HfApi().upload_file(
        path_or_fileobj=str(zpath),
        path_in_repo=SUBMISSION_FILE,
        repo_id=args.repo,
        repo_type="model",
        commit_message=f"submission <- {source} (sha256 {digest[:16]})",
    )
    print("uploaded. MODEL_ZIP_URL:", model_zip_url(args.repo))


if __name__ == "__main__":
    main()
