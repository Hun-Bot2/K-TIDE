"""Linear weight interpolation of two fine-tuned models from the same base (model soup / WiSE-FT style).

theta = (1 - alpha) * theta_a + alpha * theta_b, element-wise, computed in float32 and stored in the
dtype of model A. Every non-weight file (config, tokenizer, generation_config) is copied byte for
byte from model A, after checking that model B has identical copies (ADR-0001).

Usage:
    uv run python -m ktide.train.merge --a <dir_a> --b <dir_b> --alpha 0.5 --out <dir>/qwen25_sft_model
"""

from __future__ import annotations

import argparse
import filecmp
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

WEIGHTS = "model.safetensors"


def merge(a: Path, b: Path, alpha: float, out: Path) -> dict:
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    files_a = sorted(p.name for p in a.iterdir() if p.is_file())
    files_b = sorted(p.name for p in b.iterdir() if p.is_file())
    if files_a != files_b:
        raise SystemExit(f"file lists differ: {files_a} vs {files_b}")
    for name in files_a:
        if name != WEIGHTS and not filecmp.cmp(a / name, b / name, shallow=False):
            raise SystemExit(f"{name} differs between models")
    sa, sb = load_file(a / WEIGHTS), load_file(b / WEIGHTS)
    if sa.keys() != sb.keys():
        raise SystemExit("tensor names differ")
    merged, delta_sq, norm_sq = {}, 0.0, 0.0
    for k, ta in sa.items():
        tb = sb[k]
        if ta.shape != tb.shape:
            raise SystemExit(f"shape mismatch at {k}")
        fa, fb = ta.float(), tb.float()
        delta_sq += float(((fb - fa) ** 2).sum())
        norm_sq += float((fa**2).sum())
        merged[k] = ((1 - alpha) * fa + alpha * fb).to(ta.dtype).contiguous()
    out.mkdir(parents=True)
    for name in files_a:
        if name != WEIGHTS:
            shutil.copyfile(a / name, out / name)
    save_file(merged, out / WEIGHTS, metadata={"format": "pt"})
    return {"alpha": alpha, "tensors": len(merged), "rel_dist_b_vs_a": (delta_sq / norm_sq) ** 0.5}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if not 0.0 <= args.alpha <= 1.0:
        raise SystemExit("alpha must be in [0, 1]")
    torch.set_grad_enabled(False)
    print(merge(args.a, args.b, args.alpha, args.out))


if __name__ == "__main__":
    main()
