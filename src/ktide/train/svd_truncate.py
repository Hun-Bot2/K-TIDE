"""Keep only the top-r singular directions of a fine-tuned model's weight change.

For every linear layer that LoRA would touch, delta = W_ft - W_base is replaced by its best rank-r
approximation (Eckart-Young). No training is involved. It answers one question: how many directions
does the change learned by full fine-tuning need before its answers degrade?

A condition is ``<rank|full>:<base|ft>``. The second part says where all other tensors (embedding,
norms, biases) come from. LoRA leaves them at ``base``, so ``full:base`` is the control that
separates "the rank was cut" from "the embedding and norm changes were dropped".

Good answers at rank r show that r directions are enough to express this change. Bad answers do not
show that LoRA trained at rank r would fail: LoRA can find a different change within its rank.

Usage:
    python -m ktide.train.svd_truncate --base <dir> --ft <dir> --out <dir> \
        --conditions full:base 256:base 64:base 16:base
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

WEIGHTS = "model.safetensors"
LINEAR = re.compile(r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight$")
ENERGY_RANKS = (1, 4, 16, 64, 128, 256, 512, 1024)


def parse_condition(text: str) -> tuple[int | None, str]:
    rank, _, rest = text.partition(":")
    if rest not in ("base", "ft") or not (rank == "full" or (rank.isdigit() and int(rank) > 0)):
        raise SystemExit(f"bad condition {text!r}: use <rank|full>:<base|ft>")
    return (None if rank == "full" else int(rank)), rest


def condition_name(rank: int | None, rest: str) -> str:
    return f"{'full' if rank is None else f'r{rank}'}_{rest}"


def rounding_energy(w: torch.Tensor) -> float:
    """Expected squared Frobenius norm of the error from storing ``w`` in FP16 (ulp^2 / 12)."""
    exponent = torch.floor(torch.log2(w.abs().clamp_min(2.0**-14)))
    return float((torch.exp2(exponent - 10).double() ** 2 / 12).sum())


def spectrum_row(name: str, base: torch.Tensor, ft: torch.Tensor, s: torch.Tensor) -> dict:
    energy = s.double() ** 2
    total = float(energy.sum())
    row = {
        "tensor": name,
        "shape": list(ft.shape),
        "max_rank": len(s),
        "delta_norm": total**0.5,
        "relative_norm": total**0.5 / float(base.double().norm()),
        "fp16_rounding_share": rounding_energy(ft) / total if total else None,
    }
    if total:
        share = energy / total
        cumulative = torch.cumsum(share, 0)
        row["stable_rank"] = total / float(energy[0])
        row["energy"] = {str(r): float(cumulative[min(r, len(s)) - 1]) for r in ENERGY_RANKS}
        # Clamp: accumulated rounding can leave the last value a hair below the threshold.
        row["rank_90"] = min(int((cumulative < 0.90).sum()) + 1, len(s))
        row["rank_99"] = min(int((cumulative < 0.99).sum()) + 1, len(s))
    return row


def truncate(base_dir: Path, ft_dir: Path, out: Path, conditions: list[str], device: str) -> dict:
    parsed = [parse_condition(c) for c in conditions]
    names = [condition_name(*p) for p in parsed]
    if len(set(names)) != len(names):
        raise SystemExit("duplicate conditions")
    for name in names:
        if (out / name).exists():
            raise SystemExit(f"{out / name} exists; refusing to overwrite")
    base, ft = load_file(base_dir / WEIGHTS), load_file(ft_dir / WEIGHTS)
    if base.keys() != ft.keys():
        raise SystemExit(f"tensor names differ: {sorted(base.keys() ^ ft.keys())[:5]}")
    states: list[dict] = [{} for _ in parsed]
    rows, other_delta, other_norm = [], 0.0, 0.0
    for key, t_ft in ft.items():
        if base[key].shape != t_ft.shape:
            raise SystemExit(f"shape mismatch at {key}")
        fb, ff = base[key].to(device).float(), t_ft.to(device).float()
        if not LINEAR.search(key):
            other_delta += float(((ff - fb).double() ** 2).sum())
            other_norm += float((fb.double() ** 2).sum())
            for (_, rest), state in zip(parsed, states, strict=True):
                state[key] = (fb.to(t_ft.dtype) if rest == "base" else t_ft).cpu().contiguous()
            continue
        u, s, vh = torch.linalg.svd(ff - fb, full_matrices=False)
        rows.append(spectrum_row(key, fb, ff, s))
        for (rank, _), state in zip(parsed, states, strict=True):
            if rank is None or rank >= len(s):
                state[key] = t_ft.contiguous()  # untouched: no SVD round-off in the control
            else:
                low = (u[:, :rank] * s[:rank]) @ vh[:rank]
                state[key] = (fb + low).to(t_ft.dtype).cpu().contiguous()
    if not rows:
        raise SystemExit("no linear layers matched")
    for name, state in zip(names, states, strict=True):
        (out / name).mkdir(parents=True)
        for p in sorted(ft_dir.iterdir()):
            if p.is_file() and p.name != WEIGHTS:
                shutil.copyfile(p, out / name / p.name)
        save_file(state, out / name / WEIGHTS, metadata={"format": "pt"})
    report = {
        "conditions": names,
        "linear_tensors": len(rows),
        "other_tensors": len(ft) - len(rows),
        "other_relative_norm": (other_delta / other_norm) ** 0.5 if other_norm else None,
        "spectrum": rows,
    }
    (out / "spectrum.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--ft", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    report = truncate(args.base, args.ft, args.out, args.conditions, args.device)
    print({k: v for k, v in report.items() if k != "spectrum"})


if __name__ == "__main__":
    main()
