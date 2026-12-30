"""SVD truncation of a weight change, checked on tiny random tensors."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file  # noqa: E402

from ktide.train.svd_truncate import WEIGHTS, truncate  # noqa: E402

Q = "model.layers.0.self_attn.q_proj.weight"
K = "model.layers.0.self_attn.k_proj.weight"
BIAS = "model.layers.0.self_attn.q_proj.bias"
EMB = "model.embed_tokens.weight"


@pytest.fixture
def models(tmp_path):
    g = torch.Generator().manual_seed(0)
    shapes = {Q: (24, 24), K: (6, 24), BIAS: (24,), EMB: (40, 24)}
    base = {k: torch.randn(s, generator=g) for k, s in shapes.items()}
    ft = {k: v + 0.1 * torch.randn(v.shape, generator=g) for k, v in base.items()}
    for name, state in (("base", base), ("ft", ft)):
        (tmp_path / name).mkdir()
        save_file(state, tmp_path / name / WEIGHTS)
    (tmp_path / "ft" / "generation_config.json").write_bytes(b'{"x": 1}\n')
    return tmp_path, base, ft


def run(tmp_path, *conditions):
    return truncate(tmp_path / "base", tmp_path / "ft", tmp_path / "out", list(conditions), "cpu")


def test_rank_limit_and_best_approximation(models):
    tmp_path, base, ft = models
    report = run(tmp_path, "4:base")
    out = load_file(tmp_path / "out" / "r4_base" / WEIGHTS)
    delta = out[Q] - base[Q]
    assert torch.linalg.matrix_rank(delta, atol=1e-4) == 4
    s = torch.linalg.svdvals(ft[Q] - base[Q])
    assert torch.allclose((ft[Q] - out[Q]).norm(), s[4:].norm(), rtol=1e-3)
    row = next(r for r in report["spectrum"] if r["tensor"] == Q)
    assert row["energy"]["4"] == pytest.approx(float((s[:4] ** 2).sum() / (s**2).sum()), rel=1e-3)
    assert row["energy"]["1024"] == pytest.approx(1.0)
    assert row["rank_90"] <= row["rank_99"] <= 24


def test_rank_at_layer_maximum_keeps_that_layer_exact(models):
    tmp_path, _, ft = models
    run(tmp_path, "6:base")
    out = load_file(tmp_path / "out" / "r6_base" / WEIGHTS)
    assert torch.equal(out[K], ft[K])  # k_proj has at most 6 directions here
    assert not torch.equal(out[Q], ft[Q])


def test_other_tensors_follow_the_condition(models):
    tmp_path, base, ft = models
    run(tmp_path, "full:base", "full:ft")
    a = load_file(tmp_path / "out" / "full_base" / WEIGHTS)
    b = load_file(tmp_path / "out" / "full_ft" / WEIGHTS)
    assert all(torch.equal(b[k], ft[k]) for k in ft)
    assert all(torch.equal(a[k], base[k]) for k in (BIAS, EMB))
    assert all(torch.equal(a[k], ft[k]) for k in (Q, K))
    copied = tmp_path / "out" / "full_base" / "generation_config.json"
    assert copied.read_bytes() == b'{"x": 1}\n'
    assert json.loads((tmp_path / "out" / "spectrum.json").read_text())["linear_tensors"] == 2


def test_refuses_overwrite_and_bad_conditions(models):
    tmp_path, *_ = models
    run(tmp_path, "2:base")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        run(tmp_path, "2:base")
    for bad in ("0:base", "4", "4:lora", "x:ft"):
        with pytest.raises(SystemExit, match="bad condition"):
            run(tmp_path, bad)
