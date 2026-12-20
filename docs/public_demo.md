# Public LoRA smoke test

This example exercises scoring, chat-template masking, adapter training, inference and reload. It uses fresh Qwen2.5-1.5B-Instruct weights and generates Korean true/false comparisons from integers 1–30. A fixed shuffle splits 80 unordered pairs into 64 training and 16 evaluation pairs. Each appears in both directions. No course data, private notebook, external dataset, judge or tracking account is required.

This is an engineering check. The tiny set cannot establish model quality, transfer, or an effect of correction supervision. It does not recreate Soup.

## 1. CPU checks

From the repository root with Python 3.12 and uv:

```bash
uv sync --locked --group train
uv run --no-sync python -m ktide.public_demo check
uv run --no-sync pytest -q tests/test_public_demo.py
uv run --no-sync python -m ktide.public_demo preflight
```

The first command installs dependencies. The constant false fixture must score 16/32. Preflight loads only the pinned public tokenizer (first use needs network). It checks answer boundaries and counts hypothetical proof tokens on 128 training rows. The proof allocation is a diagnostic only. Training below uses verdicts and the end token only.

## 2. On a dedicated CUDA Pod

Use a persistent mounted directory for RUN_ROOT. After setup, run in tmux. Each output directory must be new. Budget 20 minutes for training including weight download and 10 for reload, separate from setup. These are timeout limits, not observed runtimes.

```bash
set -eu
RUN_ROOT=/workspace/ktide-public
mkdir -p "$RUN_ROOT"
RUN=$(mktemp -d "$RUN_ROOT/demo.XXXXXX")
echo "$RUN"
timeout 20m uv run --no-sync python -m ktide.public_demo train --out "$RUN/train"
timeout 10m uv run --no-sync python -m ktide.public_demo infer --adapter "$RUN/train/lora" --out "$RUN/reload"
uv run --no-sync python -m ktide.public_demo score "$RUN/reload/adapter.json"
cmp "$RUN/train/adapter.json" "$RUN/reload/adapter.json"
```

Training first evaluates the base model. It then runs one epoch with rank 8 LoRA on Q and V projections, alpha 16, AdamW at 1e-4, batch size 4 and seed 42. Expect 32 loss values. Generation is greedy with an eight-token cap. Exact scoring trims surrounding whitespace and counts any non-label response as incorrect. Duplicate, missing or unexpected IDs fail scoring.

Inspect config.json, training.json, metrics.json, base.json, adapter.json and lora/. A mismatch after reload needs investigation even if accuracy matches. Preserve failures. Never publish this fixture score as an experimental model result.
