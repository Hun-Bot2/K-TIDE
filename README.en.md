# K-TIDE (English summary)

Korean Terminology-aware Instruction Tuning with Domain Enrichment.

A supervised fine-tuning project on `Qwen/Qwen2.5-1.5B-Instruct`: the model answers Korean NLP/ML concept questions in at most 40 words (eojeol), keeps technical terms in English, and is decoded greedily with the base model's unchanged generation config. K-TIDE names the data construction and fine-tuning method, not an architecture. One person, one A40-class GPU at a time.

Links: [model](https://huggingface.co/HunBot/K-TIDE-Qwen2.5-1.5B) · [data and run records](https://huggingface.co/datasets/HunBot/K-TIDE-Dataset) · [slides (33, English)](https://www.figma.com/deck/rgzsm3NWy7gC0TmhBASJ20) · [Korean README](README.md) · [document map](docs/README.md)

This repository holds code and aggregate numbers only. Questions, reference answers and model outputs are not published here.

## Final model: K-TIDE Soup (2026-12-18)

A uniform weight average of three full fine-tunes that share one answer format (K-RF, K-PA@8, K-CFT@1).

| Result | Value |
|---|---|
| Dev3 sealed, 1,334 held-out questions, LLM grader | 480 fully correct (36.0%). The base model was not graded on this set |
| Soup vs. best single model (K-PA@8), Dev3 dev 1,330 | main grader 411 vs. 354 (166/109, sign test p = 0.0007); second grader 380 vs. 354 (147/121, p = 0.13) |
| Grader calibration (1,065 manual grades) | 82.7% agreement on the 0/1/2 scale, 88.9% on fully correct vs. not; stricter than the manual grader |

- The sealed half was used only for final decisions. Dev and sealed share the same 249 concepts, so the set measures new questions on known concepts, not unseen concepts.
- A later candidate trained on targeted new questions (K-ETA) scored 492 vs. 480 on sealed (p = 0.54), below the adoption rule fixed in advance (p < 0.05), and its true-statement items fell from 57% to 38%. The Soup was kept.

## Earlier model A0 vs. base (2026-12-12)

Full fine-tuning on 9,153 rows with task-metric checkpoint selection. Fully correct answers, Claude reference judge:

| Set | n | Base | A0 |
|---|---:|---:|---:|
| Dev (used for checkpoint selection, optimistic) | 156 | 4 | 99 |
| Gold QA (held out at the time) | 120 | 10 | 60 |
| test_unseen | 50 | 2 | 28 |

Format: 40-word compliance 88.3% → 100%; answers cut at the token limit 42 → 0.

## After submission: full fine-tuning vs. rank-256 LoRA (2026-12-19)

| | K-PA@8 (full FT) | K-LoRA256 | K-TIDE Soup |
|---|---|---|---|
| Training | 1 run, 8 epochs, BF16, lr 3e-5 + cooldown | 1 run, 8 epochs, FP16, lr 1e-4 cosine, rank 256 all linear layers | 3 full-FT runs + weight average |
| A40 train_runtime | 11,462 s (includes 1,178 s in-training evaluation) | 9,402 s | 19,346 s (includes in-training evaluation) |
| GPU memory | peak not logged; gradients + Adam alone 18.5 GB (computed) | 15,000 MiB cap, measured peak 10.7 GB | – |
| Dev3 dev fully correct | 354 | 391 | 411 |

- LoRA vs. same-data full FT: 157/120, p = 0.030.
- LoRA vs. Soup: −1.5 points (126/146, p = 0.25; 95% CI about −3.9 to +0.9 points). Not shown different; equivalence was not tested.
- Not a method-only comparison: learning-rate schedule and precision also differed. One grader, one seed, one dev set; only the final LoRA checkpoint was scored.
- At rank 16 on 906 rows the opposite held (full FT 24 vs. LoRA 6 of 156, p = 0.001). Which factor changed the result was not isolated.

## Inference-time experiments (2026-12-19, not adopted)

On the 102 calculation items of Dev3 dev (Soup: 13 fully correct):

- **Calculator tool calling** (the Soup fine-tuned 1 more epoch on calculator-call rows): 7 fully correct (1/7 vs. Soup, p = 0.070). It called the calculator on 101 of 102 items, but in 63 the final number differed from the returned value; those got 0 right, vs. 7 of 33 when the value was used (Fisher p = 0.0004, observational).
- **MBR selection** over 5 samples by character 3-gram agreement: 15 fully correct (7/5, p = 0.77). In 51 items, at most 2 of the 5 samples agreed on the final number.

## What we learned

1. Select checkpoints by a task metric validated against the grader, not by validation loss.
2. Averaging weights works when models share the starting point and answer format.
3. A reason-first recipe raised calculation on a 20-item set from 0 to 9; the format effect alone was not isolated.
4. Report p ≥ 0.05 as "not shown different", report every grader, and keep observation separate from causal explanation.

## Engineering highlights

- **Decoding bug found and fixed (ADR-0001):** `save_pretrained` rewrote `generation_config.json`, which silently switched the evaluator from greedy to sampling. Final models copy the base file byte for byte.
- Assistant-only loss masking with chat-template prefix checks (`src/ktide/train/data.py`).
- Adaptive training: proxy-based early stopping, successive halving and LR cooldown (`src/ktide/train/adaptive.py`).
- Paired evaluation with sign tests and paired bootstrap; item-level predictions and grades archived for audit.
- Weight averaging with compatibility checks (`src/ktide/train/merge.py`); 184 unit tests.

## Usage

```bash
uv sync
uv run pytest -q
```

Generation and grading scripts depend on an evaluation notebook and data that are not public; see the Korean README.
