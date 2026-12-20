---
title: K-TIDE
emoji: 🌊
colorFrom: blue
colorTo: gray
models:
- Qwen/Qwen2.5-1.5B-Instruct
- HunBot/K-TIDE-Qwen2.5-1.5B
datasets:
- HunBot/K-TIDE-Dataset
short_description: Compare Qwen and K-TIDE Soup on Korean NLP and ML questions
sdk: gradio
sdk_version: 6.9.0
python_version: '3.12'
app_file: app.py
---

# K-TIDE · Compare Korean answers

Choose a preset or enter a Korean NLP or ML question. Both models receive the same user message and chat template. Outputs use greedy decoding with a limit of 128 new tokens. Presets may be cached. ZeroGPU availability and queues affect response time.

The live comparison shows **base Qwen vs. K-TIDE Soup**. The recorded Dev3 results compare **K-PA vs. Soup**. Base Qwen has no Dev3 score. The app does not grade your question.

[Model and usage](https://huggingface.co/HunBot/K-TIDE-Qwen2.5-1.5B) · [Evaluation records](https://huggingface.co/datasets/HunBot/K-TIDE-Dataset) · [Source](https://github.com/Hun-Bot2/K-TIDE)

For maintainers, keep the pinned Hub revisions, archive checksum and matching benchmark rows together in `release.json`. An empty rows list displays a pending evaluation.
