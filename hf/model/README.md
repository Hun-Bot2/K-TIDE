---
license: apache-2.0
language:
- ko
- en
base_model: Qwen/Qwen2.5-1.5B-Instruct
pipeline_tag: text-generation
library_name: transformers
tags:
- korean
- nlp
- small-language-model
- full-fine-tuning
- model-soup
- weight-averaging
- terminology-preservation
---

# K-TIDE Soup · Korean NLP and ML question answering

[Compare with Qwen in the Space](https://huggingface.co/spaces/HunBot/K-TIDE) · [Training and evaluation records](https://huggingface.co/datasets/HunBot/K-TIDE-Dataset) · [Code](https://github.com/Hun-Bot2/K-TIDE)

K-TIDE Soup is a **1.5B** weight average of three full fine-tunes of [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). It targets short Korean explanations (40어절 이하) with English technical terms. It can exceed the target or make factual errors, especially in calculations.

**Claude gave full credit on 480 of 1,334 Dev3 sealed questions (36.0%).** The questions cover familiar concepts in new wording. Base Qwen was not scored on this split. The comparison with the base model uses the 1,330 Dev3 dev questions:

| Fully correct | Base Qwen | K-TIDE Soup | Gain, 95% interval |
|---|---:|---:|---:|
| Claude | 56 (4.2%) | **411 (30.9%)** | +26.7 points [+24.0, +29.4] |
| Codex | 61 (4.6%) | **380 (28.6%)** | +24.0 points [+21.3, +26.7] |

Soup still misses about two thirds of these questions, so check its answers before you rely on them.

## Run locally

The release is a **3.1 GB ZIP** containing the full model, tokenizer and configuration. Download and extract it before calling Transformers. No adapter or separate base weights are needed.

```bash
python -m pip install torch "transformers==4.57.1" "huggingface_hub>=0.34,<1"
```

```python
import tempfile
import zipfile
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

archive = hf_hub_download("HunBot/K-TIDE-Qwen2.5-1.5B", "qwen25_sft_model.zip")

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(archive) as bundle:
    bundle.extractall(folder)
    config, = Path(folder).rglob("config.json")
    tokenizer = AutoTokenizer.from_pretrained(config.parent)
    model = AutoModelForCausalLM.from_pretrained(
        config.parent, dtype=dtype, use_safetensors=True
    ).eval().to(device)

question = "학습 중 Dropout은 어떤 역할을 하나요?"
inputs = tokenizer.apply_chat_template(
    [{"role": "user", "content": question}],
    add_generation_prompt=True, return_tensors="pt", return_dict=True,
).to(device)
with torch.inference_mode():
    result = model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=128)
print(tokenizer.decode(result[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

The prompt follows the Space's user-only format. The historical evaluation used its own prompt and grading setup. The token cap does not enforce the Korean length target.

## What changed with more question phrasings?

K-RF missed facts present in training. For 62.3% of distinct knowledge answers, there was only one question. I added 11,515 question variants while preserving the answers. K-PA started from Qwen and K-CFT continued from K-RF on the same expanded pool.

K-PA exceeded K-RF by **5.2 percentage points under Claude** and **6.2 under Codex** on Dev3 dev. It also lost six correct answers each on Basic and Challenge. K-PA trained longer and used different checkpoint selection data, so the gains cannot be attributed to wording alone.

## Why average the weights?

On Dev2, K-PA solved 67 questions that K-CFT missed and K-CFT solved 46 that K-PA missed. K-RF was stronger on calculations. Adding it to the two-model average raised the calculation count from 17 to 20 out of 42 across Basic, Challenge, Gold QA and Dev. The resulting model runs in a single forward pass per generated token.

![K-RF, K-PA and K-CFT contribute equally. The three-model average gained 11 answers across four sets and lost one on Dev2.](assets/merge-runs.png)

## Evaluation

Dev3 dev and sealed use different questions about the same 249 concepts. Claude and Codex helped author questions. Scores are LLM judgments against references, with full credit defined as 2 on a 0–2 scale. Dev2 informed checkpoint selection. Its earlier blinded Claude grades do not constitute independent human validation.

![On Dev3 dev, Soup vs K-PA scored 411 vs 354 under Claude and 380 vs 354 under Codex.](assets/judges.png)

Both graders ranked Soup above its three ingredients. Only Claude’s comparison with K-PA reached the 0.05 threshold in a two-sided paired sign test. These tests measure differences across questions for fixed checkpoints. They do not measure variation across training seeds.

### Why retain Soup?

K-ETA targeted weaknesses found on Dev3 dev. Its improvement fell from 70 additional full-credit answers on dev to 12 on sealed. This missed the preset selection criterion. Other exploratory averages scored higher than Soup on dev but lack a verified sealed comparison.

![Claude scored Soup 480 and K-ETA 492 on sealed questions, p = 0.54.](assets/selection.png)

### Training cost

One K-LoRA256 run took 2.8 fewer A40 hours. Its full-credit rate was 1.5 percentage points lower under Claude (391 vs 411, p = 0.25) and 0.5 lower under Codex (373 vs 380, p = 0.71). Neither grader showed a difference, but equivalence was not tested. These runs differed in precision, schedule and evaluation overhead.

![Soup scored 30.9% in 5.4 A40 hours and LoRA scored 29.4% in 2.6 hours on Dev3 dev.](assets/efficiency.png)

## Intended use and limits

- Use for short Korean NLP and ML questions. Verify technical claims before relying on them.
- On the 102 calculation questions in Dev3 dev, Claude gave Soup full credit on just 13 with greedy decoding.
- Adding retrieved documents did not help Soup. With three retrieved notes, its full-credit rate on 1,228 non-calculation Dev3 dev questions went from 32.4 to 32.7% (Claude) and from 29.9 to 31.1% (Codex), which is no clear difference. Base Qwen rose from 3.6 to 23.9% and from 3.9 to 22.7%. For retrieval, compare both models on your own documents first.
- The model retains Qwen's tokenizer and chat template. The checkpoint is unquantized. Its Apache-2.0 license is separate from the [dataset restrictions](https://huggingface.co/datasets/HunBot/K-TIDE-Dataset#use-and-license).

[Training notes](https://github.com/Hun-Bot2/K-TIDE/blob/main/docs/experiment-notes.md) · [Weight averaging code](https://github.com/Hun-Bot2/K-TIDE/blob/main/src/ktide/train/merge.py) · [Grader icons by LobeHub, MIT](https://huggingface.co/HunBot/K-TIDE-Qwen2.5-1.5B/blob/main/assets/LICENSE-lobe-icons.txt)
