---
pretty_name: K-TIDE Dataset
language:
- ko
- en
license: other
license_name: k-tide-restricted
configs:
- config_name: train_pool
  data_files:
  - split: train
    path: viewer/train_pool.jsonl
- config_name: dev3
  data_files:
  - split: dev
    path: viewer/dev3_dev.jsonl
  - split: sealed
    path: viewer/dev3_sealed.jsonl
task_categories:
- question-answering
- text-generation
size_categories:
- 10K<n<100K
tags:
- korean
- nlp
- instruction-tuning
- terminology-preservation
- evaluation
---

# K-TIDE · Korean NLP and ML QA records

[Model card](https://huggingface.co/HunBot/K-TIDE-Qwen2.5-1.5B) · [Try the Space](https://huggingface.co/spaces/HunBot/K-TIDE) · [Browse files](https://huggingface.co/datasets/HunBot/K-TIDE-Dataset/tree/main)

**Restricted use.** This archive supports auditing and reproducing K-TIDE. It includes lecture-derived material. Do not redistribute it or train unrelated models on it. See [Use and license](#use-and-license).

## Browse the data

The Dataset Viewer above shows two tables built from the archives:

| Config | Rows | Contents |
|---|---:|---|
| `train_pool` | 23,473 | The K-PA/K-CFT training pool: Korean question, reference answer, concept, question type and `basis` (how the row was made; `paraphrase_v2_0` marks the 11,515 added phrasings). Each run trained on 23,216 of these rows after validation and related-row exclusions. |
| `dev3` | 1,330 dev + 1,334 sealed | Dev3 questions with reference answers, key points, concept, type, writer (Claude or Codex) and character-trigram Dice similarity to training data and earlier evaluation sets. |

```python
from datasets import load_dataset
pool = load_dataset("HunBot/K-TIDE-Dataset", "train_pool", split="train")
dev3 = load_dataset("HunBot/K-TIDE-Dataset", "dev3")
```

## Find the right artifact

The repository contains ZIP archives for different experiments. Each has its own files and schema. Start with the smallest artifact relevant to your question.

| Purpose | File or folder |
|---|---|
| Inspect the v2.0 training plan and QA sources | [Training bundle](https://huggingface.co/datasets/HunBot/K-TIDE-Dataset/blob/main/bundles/ktide_bundle_v20.zip) |
| Audit Dev2, Dev3 and targeted practice | [Evaluation records](https://huggingface.co/datasets/HunBot/K-TIDE-Dataset/blob/main/results/v20/ktide_evalsets_dev2_dev3_errnote_20261218.zip) |
| Check run settings and checkpoints | [v2.0 records](https://huggingface.co/datasets/HunBot/K-TIDE-Dataset/blob/main/results/v20/ktide_v20_records_20261218.zip) |
| Inspect the extra training examples for K-ETA | [Targeted training bundle](https://huggingface.co/datasets/HunBot/K-TIDE-Dataset/blob/main/bundles/ktide_bundle_v20_errnote.zip) |

The other files are ZIP archives with their own schemas. Download one with `hf_hub_download` and open it with `zipfile`.

List the files without downloading model weights or extracting the archives.

```python
from huggingface_hub import HfApi

files = HfApi().list_repo_files("HunBot/K-TIDE-Dataset", repo_type="dataset")
print(*[f for f in files if f.startswith(("bundles/ktide_bundle_v20", "results/v20/"))], sep="\n")
```

## Training pool and provenance

K-RF used a pool of 11,958 QA pairs. After excluding calculation and example-question subsets for the wording audit, 4,136 of 6,644 distinct answer strings had one distinct question. The aim was to vary how a fact was asked while preserving the answer and its English technical terms.

![11,958 original pairs plus 11,515 paraphrases gave a pool of 23,473. After validation exclusions, K-PA and K-CFT each trained on 23,216 rows.](assets/question-coverage.png)

- Claude and Codex generated 11,839 candidate questions. Review removed 4, normalized duplicate checks removed 48 and evaluation overlap screening removed 272.
- The overlap screen used character trigram Dice similarity of at least 0.6. It cannot rule out semantically equivalent questions.
- All 11,515 retained variants preserved the source group's answer string. This check does not establish that every new question fits the answer.
- K-PA and K-CFT excluded 45 validation rows and 212 related rows. The pool size differs from the number of rows used for training.

### Training fields

The training bundle contains multiple source files. Check the plan for the sources used by each run. Fields vary by source.

| Field | Meaning |
|---|---|
| `qa_id` | Row identifier |
| `concept_id`, `concepts` | Main concept and associated concepts |
| `question_ko` | Korean question |
| `answer_preserved_ko` | Korean reference answer retaining technical terms in English |
| `source_qa_id` or `source_qa_ids` | Source row links where provided |
| `basis`, `generator` | Construction method and generator metadata where present |

## Evaluation sets

| Set | Questions | Role |
|---|---:|---|
| Dev | 156 | Repeated checkpoint selection |
| Gold QA | 120 | Manually checked questions and references |
| Basic | 120 | Core definitions and mechanisms |
| Challenge | 100 | Comparisons, calculations and reasoning |
| Dev2 | 384 | Candidate selection and blinded Claude comparison |
| Dev3 dev | 1,330 | Model comparison and error analysis |
| Dev3 sealed | 1,334 | Final comparison on different questions about the same concepts |

**Grading.** Full credit means 2 on a 0–2 scale. Human review of the Gold QA references is distinct from grading generated answers. The earlier Dev2 comparison used blinded Claude grading. Agreement with those scores measures agreement between grading procedures. Dev3 used LLM graders. Coverage varies by model and split.

The model developer also graded 36 Gold QA answers from base Qwen and A0 with the model names hidden. The full-credit decision matched Claude on 33 and Gemini on 33. There was no second human grader.

**Base model.** Base Qwen was later graded on Dev3 dev. Claude gave it full credit on 56 of 1,330 questions and Soup 411. Codex gave 61 and 380. These grades were made after the archives here and are not included in them.

**Interpretation.** Dev2 informed checkpoint selection. Dev3 dev informed targeted training for K-ETA. Dev3 sealed was reserved for final decisions, including Soup vs. K-ETA. Both Dev3 splits cover the same 249 concepts. Public availability also limits future use as an untouched test set.

## Checkpoint map

- **K-RF** — `results/format_v1_8_R/`, reasoning before the conclusion.
- **K-PA@8** — `results/v20_A/`, full tuning from Qwen on the expanded pool.
- **K-CFT@1** — `results/v20_B/`, continued tuning from K-RF on the same pool.
- **K-TIDE Soup** — the equal-weight average of these checkpoints, available in the [model repository](https://huggingface.co/HunBot/K-TIDE-Qwen2.5-1.5B).

The K-ETA and Soup + K-ETA weights were lost when the training pod stopped. Their recorded answers and grades remain. The [public synthetic example](https://github.com/Hun-Bot2/K-TIDE/blob/main/docs/public_demo.md) exercises the training pipeline without reproducing historical scores.

## Use and license

The dataset is restricted to reproduction and audit of K-TIDE. Public access does not grant redistribution rights or permission to train other models. The separate model license does not extend to these records. LLM-generated content and grades can contain errors.
