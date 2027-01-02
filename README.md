# K-TIDE

[Model](https://huggingface.co/HunBot/K-TIDE-Qwen2.5-1.5B) · [Run records](https://huggingface.co/datasets/HunBot/K-TIDE-Dataset)

**K-TIDE Soup scored 30.9% (Claude) and 28.6% (Codex)** in full-credit answers on the 1,330 Dev3 dev questions (all 249 concepts were seen in training). It combines three Qwen2.5-1.5B-Instruct checkpoints for Korean NLP/ML answers of **40어절 이하**.

*(On Dev3 sealed — 1,334 questions on the same 249 concepts — Soup scored **480/1,334 = 36.0%** under Claude only. It is **not** used as the headline score because it was unsealed twice on Dec 18, was graded by Claude only, and has no Base/A0/K-LoRA256 scores.)*

The table below shows the **percentage of fully correct answers (score = 2 out of 0/1/2)** under two separate automated judges, **Claude** and **Codex**:

| Model | All 1,330 (Claude) | All 1,330 (Codex) | Non-calc 1,228 (Claude) | Non-calc 1,228 (Codex) | Calc only 102 (Claude) | Calc only 102 (Codex) |
|---|---:|---:|---:|---:|---:|---:|
| Base Qwen2.5-1.5B-Instruct | 4.2% (56/1,330) | 4.6% (61/1,330) | 3.6% (44/1,228) | 3.9% (48/1,228) | 11.8% (12/102) | 12.7% (13/102) |
| Base Qwen2.5-7B-Instruct *(zero-shot ref)* | 12.4% (165/1,330) | 13.8% (184/1,330) | 12.0% (147/1,228) | 13.4% (165/1,228) | 17.6% (18/102) | 18.6% (19/102) |
| K-LoRA256 *(post-submission)* | 29.4% (391/1,330) | 28.0% (373/1,330) | 30.9% (380/1,228) | 29.3% (360/1,228) | 10.8% (11/102) | 12.7% (13/102) |
| **K-TIDE Soup (released)** | **30.9% (411/1,330)** | **28.6% (380/1,330)** | **32.4% (398/1,228)** | **29.9% (367/1,228)** | **12.7% (13/102)** | **12.7% (13/102)** |

*(Superseded intermediate checkpoints `A0`, `K-RF`, and `K-PA@8` are omitted here; see the [audit report](docs/framework/audit_and_governance_report.md) for the full historical table.)*

- **How to read the columns:** Every percentage is out of 100% (`correct / total`). **Non-calc** excludes the 102 arithmetic questions, which are tracked separately as a known greedy-decoding limit of 1.5B models (note that Soup's 13/102 is essentially tied with untrained Base 1.5B's 12–13/102).
- **Gain vs. Base 1.5B:** On all 1,330 Dev3 dev questions, Soup gained **+26.7%p [+24.0, +29.4]** (Claude) and **+24.0%p [+21.3, +26.7]** (Codex) (249-concept cluster bootstrap). Because all 249 concepts were in training, this measures answering *new questions on familiar concepts*, not unseen-concept generalization.

Soup still misses about two thirds of the questions. The next target is 80–90% on non-calculation NLP questions from any source, without documents. See the [canonical evaluation framework](docs/framework/README.md) and [audit report](docs/framework/audit_and_governance_report.md) for the reorganized datasets, contamination audit, and pre-training requirements.

![Guide to K-TIDE model checkpoints and evaluation sets](docs/assets/glossary.svg)

## Did averaging beat the strongest individual checkpoint?

On Dev3 dev, both graders ranked Soup above K-PA. Claude counted **57 more correct answers**, Codex **26 more**. Only Claude’s difference reached statistical significance.

![Soup vs K-PA@8 on Dev3 dev. Claude scored 411 vs 354, p = 0.0007. Codex scored 380 vs 354, p = 0.13. Soup scored 480 of 1,334 on sealed.](docs/assets/judges.svg)

Dev3 dev and sealed ask different questions about the same 249 concepts (with 13 near-duplicate cross-split pairs at character 3-gram Dice ≥ 0.60). The sealed score measures how well Soup handled new questions on familiar topics before it was retired.

## Would more question phrasings help?

K-RF missed questions about facts already in its training data. Since **62.3% of distinct answers** had only one question, I varied the wording while keeping the answers fixed.

![Before augmentation, 62.3% of distinct knowledge answers had one question. Adding 11,515 paraphrases gave a pool of 23,473 pairs and 23,216 training rows.](docs/assets/question-coverage.svg)

K-PA beat K-RF on Dev3 dev by **5.2 percentage points under Claude** and **6.2 under Codex**, but lost six correct answers each on Basic and Challenge (legacy diagnostic sets with some train overlap; differences not statistically significant). That trade-off made K-RF worth keeping as a [merge candidate](docs/experiment-notes.md#dec-18--k-tide-soup--weight-average).

## Why combine three checkpoints?

**K-PA and K-CFT solved different questions.** Of the Dev2 questions only one of them solved, K-PA solved 67 and K-CFT solved 46. I averaged their weights to test whether one model could retain both strengths.

**K-RF was stronger on the legacy 42-item calculation slice.** Across Basic, Challenge, Gold QA and Dev (legacy sets, small sample, not tested for significance), it solved 17 of 42, compared with 13 for K-PA and 16 for K-CFT. Adding K-RF to the average raised that legacy slice from **17 to 20**. On the larger Dev3 dev calculation slice (102 items), however, Soup (**13/102** on both judges) shows no clear gain over untrained Base 1.5B (**12/102** Claude, **13/102** Codex).

![Three full fine-tunes and their equal-weight merge. Adding K-RF to the two-model average raised the combined score from 299 to 310 of 496 and reduced Dev2 from 222 to 221 of 384.](docs/assets/merge-runs.svg)

I chose the three-model average for its **11 extra correct answers across four sets** at a cost of one answer on Dev2, which also guided checkpoint selection.

## Why keep Soup after training on its mistakes?

K-ETA targeted weaknesses identified on Dev3 dev. I required a significant gain on separate questions before replacing Soup. The gain shrank from **70 to 12** on sealed (p = 0.54), so I kept Soup.

![Targeted training improved the development count by 70 but gained only 12 on sealed questions, p = 0.54.](docs/assets/selection.svg)

## Could one adapter cut training time?

K-LoRA256 used **about 2.8 fewer logged `train_runtime` A40 hours (upper bound)**. Its score on Dev3 dev (1,330 items) was **1.5 percentage points lower under Claude** (391 vs 411, [−3.9, +0.9], p = 0.25) and **0.5 lower under Codex** (373 vs 380, [−2.7, +1.7], p = 0.71). Neither grader showed a significant difference.

A formal **TOST equivalence check** (90% concept-cluster bootstrap CI at a ±3.0%p margin) passed under Codex (**[−2.38, +1.34]%p**) but **failed under Claude ([−3.52, +0.52]%p)**. Requiring dual-judge consensus, equivalence within ±3.0%p is **not established**.

LoRA did not simply compress the full fine-tune. Keeping only the 256 largest directions of K-PA's weight change cost **8.7 / 8.3 points** (Claude / Codex) against the same model without the cut. [Code](src/ktide/train/svd_truncate.py)

The hours are `train_runtime` sums. Soup's include in-training evaluation (K-PA 1,178 s, K-CFT 418 s; K-RF unknown), and the two recipes also differ in precision and learning-rate schedule, so the saving is approximate.

![Dev3 dev graded by Claude and Codex. Soup scored 411/1,330 (30.9%) in 5.4 A40 hours. Rank-256 LoRA scored 391/1,330 (29.4%) in 2.6 hours. TOST ±3.0%p passed under Codex but failed under Claude.](docs/assets/efficiency.svg)

**Remaining weakness** — Soup answered just **13 of 102** [calculation questions](docs/assets/calculation.svg) correctly under greedy decoding (both Claude and Codex, Dev3 dev).

## What comes after Soup?

These experiments use separate models that are not released. Soup remains the published model.

**More ways to ask beat more repetition.** I held training steps and reads per fact equal, and changed only how many different questions covered each fact.

![Three LoRA runs of about 50 minutes. With 4, 8 and 16 questions per fact, full credit on 500 trained questions was 99.6, 85.0 and 51.0% under Claude, and on 1,200 new questions 19.1, 24.3 and 34.2%. Codex gave 99.6, 84.6, 49.2 and 18.3, 24.3, 34.0%.](docs/assets/variety.svg)

Over two seeds, 16 questions beat 4 by **15.2 / 14.5 points** on new questions and by **10.4 / 9.6** on 280 separately written Dev3 questions.

**Training longer on 16 QAs/fact (E28) did not transfer to independently written questions.** Extending 16 QAs/fact from 2 reads to 4 and 8 reads raised full credit on the same-generator 1,200-item probe (33.7/32.1% → 42.0/41.0% → 46.2/43.2%), **but did not improve independently written Dev3 280** (36.8/35.0% → **40.7/37.9%** at 4 reads → 34.6/31.8% at 8 reads). Averaging the two 2-read LoRA seeds reached **40.7/38.2%** on Dev3 280 (no equivalence test against 4 reads). This revealed a **+14.5%p** same-generator inflation gap on the 1,200-item probe; overfitting to the teacher's phrasing style is a hypothesis awaiting E29 external-source testing.

**Documents alone did not help Soup.** With three retrieved notes, base Qwen rose from 3.6 to 23.9% under Claude and from 3.9 to 22.7% under Codex. Soup showed no difference (32.4 to 32.7%, 29.9 to 31.1%). These 1,228 questions exclude calculations.

**What the model knows is unstable.** Two runs that differ only in seed disagreed on 31% of new questions (Cohen's κ = 0.31).

**Data & evaluation reorganization (`ktide.framework`).** A full audit uncovered near-duplicate leakage in retired legacy suites (`eval_v1` 48–52% at Dice ≥ 0.60, `Basic 120` 15%), 94 exact duplicate QA rows and 33 conflicting-answer questions in historical `v2.0` training, and train-to-validation leakage in the 45-row historical validation split. All new training and evaluation use deduplicated, leak-audited splits and a strict blind dual-judge harness. See [framework guide](docs/framework/README.md) and [audit report](docs/framework/audit_and_governance_report.md).

[Experiment log E01–E28 (Korean)](docs/progress/experiments_2026-12.md) · [Paper survey (Korean)](docs/research/literature_2026-12.md)

## How far can the grades be trusted?

Claude and Codex are both reported wherever both graded. I also graded 36 answers from base Qwen and A0 myself with the model names hidden; my full-credit decision matched Claude on 33 and Gemini on 33. This is a very small single-rater audit by the model's developer (no inter-human κ), so automated scores should be read as relative comparisons rather than calibrated human ground truth.

## Korean QA examples

![Eight evaluation sets with newly written Korean questions and answers.](docs/assets/qa-examples.svg)

[Canonical framework](docs/framework/README.md) · [Audit report](docs/framework/audit_and_governance_report.md) · [Evaluation review (Korean)](after_submission/portfolio_review_2026-12-20.md) · [Training details](docs/experiment-notes.md) · [Weight averaging](src/ktide/train/merge.py) · [Reproduction guide](docs/reproduction.md)
