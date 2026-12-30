# K-TIDE

[Model](https://huggingface.co/HunBot/K-TIDE-Qwen2.5-1.5B) · [Run records](https://huggingface.co/datasets/HunBot/K-TIDE-Dataset)

**K-TIDE Soup scored 36.0%** on Dev3 sealed (480/1,334 fully correct, Claude). It combines three Qwen2.5-1.5B-Instruct checkpoints for Korean NLP/ML answers of **40어절 이하**.

On the 1,330 Dev3 dev questions, base Qwen and Soup were graded the same way:

| Fully correct | Base Qwen | K-TIDE Soup | Gain, 95% interval |
|---|---:|---:|---:|
| Claude | 56 (4.2%) | **411 (30.9%)** | +26.7 points [+24.0, +29.4] |
| Codex | 61 (4.6%) | **380 (28.6%)** | +24.0 points [+21.3, +26.7] |

Soup still misses about two thirds of the questions. The next target is 80–90% on NLP questions from any source, without documents. [Latest experiments](#what-comes-after-soup) describe the progress so far.

![Guide to K-TIDE model checkpoints and evaluation sets](docs/assets/glossary.svg)

## Did averaging beat the strongest individual checkpoint?

On Dev3 dev, both graders ranked Soup above K-PA. Claude counted **57 more correct answers**, Codex **26 more**. Only Claude’s difference reached statistical significance.

![Soup vs K-PA@8 on Dev3 dev. Claude scored 411 vs 354, p = 0.0007. Codex scored 380 vs 354, p = 0.13. Soup scored 480 of 1,334 on sealed.](docs/assets/judges.svg)

Dev3 dev and sealed ask different questions about the same 249 concepts. The sealed score measures how well Soup handles new questions on familiar topics.

## Would more question phrasings help?

K-RF missed questions about facts already in its training data. Since **62.3% of distinct answers** had only one question, I varied the wording while keeping the answers fixed.

![Before augmentation, 62.3% of distinct knowledge answers had one question. Adding 11,515 paraphrases gave a pool of 23,473 pairs and 23,216 training rows.](docs/assets/question-coverage.svg)

K-PA beat K-RF on Dev3 dev by **5.2 percentage points under Claude** and **6.2 under Codex**, but lost six correct answers each on Basic and Challenge. That trade-off made K-RF worth keeping as a [merge candidate](docs/experiment-notes.md#dec-18--k-tide-soup--weight-average).

## Why combine three checkpoints?

**K-PA and K-CFT solved different questions.** Of the Dev2 questions only one of them solved, K-PA solved 67 and K-CFT solved 46. I averaged their weights to test whether one model could retain both strengths.

**K-RF was stronger on calculations.** Across Basic, Challenge, Gold QA and Dev, it solved 17 of 42, compared with 13 for K-PA and 16 for K-CFT. Adding K-RF to the average raised the calculation score from **17 to 20**.

![Three full fine-tunes and their equal-weight merge. Adding K-RF to the two-model average raised the combined score from 299 to 310 of 496 and reduced Dev2 from 222 to 221 of 384.](docs/assets/merge-runs.svg)

I chose the three-model average for its **11 extra correct answers across four sets** at a cost of one answer on Dev2, which also guided checkpoint selection.

## Why keep Soup after training on its mistakes?

K-ETA targeted weaknesses identified on Dev3 dev. I required a significant gain on separate questions before replacing Soup. The gain shrank from **70 to 12** on sealed (p = 0.54), so I kept Soup.

![Targeted training improved the development count by 70 but gained only 12 on sealed questions, p = 0.54.](docs/assets/selection.svg)

## Could one adapter cut training time?

K-LoRA256 used **2.8 fewer A40 hours**. Its score was **1.5 percentage points lower under Claude** (391 vs 411, p = 0.25) and **0.5 lower under Codex** (373 vs 380, p = 0.71). Neither grader showed a difference. That does not prove the two are equal, because equivalence was not tested.

LoRA did not simply compress the full fine-tune. Keeping only the 256 largest directions of K-PA's weight change cost **8.7 / 8.3 points** (Claude / Codex) against the same model without the cut. [Code](src/ktide/train/svd_truncate.py)

The hours are `train_runtime` sums. Soup's include in-training evaluation (K-PA 1,178 s, K-CFT 418 s; K-RF unknown), and the two recipes also differ in precision and learning-rate schedule, so the saving is approximate.

![Dev3 dev graded by Claude. Soup scored 411/1,330 (30.9%) in 5.4 A40 hours. Rank-256 LoRA scored 391/1,330 (29.4%) in 2.6 hours. Equivalence was not tested.](docs/assets/efficiency.svg)

**Remaining weakness** — Soup answered just 13 of 102 [calculation questions](docs/assets/calculation.svg) correctly under greedy decoding (Claude, Dev3 dev).

## What comes after Soup?

These experiments use separate models that are not released. Soup remains the published model.

**More ways to ask beat more repetition.** I held training steps and reads per fact equal, and changed only how many different questions covered each fact.

![Three LoRA runs of about 50 minutes. With 4, 8 and 16 questions per fact, full credit on 500 trained questions was 99.6, 85.0 and 51.0% under Claude, and on 1,200 new questions 19.1, 24.3 and 34.2%. Codex gave 99.6, 84.6, 49.2 and 18.3, 24.3, 34.0%.](docs/assets/variety.svg)

Over two seeds, 16 questions beat 4 by **15.2 / 14.5 points** on new questions and by **10.4 / 9.6** on 280 separately written Dev3 questions. The 16-question run had learned only half of its own training questions, so the next experiment trains it longer.

**Documents alone did not help Soup.** With three retrieved notes, base Qwen rose from 3.6 to 23.9% under Claude and from 3.9 to 22.7% under Codex. Soup showed no difference (32.4 to 32.7%, 29.9 to 31.1%). These 1,228 questions exclude calculations.

**What the model knows is unstable.** Two runs that differ only in seed disagreed on 31% of new questions.

[All 28 experiments (Korean)](docs/progress/experiments_2026-12.md) · [Paper survey (Korean)](docs/research/literature_2026-12.md)

## How far can the grades be trusted?

Claude and Codex are both reported wherever both graded. I also graded 36 answers from base Qwen and A0 myself with the model names hidden. My full-credit decision matched Claude on 33 and Gemini on 33. I am the model's developer and the only human grader.

## Korean QA examples

![Eight evaluation sets with newly written Korean questions and answers.](docs/assets/qa-examples.svg)

[Evaluation review (Korean)](after_submission/portfolio_review_2026-12-20.md) · [Training details](docs/experiment-notes.md) · [Weight averaging](src/ktide/train/merge.py) · [Reproduction guide](docs/reproduction.md)
