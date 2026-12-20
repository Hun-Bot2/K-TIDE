# K-TIDE experiment notes · December 2026

[Training pool growth](assets/journey.svg) · [Base vs. A0](assets/baseline.svg) · [Training comparisons](assets/training.svg) · [Weight averaging](assets/merge-runs.svg) · [Follow-up results](assets/follow-up.svg)

Batch 8 × 4 means eight examples per device and four gradient accumulation steps. Pool sizes include rows that may later be filtered or held out.

## Which changes improved short answers?

### Dec 10 · L1 / L4 · LoRA vs. F2 · Full tuning

Could longer adapter training close the gap on the same 906 QA pairs? 861 went into training.

- Qwen → LoRA rank 16, alpha 32 L1 LR 1e-4 × 3 epochs L4 LR 2e-4 × 10 epochs
- Qwen → F2 LR 2e-5 × 6 epochs • Batch 8 × 4 for all three. Both LR and duration varied.
- Dev 6 / 9 / 24 of 156

### Dec 10 · AUG · Question variants

Would new phrasings help at the same learning rate and epoch count as F2?

- 906 original + 2,103 augmented = 3,009 rows in the pool, 2,872 used for training.
- Qwen → full tuning • LR 2e-5 • Batch 8 × 4 • 6 epochs • More updates than F2
- Dev 24 → 53 of 156

### Dec 11 · A0 · Adaptive full tuning

Validation loss rose while answer quality still improved. I used Dev text overlap and key points.

- Qwen → 9,153 rows spanning more concepts and question types. I kept two of three LRs after epoch 2.
- LR 2e-5 / 3e-5 / 5e-5 • Batch 8 × 4 • Selected 3e-5 with a final LR cooldown at epoch 6
- Dev 99 of 156

### Dec 12 · B / C · Reasoning vs. restatement

Did reasoning practice beat adding the same number of restatements? Both fell below A0 (60).

- Qwen → full tuning on 9,153 + 2,525 rows per arm. B added reasoning, C rephrased existing content.
- LR 3e-5 • Batch 8 × 4 • Epoch 9 selected for both • Kept A0
- Gold 46 / 53 of 120

### Dec 14 · F / K · Answer order

A0 got 0 of 20 calculations right. I moved the calculation before the answer and added practice.

- 9,149 rewritten rows + 419 calculations + 49 QA variants. Both runs used full tuning and batch 8 × 4.
- F from Qwen LR 3e-5, epoch 6 • K from A0 LR 1e-5, epoch 1 shown
- Challenge 18 / 19 of 100

### Dec 14 · K-RF · Reasoning before the answer

Could reasoning examples help in this format? K-RF got 9 of 20 calculations right, F got 3.

- Qwen → full tuning on the F pool + 2,341 reasoning rows = 11,958 rows.
- LR 3e-5 • Batch 8 × 4 • Cooldown at epoch 5 • The A0 comparison also changes the data
- Challenge 26 of 100

Batch = examples per device × gradient accumulation steps. AUG scored 56 on a later Claude regrade.

## How I chose the final weights

### Dec 17 · K-PA@8 · Paraphrase augmentation

K-RF missed questions whose answers were present in training. I added 11,515 paraphrases to its 11,958-row pool to test whether it helped to ask about each fact in several ways. K-PA also trained for eight epochs versus five for K-RF and used Dev2 for checkpoint selection. To measure the contribution of wording alone, compare against repeated original questions at the same update budget.

- Qwen → full tuning • 23,473 rows in the pool, 23,216 used for training • Batch 8 × 4
- LR 3e-5 • 30 warmup steps • Selected epoch 8 after cooldown
- Dev2 212 of 384

### Dec 17 · K-CFT@1 · Continued tuning

Could a short update preserve K-RF’s format while adapting to the same paraphrases?

- K-RF → full tuning • Same 23,216 training rows as K-PA • Batch 8 × 4
- LR 1e-5 • 30 warmup steps • Selected epoch 1 of 3
- Dev2 191 of 384

### Dec 18 · K-TIDE Soup · Weight average

K-PA and K-CFT made different errors on Dev2 (67 vs. 46 unique successes in the pair). K-RF solved 17 of 42 calculations across Basic, Challenge, Gold QA and Dev, versus 13 and 16. I compared a two-way average against adding K-RF. The three-way merge scored 20/42 on calculations and 310/496 overall, versus 17/42 and 299/496. The calculations are included in the overall count. [Selection results](progress/v2_0_final.md#3-가중치-병합-12-18).

- K-RF × ⅓ + K-PA@8 × ⅓ + K-CFT@1 × ⅓ → one 1.5B model
- No new training rows, learning rate or batch. The three checkpoints contribute equally.
- Dev3 dev 411 of 1,330

### Dec 18 · K-ETA · Targeted practice

I targeted weak concepts from Dev3 dev. The gain on sealed questions was inconclusive (p = 0.54).

- Soup → full tuning on the v2.0 pool plus 1,418 new examples repeated twice.
- LR 1e-5 • Batch 8 × 4 • Selected epoch 1 of 2 • Kept Soup
- Sealed 492 vs. 480

### Dec 19 · K-LoRA256 · Memory budget

Could a single adapter fit a 15,000 MiB budget? Peak usage reached 10,706 MiB on an A40.

- Qwen → all linear layers • v2.0 pool of 23,473 rows • Rank 256, alpha 512 • FP16
- LR 1e-4 • Cosine decay • Batch 8 × 4 • 8 epochs
- Dev3 dev 391 of 1,330

### Dec 19 · Calculator training / MBR decoding

Could a calculator or agreement across samples beat greedy decoding on Soup (13 correct)?

- Tool model → full tuning from Soup on 2,004 tool calls + 6,000 replay rows. LR 1e-5, batch 8 × 4, 1 epoch.
- MBR → no training. Select by character trigram overlap across 5 samples at temperature 0.7, top-p 0.9.
- Calculation 7 / 15 of 102

Fully correct answers. Dev2 informed checkpoint selection. Claude graded the blinded Dev2 comparison. Dev3 scores here use automated Claude grading. Batch = microbatch × accumulation.

[Training history](../TECHNIQUES_REPORT.md) · [Reasoning controls](progress/reasoning_augmentation_v1_7.md) · [Answer order](progress/format_v1_8.md) · [Final runs](progress/v2_0_final.md)
