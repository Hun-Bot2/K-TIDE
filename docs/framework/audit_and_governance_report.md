# K-TIDE Repository Audit, Reorganization, & Pre-Training Governance Report

Date: 2026-12-31 · Scope: Experiments E01–E30, 36 canonicalized dataset artifacts, 455 concepts, 312 prediction runs, and 4 grading regimes.

> [!NOTE]
> **Privacy Compliance (`AGENTS.md` §3):** This public report contains aggregated counts, cryptographic properties, and statistical summaries only. Zero verbatim private questions, reference answers, lecture excerpts, or model generations appear in this document. Item-level quarantine records and canonical JSONL files reside under `data_private/canonical/` (gitignored).

---

## 1. Executive Summary of Audit Findings

Across 30 experiments (2026-11-24 to 2026-12-30), the repository accumulated **312 model prediction runs** (114 under top-level `runs/` and 198 inside scattered subdirectories of `data_private/`), **four incompatible LLM grading regimes**, **five separate concept lists**, and over a dozen overlapping evaluation files.

Our full-repository empirical audit uncovered six structural vulnerabilities that had to be resolved before further model optimization or evaluation against the external **Korean NLP Benchmark**:

1. **The Jaccard 0.80 vs. Dice 0.60 Decontamination Gap (`ktide.evalset.split_check`)**:
   - Legacy `split_check.py` only enforced character 3-gram **Jaccard < 0.80** (mathematically equivalent to **Dice < 0.889**), whereas later ad-hoc scripts (`v2.0`, `Dev3`, `E29`) used **Dice < 0.60** (Jaccard < 0.429).
   - Because `A0` (`v1.4`–`v1.6`) was expanded under the looser check, **`eval_v1` suffered massive near-duplicate contamination (numeric-exempted Dice ≥ 0.60)** against `K-PA`/`E27` training pools: **75/156 (48.1%)** in `dev`, **112/214 (52.3%)** in `test_seen`, and **25/50 (50.0%)** in `test_unseen`.
   - Furthermore, `My-TEST` (`Basic 120` and `Challenge 100`) was never screened against training data at creation time: **18/120 (15.0%)** of `Basic 120` (max Dice `0.895`, plus 1 exact duplicate question with `eval_v1` `test_seen`) and **3/100 (3.0%)** of `Challenge 100` (4 raw, 1 distinct-number calc exempted) collide with training data at Dice ≥ 0.60.

2. **Misleading Dataset Names & Lost Holdout Boundaries**:
   - **`selection/gold_v1` vs. `selection/gold_qa_v1`**: Two unrelated artifacts shared the name "Gold" under `data_private/selection/`. `gold_v1` (400 items) is a public Hugging Face dataset relevance sample for filter precision/recall (`ktide.gold_eval`), whereas `gold_qa_v1` (120 items) is a professor-style QA suite.
   - **`eval_v1` `test_unseen` (50 items, 25 concepts)**: Held out *only* in controlled 2×2 research runs (`M1`–`M4`). Every main-track model (`A1`, `A0`, `K-RF`, `K-PA`, `Soup`, `K-LoRA256`, `E27`/`E28`) explicitly trained on **all 25/25** concepts. Calling `test_unseen` "unseen" outside `M1`–`M4` is invalid.
   - **`Gold QA 120` & `Dev2 384` Adaptive Overuse**: Despite low n-gram leakage (`1/120` at Dice `0.611` and `0/384` ≥ `0.60`), `Gold QA 120` was reused across 8+ model adoption checks (E03–E22), and `Dev2 384` directly steered `v2.0` checkpoint selection and `Soup` composition.
   - **`Dev3 sealed` (1,334 items) Retirement**: Evaluated twice on Dec 18 (`K-TIDE Soup`, `K-ETA`, `Soup+K-ETA`), shares all 249 concepts and **13 near-duplicate items (Dice 0.60–0.69)** with `Dev3 dev`, has 1 training overlap at Dice `0.634`, and was graded by Claude only. It is reclassified as `retired_holdout`.
   - **`E27 probe` (1,200 items) Same-Generator Inflation**: Written by the same teacher model (Claude Opus 5.6) as `E27` training data. Experiment E28 demonstrated a **+14.5%p `[+7.2, +21.5]` discrepancy** in training-duration gains between `E27 probe` (`+12.5 / +11.2%p`) and independently authored `Dev3 280` (`-2.1 / -3.2%p`).

3. **Internal Training Duplicates & Conflicting Target Answers**:
   - The historical `v2.0` training split (`23,216` rows behind `K-PA`, `K-CFT`, `Soup`, and `K-LoRA256`) contained **127 duplicate normalized questions**, comprising **94 exact duplicate `(question, answer)` rows** and **33 identical normalized questions mapped to conflicting target answers**, introducing irreducible gradient conflict under greedy SFT.

4. **Train-to-Validation Split Leakage via Augmentation (`ktide.train.data.add_extra`)**:
   - Legacy `split_rows(..., 0.05, 42)` held out only **45 validation rows** from `v1_4_qa` (covering just **39 of 249 concepts**), and `add_extra()` filtered augmentations solely by `source_qa_id`. Rows from `v1_5`, `v1_6`, `v1_7`, and secondary `v2.0` paraphrases bypassed `source_qa_id`, leaking **21 exact normalized validation answers** and **26 Dice ≥ 0.60 near-duplicate validation questions** directly into `v2.0` training.

5. **Concept Namespace Fragmentation**:
   - Five separate concept lists existed: `CKU v3.1` (199 concepts), `Dev2/Dev3 concepts_view` (249 concepts, including 1 concept with `domain: None` and several marked `supplement`), `FactGrid` (60 concepts = 41 CKU + 19 expansion), `E29` (239 taught + 206 new external concepts in space-separated English), and `My-TEST` (12 Korean topic labels with zero `concept_id` mappings in `Basic 120`).

6. **Codebase Drift Between `src/ktide/` and Recent Experiments (E14–E29)**:
   - Public `src/ktide/evalset/score.py` remained in **Regime B** (single-run unblinded `correct/partial/incorrect`, item-level bootstrap, `eval_v1` + `Gold QA`), while E15–E29 relied on a fragile 6-hop chain of ad-hoc scripts (`judge.py` → `load.py` → `grade.py` → `grade27.py` → `grade28.py` → `stats.py`) with hardcoded local absolute paths. Also, `data_private/evalset/human_v1.jsonl` was empty (0 bytes) while 10 draft items sat unmerged in `review/human_items_v1.json` and 2 terminology edits sat unapplied in `pending_fixes_v1.json`.

---

## 2. Canonicalized 36-Dataset Inventory (`data_private/canonical/`)

All 36 datasets are materialized deterministically by `uv run python -m ktide.framework build` and indexed in `data_private/canonical/MANIFEST.json`:

| # | Canonical Dataset ID | Methodological Role | Rows | Concepts | Exposure / Contamination Status | Intended Purpose |
|---:|---|---|---:|---:|---|---|
| 1 | `train_research_m1_lecture_v1` | `train` | 294 | 167 | 25 unseen held out | Controlled 2×2 research track (M1/M2) |
| 2 | `train_research_m3_cku_v1` | `train` | 294 | 167 | 25 unseen held out | Controlled 2×2 research track (M3/M4) |
| 3 | `course_a1_v1_2_historical` | `train` | 906 | 199 | Frozen historical | E03/E05 reproduction |
| 4 | `course_krf_v1_8_historical` | `train` | 11,758 | 249 | 120 dup Qs (94 exact QA) | Frozen `K-RF` reproduction |
| 5 | `course_kpa_v2_0_historical` | `train` | 23,216 | 249 | 127 dup Qs (33 conflicts) | Frozen `K-PA`, `K-CFT`, `Soup`, `K-LoRA256` reproduction |
| 6 | **`course_kpa_v2_0_clean`** | `train` | **22,547** | **249** | **0 dups, 0 conflicts, 0 val/dev/sealed leaks** | **Clean 249-concept base corpus for new training** |
| 7 | `targeted_fg60_v1_historical` | `train` | 36,966 | 249 | Frozen historical | E23 (`FG60`) reproduction |
| 8 | `targeted_e27_v100_historical` | `train` | 35,766 | 249 | 128 dup Qs | Frozen E27 (`v100`) & E28 (`r4`, `r8`, `avg2`) reproduction |
| 9 | **`targeted_e27_v100_clean`** | `train` | **35,095** | **249** | **0 dups, 0 conflicts, 0 val/dev/sealed leaks** | **Clean FactGrid-enriched base corpus for E30+ training** |
| 10 | `rejected_keta_errnote_v1` | `train` | 1,418 | 248 | Archived / rejected | E16 error-correction failure analysis only |
| 11 | `val_v1_4_historical_45` | `val_loss` | 45 | 39 | 21 exact-A & 26 Dice≥0.60 leaks | Historical `eval_loss` curve reproduction only |
| 12 | **`val_course_clean_v2`** | `val_loss` | **111** | **111** | **0 answer-cluster or Dice≥0.60 leaks** | **Clean 10-domain stratified NLL monitor (never for selection)** |
| 13 | `public_dataset_relevance_sample_400` | `auxiliary_selection` | 400 | — | Disambiguated from `gold_qa` | HF public corpus filter validation (`ktide.gold_eval`) |
| 14 | **`dev_course_noncalc_1228`** | `dev_eval` | **1,228** | **249** | **`clean_active_dev` (0 leaks, max Dice 0.598)** | **Primary active dev suite for taught concepts (`fg60_280` + `rest_948`)** |
| 15 | `dev_course_calc_102` | `dev_eval` | 102 | 102 | `clean_active_dev` (0 leaks) | Separate greedy arithmetic limitation tracker |
| 16 | **`dev_external_source_397`** | `dev_eval` | **397** | **205** | **`clean_active_dev` (0 leaks; pending 60-item review)** | **Primary active dev suite for untaught concepts & external sources (T/O/F)** |
| 17 | `dev_fg60_same_gen_1200` | `dev_eval` | 1,200 | 60 | `same_generator_biased` (0 leaks vs clean train) | Secondary within-FactGrid-60 extraction ablation probe |
| 18 | `probe_v2_0_train_500` | `memorization_probe` | 500 | — | Intentional train sample | `v2.0` training retention probe (`Soup` = 97% verbatim) |
| 19 | `probe_e27_train_500` | `memorization_probe` | 500 | 60 | Intentional train sample | E27/E28/E30 training sufficiency probe |
| 20 | `diag_basic_120_full` | `diagnostic_legacy` | 120 | 85 | `contaminated_legacy` (18 leaks) | Historical Basic 120 comparison |
| 21 | `diag_basic_clean` | `diagnostic_legacy` | 102 | 72 | `overused_selection` (0 leaks) | Decontaminated foundational diagnostic slice |
| 22 | `diag_challenge_100_full` | `diagnostic_legacy` | 100 | 72 | `contaminated_legacy` (3 leaks) | Historical Challenge 100 comparison |
| 23 | `diag_challenge_noncalc_clean` | `diagnostic_legacy` | 78 | 67 | `overused_selection` (0 leaks) | Decontaminated compositional non-calc diagnostic slice |
| 24 | `legacy_eval_v1_dev` | `diagnostic_legacy` | 156 | 127 | `contaminated_legacy` (75/156 = 48.1%) | Retired (M1–M4 / E02–E10 historical traceability only) |
| 25 | `legacy_eval_v1_test_seen` | `diagnostic_legacy` | 214 | 129 | `contaminated_legacy` (112/214 = 52.3%) | Retired (M1–M4 historical traceability only) |
| 26 | `legacy_eval_v1_test_unseen` | `diagnostic_legacy` | 50 | 25 | `contaminated_legacy` (25/50 = 50.0%; 25/25 seen) | Retired (unseen **only** for M1–M4) |
| 27 | `legacy_gold_qa_120` | `diagnostic_legacy` | 120 | 153 | `overused_selection` (1 item at 0.611) | Historical traceability & E19 human judge check |
| 28 | `legacy_dev2_384` | `diagnostic_legacy` | 384 | 247 | `overused_selection` (0 leaks) | Historical `v2.0` selection & calibration record |
| 29 | `diag_calc_exam_v1` | `diagnostic_legacy` | 36 | 48 | `overused_selection` (0 leaks) | Dedicated calculation stress test v1 |
| 30 | `diag_calc_exam_v2` | `diagnostic_legacy` | 64 | 74 | `overused_selection` (0 leaks) | Dedicated calculation stress test v2 |
| 31 | `legacy_professor_public_11` | `diagnostic_legacy` | 11 | — | `contaminated_legacy` (7/11 ≥ 0.60) | Course notebook format smoke check only |
| 32 | `holdout_dev3_sealed_1334` | `retired_holdout` | 1,334 | 249 | `unsealed_retired` (1 train leak; 13 dev overlaps) | Historical submission anchor (`Soup` = 480/1,334 Claude) |
| 33 | **`sealed_source_test_T_260`** | `sealed_holdout` | **260** | **220** | **`clean_sealed` (0 leaks; pending 60-item review)** | **Blind textbook-style internal final test (193 taught + 67 new)** |
| 34 | **`sealed_source_test_O_260`** | `sealed_holdout` | **260** | **189** | **`clean_sealed` (0 leaks; pending 60-item review)** | **Blind official-docs internal final test (193 taught + 67 new)** |
| 35 | **`sealed_source_test_F_255`** | `sealed_holdout` | **255** | **194** | **`clean_sealed` (0 train leaks; 1 overlap w/ legacy `test_seen`)** | **Blind flashcard internal final test (193 taught + 62 new)** |
| 36 | **`sealed_newtype_v1_495`** | `sealed_holdout` | **495** | **249** | **`clean_sealed` (0 leaks, max Dice 0.485; pending 33-item review)** | **Blind novel-format transfer test (249 concepts × T 5 + H 5 formats)** |

---

## 3. Reconciled Historical Trajectory Under Canonical Regime D

The table below reconciles historical checkpoints that share **methodologically valid Regime D blind multi-model dual-judge (`Claude` / `Codex`, strict `0/1/2` scale) evaluations** on `Dev3 dev`, separating the **1,228 non-calculation headline suite** from the **102 arithmetic calculation slice** (`canonical_leaderboard_ledger.json`):

| Model Checkpoint | Internal ID | Training Corpus (Actual Rows) | `dev_course_noncalc_1228` (Claude / Codex %) | `dev_course_calc_102` (Claude / Codex %) | All 1,330 Dev3 dev (Claude / Codex Count) |
|---|---|---:|---:|---:|---:|
| Base Qwen2.5-1.5B-Instruct | `base` | 0 | 3.58 / 3.91% | 11.76 / 12.75% | 56 / 61 |
| Base Qwen2.5-7B-Instruct (ref) | `q7b` | 0 | 11.97 / 13.44% | 17.65 / 18.63% | 165 / 184 |
| K-FFT G1 (Adaptive v1) | `A0` | 8,953 | 18.08 / 16.21% | 2.94 / 2.94% | 225 / 202 |
| K-RF (Rationale-First v1.8) | `R` | 11,758 | 22.56 / 21.17% | 7.84 / 11.76% | 285 / 272 |
| K-CFT@1 (Continued FT v2.0) | `B_e1` | 23,216 | 25.41 / 23.62% | 9.80 / 7.84% | 322 / 298 |
| K-PA@8 (Paraphrase Aug v2.0) | `A_e8` | 23,216 | 28.18 / 28.26% | 7.84 / 6.86% | 354 / 354 |
| K-LoRA256 (LoRA r256 v2.0) | `L256` | 23,216 | 30.94 / 29.32% | 10.78 / 12.75% | 391 / 373 |
| **K-TIDE Soup (Released)** | **`ABR`** | **23,216 (3-way avg)** | **32.41 / 29.89%** | **12.75 / 12.75%** | **411 / 380** |

### Key Statistical Verdicts (249-Concept Cluster Bootstrap, 10,000 Resamples)

- **`K-TIDE Soup` minus `Base Qwen 1.5B` (1,330 items)**: `+26.69%p [+23.99, +29.39]` (Claude, `p < 0.0001`) / `+23.99%p [+21.29, +26.71]` (Codex, `p < 0.0001`). Both judges confirm a large gain; non-calc 1.5B `Soup` (`32.41 / 29.89%`) also exceeds zero-shot `Qwen2.5-7B-Instruct` (`11.97 / 13.44%`).
- **`K-TIDE Soup` minus `K-PA@8` (1,330 items)**: `+4.29%p [+1.72, +6.82]` (`p = 0.0007`, Claude: `b_higher`) vs. `+1.95%p [-0.53, +4.46]` (`p = 0.127`, Codex: `no_difference_detected`).
- **`K-LoRA256` minus `K-TIDE Soup` — Formal TOST Equivalence Test at `±3.0%p` Margin**:
  - Difference: `-1.50%p [-3.92, +0.91]` (`p = 0.249`, Claude) / `-0.53%p [-2.73, +1.67]` (`p = 0.711`, Codex) → `no_difference_detected` on superiority testing.
  - **90% TOST CI**: Codex `[-2.38, +1.34]%p` passes `±3.0%p`, whereas Claude `[-3.52, +0.52]%p` **crosses `-3.0%p`** (`not_equivalent_or_inconclusive`). Requiring dual-judge consensus, equivalence within `±3.0%p` is **not** established.
- **Post-Soup FactGrid-60 Trajectory (E27 → E28, non-calc slices)**:
  - Increasing question variety at fixed compute (`16 QAs/fact × 2 reads` vs. `4 QAs/fact × 8 reads`, E27) improved `Dev3 280` (60 target concepts) by `+10.4%p [+6.2, +14.4]` (Claude) / `+9.6%p [+5.9, +13.4]` (Codex).
  - Extending `16 QAs/fact` from 2 reads (`36.8 / 35.0%`) to **4 reads (`E28 r4_s42`: `40.7 / 37.9%`)** or **averaging two 2-read LoRA seeds (`E28 avg2`: `40.7 / 38.2%`)** achieved the highest non-calc scores on `Dev3 280` while keeping `Dev3 948` stable (`30.5 / 27.4%` and `32.0 / 27.8%`). Training to 8 reads (`34.6 / 31.8%`) overfit our teacher's phrasing style despite rising on `dev_fg60_same_gen_1200`.

---

## 4. Key Architectural Decisions

1. **Non-Destructive Materialization Over In-Place File Moves**: Moving legacy files under `data_private/evalset/`, `data_private/train/`, or `My-TEST/` would break 179 historical Python scripts and `E01`–`E26` symlinks (`AGENTS.md` §10). Materializing `data_private/canonical/` with SHA-256 pointers to immutable raw sources preserves 100% historical reproducibility while giving all new code a clean, schema-validated interface.
2. **Separating Historical vs. Clean Training Splits**: Every major corpus is preserved in two forms: `*_historical.jsonl` (exact historical rows) and `*_clean.jsonl` (deduplicated, label-conflict-resolved, `val_course_clean_v2`-isolated, and `Dice < 0.60`-verified against all active dev and sealed holdout suites).
3. **Retiring Contaminated & Overused Suites from Model Selection**: `eval_v1` (`dev`, `test_seen`, `test_unseen`), `Gold QA 120`, `Basic 120`, `Challenge 100`, `Dev2 384`, and `Dev3 sealed 1,334` are barred from steering future checkpoint selection. Active selection uses **`dev_course_noncalc_1228`** (taught concepts) and **`dev_external_source_397`** (untaught concepts & external source formats).
4. **Hard Role Gate on Sealed Holdouts & One-Way External Firewall**: `sealed_source_test_T/O/F` (775 items) and `sealed_newtype_v1_495` (495 items) are protected in code (`enforce_role_gate`) for one-shot pre-benchmark confirmation, and `external_korean_nlp_benchmark` enforces strict read-only intake with `ADR-0001` verification.

---

## 5. Unresolved Issues & Limitations to Address Before Further Model Training

Before launching experiment E30 or scaling training toward the 80–90% cross-source target and the external **Korean NLP Benchmark**, seven concrete issues and methodological limitations must be addressed:

1. **Complete User Review to Freeze `E29` and `E21` Hash Locks (Immediate Blocker)**:
   - **`E29` (`dev_external_source_397` & `sealed_source_test_T/O/F`)**: User review of the 60-item sample (`E29/.../build/sets/REVIEW_60.csv`, 20 per source form; rebuild threshold `> 6` errors) is still pending. Until completed, `E29` hashes remain provisional (`v1-pending-review-freeze`), and the 17 items where zero-shot Opus 5.6 scored `< 2` under both judges (`opus_ceiling_below_2`: 5 in `dev`, 12 in `final`) must be reported via pre-registered sensitivity analysis. Also note 1 item in `sealed_source_test_F_255` overlaps retired `legacy_eval_v1_test_seen` at Dice `0.769` (harmless unless `eval_v1` is ever folded into training, which is forbidden).
   - **`E21` (`sealed_newtype_v1_495`)**: User review of 33 items (`data_private/evalset/newtype/review/review_v1.html`; rebuild threshold `> 3/30` rejections) is pending, and 188/495 items carry `verifier_flagged_concept_independent_easy` (headline scores must report the 307 core items alongside all 495).

2. **Measure Existing Baselines on `dev_external_source_397` Before Training New Models**:
   - Currently, **zero K-TIDE models** (`Base`, `Soup`, `K-LoRA256`, `E27 v100`, `E28 r4_s42`, `E28 avg2`) have been evaluated on `dev_external_source_397`. Once the 60-item review freezes `E29`, run a single pooled dual-judge baseline evaluation on `dev_external_source_397` so we know true out-of-source and untaught-concept performance before investing GPU hours in E30+.

3. **Switch All Future Training (E30+) to Clean Corpora & Clean Validation**:
   - Update E30 and subsequent training scripts to read **`targeted_e27_v100_clean.jsonl`** (`35,095` rows) or **`course_kpa_v2_0_clean.jsonl`** (`22,547` rows) paired with **`val_course_clean_v2.jsonl`** (`111` rows across 111 concepts and all 10 domains), eliminating the 94 exact duplicates, 33 conflicting-answer questions, and 47 validation leaks present in historical `v2.0`/`E27` pools.
   - Run `uv run python -m ktide.framework audit --train <new_corpus.jsonl>` as a mandatory pre-Pod gate before every GPU run.

4. **Close the Concept Coverage Gap Beyond the 249 Course Concepts**:
   - Current K-TIDE corpora cover only the **249 course concepts** (~16% of the 1,507-concept general NLP/ML universe audited in E29, with large gaps in classical ML [39% of missing] and probability/statistics/linear algebra [23% of missing]), and FactGrid variety (`~16 QAs/fact × 4 reads`) has only been expanded on **60 of the 249 concepts**.
   - Expanding beyond 249 concepts **must not** touch the 206 concepts in `E29` via `E29`'s passages (`test_passages.json`), and any new external corpus source requires explicit license verification and user approval (`AGENTS.md` §2).

5. **Guard Against Label/Polarity Imbalance in Error-Correction & True/False Data**:
   - E16 (`K-ETA`) proved that adding uncalibrated error-correction (`fix`) items degraded `tf_true` full-credit accuracy on `Dev3 sealed` from `56.6%` (`69/122`) to `37.7%` (`46/122`), with 17/33 newly failed answers retaining an affirmative verdict while degrading explanation accuracy. Any future misconception/correction data must include symmetric true-claim confirmation items (`50:50` balance).

6. **Seed Instability (`κ ≈ 0.31`) & Multi-Seed Weight Averaging**:
   - Two identical `16 QAs/fact` runs differing only in random seed (`42` vs. `43`) disagreed on **31% of unseen questions** (`Cohen's κ = 0.31`), and their 2-seed weight average (`E28 avg2`) matched 4-read single-seed accuracy on `Dev3 280` (`40.7 / 38.2%`) at zero extra inference cost. Candidate final models for the Korean NLP Benchmark should use **at least 2–3 independent seeds (and test weight averaging)** rather than relying on a single seed.

7. **Human Grader Calibration Limitation & Greedy Arithmetic Ceiling**:
   - Human verification of LLM judges currently rests on a **single developer-graded 36-item blind sample** (`33/36` full-credit agreement with Claude and Gemini; no inter-human $\kappa$). Automatic `Claude / Codex` dual-judge scores remain calibrated relative comparisons rather than multi-rater human ground truth.
   - Single-pass greedy arithmetic calculation (`Soup` = `13/102` = `12.75%`) remains a structural capacity limit of `1.5B` models without external execution; per project policy (`AGENTS.md` §2), this limitation must be stated transparently alongside any Korean NLP Benchmark submission.
