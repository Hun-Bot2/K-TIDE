# K-TIDE Data Governance & Evaluation Framework

This directory documents the canonical data organization, dataset taxonomy, decontamination engine, blind dual-judge evaluation harness, statistical comparison protocol, and external benchmark firewall implemented in [`src/ktide/framework/`](../../src/ktide/framework/).

For empirical audit findings, contamination matrices, historical score reconciliation, and mandatory pre-training requirements, see [`audit_and_governance_report.md`](audit_and_governance_report.md).

> [!IMPORTANT]
> **Privacy & Provenance Invariant:** All private corpora, reference keys, predictions, and item-level grades remain gitignored under `data_private/canonical/`. All original files from experiments E01–E30 remain untouched at their legacy paths so historical scripts and `data_private/experiments/index.py` execute without modification. Public documentation reports aggregated counts and metrics only.

---

## 1. Architecture & Directory Structure

```text
src/ktide/framework/                          # Public, tested governance & evaluation package
  taxonomy.py                                 # Roles, exposure states, capability families, schemas
  concepts.py                                 # Unified 455-concept registry & domain crosswalks
  decontamination.py                          # Exact/Dice/Jaccard/numeric/holdout leak scanner
  grading.py                                  # Regime D blind multi-model dual-judge 0/1/2 harness
  statistics.py                               # Concept-cluster bootstrap, sign test, TOST, distortion
  external_benchmark.py                       # Korean NLP Benchmark firewall & ADR-0001 verifier
  reorganize.py                               # Deterministic builder for data_private/canonical/
  cli.py                                      # Unified CLI (`python -m ktide.framework ...`)

data_private/canonical/                       # Materialized private canonical hierarchy (gitignored)
  MANIFEST.json                               # Cryptographic SHA-256 registry of all 36 datasets
  concepts/
    concept_registry_v1.jsonl                 # 455 concepts (CKU-199 + Course-50 + External-206)
    domain_crosswalk_v1.json                  # D01-D10 <-> My-TEST 12 topics <-> E29 domains
    summary.json                              # Tier & domain distribution
  corpora/
    train/                                    # Frozen *_historical.jsonl + deduplicated *_clean.jsonl
    val/                                      # Answer-cluster isolated val_course_clean_v2.jsonl
    auxiliary_selection/                      # Disambiguated 400-row public HF filter validation sample
  benchmarks/
    active_dev/                               # Primary active dev benchmarks (non-calc, calc, external)
    memorization_probes/                      # 500-item training-question retention probes
    diagnostic_legacy/                        # Overused/contaminated legacy suites + *_clean.jsonl views
    retired_holdout/                          # Unsealed historical holdout (Dev3 sealed 1,334)
    sealed_holdout/                           # SEALED_REGISTRY.json + blind internal final tests
    external_korean_nlp_benchmark/            # Read-only isolation firewall & intake boundary
  quarantine/                                 # Duplicate, label-conflict, train-val & cross-eval logs
  evaluations/
    historical_runs_index.json                # Unified index of 312 historical prediction runs
    grading_regimes.json                      # Formal comparability rules for Regimes A, B, C, D
    canonical_leaderboard_ledger.json         # Recomputed Regime D dual-judge scores, CIs, & TOST
```

---

## 2. Methodological Dataset Taxonomy

Existing repository filenames do not reliably reflect methodological roles (for example, `selection/gold_v1` is a public-dataset relevance sample rather than a QA benchmark; `eval_v1` `test_unseen` is 100% seen and 50% near-duplicate contaminated in main-track training; `Dev3 sealed` was already unsealed twice). Every canonical artifact is governed by an explicit `DatasetRole` and `ExposureStatus`:

| Role (`DatasetRole`) | Purpose | Permitted Operations | Forbidden Operations |
|---|---|---|---|
| `train` | Gradient updates (SFT / LoRA / continued pretraining) | Model training on `*_clean.jsonl`; historical reproduction on `*_historical.jsonl` | Evaluation reporting (except via `memorization_probe`) |
| `val_loss` | In-training token NLL monitoring | Diagnosing memorization / NLL divergence curves on `val_course_clean_v2` | **Checkpoint selection** (proven loss–metric divergence); data augmentation |
| `memorization_probe` | Separating under-training from extraction failure | Scoring 500 taught questions alongside unseen dev suites (`AGENTS.md` §10) | Reporting as unseen generalization performance |
| `dev_eval` | Active model selection & ablation analysis | Checkpoint/merge selection and capability diagnosis under dual-judge Regime D | Training; per-item error-targeted synthesis on dev questions; final holdout claims |
| `diagnostic_legacy` | Historical traceability (E01–E22) & targeted slices | Backward comparison on `*_clean.jsonl` views; research-track M1–M4 (`eval_v1`) | Unbiased model selection or generalization claims for A0/v2.0/E27+ models |
| `retired_holdout` | Historical final-submission anchor | Post-hoc baseline anchoring against frozen K-TIDE Soup (`480/1,334` Claude) | Claiming blind untouched test status (unsealed twice in E15/E16) |
| `sealed_holdout` | Pre-registered one-shot internal confirmation | Single final gate before external benchmark evaluation (`--allow-unseal` required) | Viewing item text; iterative hyperparameter or data mixture tuning |
| `external_benchmark` | Independent assessment on **Korean NLP Benchmark** | Read-only deterministic greedy inference on frozen checkpoints (`ADR-0001` verified) | Any ingestion into training, prompts, concept lists, or internal development |
| `auxiliary_selection` | Public corpus filter validation | Precision/recall estimation of public dataset selectors (`ktide.gold_eval`) | Evaluating QA models |

---

## 3. Unified Concept, Capability, & Difficulty Taxonomy

### 3.1 Three-Tier Concept Space (455 Concepts)

All datasets map into a single normalized `snake_case` `concept_id` registry (`concept_registry_v1.jsonl`):

| Concept Tier | Count | Provenance & Scope | Primary Evaluation Coverage |
|---|---:|---|---|
| `cku_199` | 199 | Canonical Knowledge Units v3.1 grounded in 34 lecture PDFs + SLP3 chapters (`D01`–`D10`). Includes 25 `in_research_unseen_25` concepts held out **only** in M1–M4. | `dev_course_noncalc_1228`, `sealed_newtype_v1_495`, legacy suites |
| `course_expansion_50` | 50 | Additional LLM/Transformer/training concepts added in v1.7–Dev2 (`in_course_249 = 199 + 50 = 249`). Includes 19 of the 60 `in_factgrid_60` concepts (41 CKU + 19 expansion). | `dev_course_noncalc_1228` (`fg60_280` + `rest_948`), `sealed_newtype_v1_495` |
| `external_nlp_206` | 206 | Untaught general NLP/ML/statistics concepts grounded in D2L, Wikipedia, Hugging Face, scikit-learn, spaCy, and Google ML Glossary (E29). | `dev_external_source_397`, `sealed_source_test_T/O/F` |

The 12 Korean topic categories in `My-TEST` (`Basic 120` and `Challenge 100`) are deterministically mapped into canonical domains `D01_preprocessing` through `D10_efficiency` via `domain_crosswalk_v1.json`.

### 3.2 Canonical Capability Families & Difficulty Tiers

Over 35 dataset-specific question labels (`basic`, `definition`, `how`, `why`, `tf_true`, `fix`, `condition`, `multi`, `synthesis`, `odd`, `analogy`, etc.) map into standardized `CanonicalQuestionFamily` and `DifficultyTier` values while preserving `raw_question_type`:

- **`foundational`**: `definition_terminology`, `purpose_limitation`
- **`intermediate`**: `mechanism_reason`, `comparison_relation`, `verification_correction`, `external_source_style`
- **`compositional_hard`**: `application_condition`, `multi_concept_synthesis`, `novel_transfer_format` (`T` 5 trainable vs. `H` 5 strictly held-out formats: `order`, `match`, `counter`, `table`, `analogy`)
- **`out_of_scope_arithmetic`**: `arithmetic_calculation` — evaluated in `dev_course_calc_102` and `diag_calc_exam_v1/v2` as an explicit greedy-decoding limitation of 1.5B models and **excluded from headline knowledge accuracy** (`AGENTS.md` §2).

---

## 4. Decontamination & Split-Isolation Standards

All new training corpora (`*_clean.jsonl`) and validation splits (`val_course_clean_v2.jsonl`) enforce five automated gates (`ktide.framework.decontamination`):

1. **Exact & Conflicting-Label Deduplication**: Exact normalized `(question, answer)` duplicates are removed. When identical normalized questions carry different target answers, the highest-priority curated revision is retained and superseded rows are logged to `quarantine/train_internal_duplicates.json` so greedy cross-entropy targets are unique.
2. **Character 3-gram Dice < 0.60 & Jaccard < 0.80**: Fixes the historical `ktide.evalset.split_check` gap (which only enforced Jaccard < 0.80, equivalent to Dice < 0.889). Calculation items with distinct numeric literal sets are exempted from template false positives.
3. **Answer-Cluster Validation Isolation**: Validation splits group rows by normalized answer cluster *before* splitting and strip any training candidate with an identical normalized answer, shared `source_qa_id`, or question Dice ≥ 0.60 against any validation item.
4. **Concept & Format Holdout Enforcement**: Blocks `external_nlp_206` concepts (until explicitly authorized in controlled expansion experiments) and permanently blocks the 5 `NEWTYPE_HELD_OUT_TYPES` (`order`, `match`, `counter`, `table`, `analogy`) from training data.
5. **Sealed-Set & External Benchmark Firewall**: `ktide.framework.grading` raises `PermissionError` on `sealed_holdout` suites unless `--allow-unseal` and `--unseal-reason` are supplied (appending to `unseal_audit.jsonl`).

---

## 5. Evaluation Protocol, Grading Regimes, & Statistical Standards

### 5.1 Four Historical Regimes vs. Canonical Regime D

| Regime | Scale & Method | Scope | Comparability Rule |
|---|---|---|---|
| **Regime A** | Unreferenced 1–5 rubric (`Accuracy`, `Relevance`, `Constraints`), single call | E01–E04, `public10/11` | Comparable only within Regime A under identical `format_policy` |
| **Regime B** | Single-run `correct` (1) / `partial` (0.5) / `incorrect` (0), batch=20 (`evalset.score`) | E02, E05–E10 | Comparable only within identical judge backend (`codex` vs `claude`) and `key_points` version |
| **Regime C** | Blind manual Claude session, `0/1/2` integer scale | E14–E15 (`Dev2`) | Calibration demonstrated **+10.1%p higher full-credit leniency** than Regime D; never mix raw rates with Regime D |
| **Regime D (Canonical)** | Blind multi-model deduplicated `(item_id, answer)` pool, strict `0/1/2` rubric (`2` = full credit), batch=40 with distinct questions per batch, **mandatory dual judges** (`claude-opus-5-5` + `codex gpt-6.3-astra`), separate rule-based format diagnostics | E15–E29 & all future evaluations | Co-grade compared models in the same blind pool (or verify 240-pair drift anchors across sessions) |

### 5.2 Mandatory Statistical Reporting Rules

1. **Dual-Judge Reporting**: Report `Claude / Codex` full-credit (`score == 2`) rates side by side for every comparison.
2. **Concept-Cluster Paired Bootstrap**: Compute 95% confidence intervals via 10,000 resamples of **concept clusters** (seed 42), accounting for within-concept question correlation. Pair with two-sided exact binomial sign tests on discordant items.
3. **Inconclusive Differences vs. Equivalence (TOST)**: When `p >= 0.05` or the 95% CI includes `0`, report `"no difference detected"` — **never** `"equivalent"`. Equivalence may be claimed only when a margin $\Delta$ is pre-specified and the 90% cluster-bootstrap CI (Two One-Sided Tests at $\alpha = 0.05$) lies strictly within $(-\Delta, +\Delta)$ under **both** judges.
4. **Worst-Source / Worst-Stratum & Memorization Gap**: Report overall non-calculation accuracy alongside the **lowest-scoring source style or capability family**, separate arithmetic calculation scores, and 500-item training memorization rates.

---

## 6. Korean NLP Benchmark Independence Protocol

To evaluate a frozen K-TIDE checkpoint against the external **Korean NLP Benchmark** (developed in a separate session) without compromising benchmark independence:

1. **Freeze Model Before Intake**: Complete all training and checkpoint selection using internal `dev_eval` suites (`dev_course_noncalc_1228` and `dev_external_source_397`) and optional one-shot internal confirmation (`sealed_source_test_T/O/F` or `sealed_newtype_v1_495`).
2. **Pre-Flight Package & Independence Verification**:
   ```bash
   uv run python -m ktide.framework prepare-external \
       --model-dir <frozen_model_dir> \
       --benchmark <external_questions.json> \
       --receipt-out data_private/canonical/benchmarks/external_korean_nlp_benchmark/preflight_receipt.json
   ```
   This verifies:
   - **ADR-0001 Byte Identity**: `generation_config.json` matches original `Qwen2.5-1.5B-Instruct` (`sha256: e558847a...`) so `transformers==4.57.1` executes deterministic greedy decoding rather than silent sampling (`T=0.7, top_p=0.8`).
   - **Zero-Exposure Overlap Receipt**: Computes cryptographic SHA-256 digests and aggregate Dice ≥ 0.60 overlap counts against frozen K-TIDE training data without storing external benchmark text.
3. **Inference & Post-Flight Validation**:
   ```bash
   uv run python -m ktide.generate --experiment external_bench --condition KTIDE_CANDIDATE \
       --model-dir <frozen_model_dir> --questions-file <external_questions.json>
   uv run python -m ktide.framework prepare-external \
       --benchmark <external_questions.json> \
       --predictions runs/external_bench/KTIDE_CANDIDATE/<run_id>/predictions.json
   ```
4. **One-Way Firewall**: Results or error distributions from the external Korean NLP Benchmark must never be fed back into K-TIDE training data, concept selection, or prompt engineering.

---

## 7. Standard CLI Reference

```bash
# 1. Materialize or refresh canonical datasets, clean splits, quarantine logs, and historical ledger
uv run python -m ktide.framework build

# 2. Inspect dataset roles, row counts, concept coverage, contamination flags, and SHA-256 hashes
uv run python -m ktide.framework status
uv run python -m ktide.framework status --role dev_eval

# 3. Audit any candidate training corpus for duplicates, label conflicts, holdout violations, and leaks
uv run python -m ktide.framework audit \
    --train data_private/canonical/corpora/train/targeted_e27_v100_clean.jsonl

# 4. Run canonical Regime D blind multi-model dual-judge 0/1/2 grading on an active dev suite
uv run python -m ktide.framework grade \
    --suite dev_course_noncalc_1228 \
    --out data_private/canonical/evaluations/run_comparison_01 \
    --run baseline=path/to/base_preds.json candidate=path/to/cand_preds.json

# 5. Run paired concept-cluster bootstrap, exact sign test, and TOST equivalence test
uv run python -m ktide.framework compare \
    --suite dev_course_noncalc_1228 \
    --scores data_private/evalset/dev3/scores_auto_claude_l256.json \
    --scores-b data_private/evalset/dev3/scores_auto_codex_l256.json \
    --model-a ABR --model-b L256 --tost-margin 3.0
```
