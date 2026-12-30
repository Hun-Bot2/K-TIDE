# Reasoning-type data augmentation (assignment data v1.7) — experiment log

Started 2026-12-11. English working log for the final report. Aggregate numbers only: no question,
reference or model-answer text (AGENTS.md §3). Data lives in `data_private/` (private).

## 1. Where we started: adaptive_v1 (2026-12-11)

Full fine-tuning of Qwen2.5-1.5B-Instruct on the v1.4–v1.6 assignment data (9,153 rows), with the
adaptive pipeline (`ktide.train.adaptive`, notebook `notebooks/2026-12-11/adaptive_v1.ipynb`):

- three LR arms {2e-5, 3e-5, 5e-5}, a 2-epoch rung, bootstrap halving (2 survivors);
- per-epoch Dev proxy (0.5·chrF + 0.5·key-point coverage) for early stopping (patience 2), then a
  1-epoch linear cooldown;
- the top 3 snapshots by proxy were packaged and answered all 540 eval questions.

Run on one A40 (RunPod), about 2 h. Proxy per epoch:

| arm | e1 | e2 | e3 | e4 | e5 | e6 (cooldown) |
|---|---|---|---|---|---|---|
| lr2e-5 | 0.2745 | 0.2924 | **0.3128** | 0.3103 | 0.3000 | 0.3026 |
| lr3e-5 | 0.2643 | 0.2977 | 0.3076 | 0.2992 | 0.3069 | **0.3166** |
| lr5e-5 | 0.2596 | 0.2888 | dropped | | | |

Validation token loss rose from about epoch 2 while the task proxy kept improving. This is the
same pattern as diag v1, so model selection stays on the task metric.

### Judge results (Claude Opus 5.5, reference-based judge, key points v1.1)

The Codex quota was exhausted, so the judge backend gained a Claude option (`--backend claude`).
On the same 936 Dev answers (6 runs, key points v1) Claude and Codex agree on 86.6% of verdicts
(Cohen κ 0.78) and rank the runs identically (Spearman 1.0). Claude is slightly more lenient on
partial→correct. All comparisons below use the Claude judge only.

| model | Dev 156 correct | Dev clean 80 | Gold 120 | test_unseen 50 |
|---|---|---|---|---|
| F2 (diag) | 24 | 9 | 24 | – |
| AUG_e2 (fullft v3) | 40 | 16 | – | – |
| AUG_e6 (fullft v3, previous best) | 56 | 18 | 53 | 19 |
| lr3e-5_best_e3 | 86 | 32 | – | – |
| lr2e-5_best_e3 | 84 | 31 | – | – |
| **lr3e-5_cooldown_e6 (A0)** | **99** | **38** | **60** | **28** |

Paired bootstrap (Koehn 2004), A0 vs AUG_e6: Dev +43 (95% CI 30–56), Gold +7 (−7 to +20,
P=0.83), test_unseen +9 (0 to +17, P=0.97). The cooldown checkpoint beat the same arm before
cooldown by 13 Dev items (CI 3–22). Dev is optimistic because it drove early stopping and the pick.

Proxy validity, out of sample (6 runs incl. 3 new): run-level Pearson 0.976, Spearman 0.943 vs
Claude correct counts. Item-level on the original 6 Dev runs: Pearson 0.54, AUC 0.85. On Gold
(no key points, chrF only) item-level AUC is 0.60. The proxy ranks runs well but not single answers.

## 2. Diagnostic sets written by the user

Two new sets written from the lecture material, used **only for diagnosis, never for training**:

- Basic 120: 12 topics × 10; definition 42, mechanism 41, comparison 15, calculation 16, application 6.
  100/120 have character-trigram dice < 0.6 to every training question.
- Challenge 100: deep single-concept 30, comparison 25, three-concept synthesis 15,
  calculation 20, true/false misconception 10. 98/100 have dice < 0.6 to training questions.

Answers were generated locally (CPU, greedy, the professor's `answer_questions`) and judged with
the Claude reference judge.

| set | A0 correct / weighted | base Qwen2.5-1.5B-Instruct | A0 − base (95% CI) |
|---|---|---|---|
| Basic 120 | 48% / 59% | 15% / 33% | +40 items (27–53) |
| Challenge 100 | 15% / 34% | 2% / 14% | +13 items (6–21) |

By type, A0: Basic comparison 67%, definition 55%, mechanism 49%, calculation 31% (base 44%),
application 0/6; Challenge comparison 24%, deep 17%, misconception 20%, synthesis 13%,
calculation 0%.

Error patterns (from the judge reasons):

1. Calculation: correct formula, wrong final arithmetic; fine-tuning made it worse than base.
2. Yes/no bias: 8 of 10 misconception answers started with "아니다", including 3 of 5 true
   statements, sometimes followed by a reason that contradicts the verdict.
3. Scenario questions: the answer lists related terms instead of drawing the conclusion.
4. Edge cases and counter-examples (when a method breaks) are mostly missed.

## 3. Audit of the existing training data (9,153 rows)

Heuristic thinking-type labels from the question text:

| type | share | concepts (of 199) with 0 rows of this type |
|---|---|---|
| yes/no judgment | 28% | 0 |
| mechanism | 15% | 6 |
| definition | 11% | – |
| calculation | 9% | – |
| limitation / problem | 9% | 3 |
| reason (why) | 7% | 11 |
| comparison | 2% | 65 |
| application / scenario | 2% | 133 |
| counterfactual (what if) | 0.4% | 177 |
| three-concept | 0% | – |

Other findings: 89% of rows involve one concept and 11% two; yes/no answers are 912 "아니다" vs
546 "그렇다" (63:37); answers average 15.6 eojeol (80% in 11–20); the ten most frequent
question endings cover 29% of questions. Lecture pages cited by at least one CKU card: 481/1,518
(32%); citation is not coverage, so a per-file coverage sweep was added (§4).

The diagnostic results line up with the audit: the model does well on the types it saw and
poorly on the types missing from the data.

## 4. Plan for v1.7 (approved by the user 2026-12-11)

User constraints: the professor's questions will mostly be about concepts, mechanisms, causes and
differences, not arithmetic; calculation ≤ ~5% of the new data with formula → intermediate →
result answers checked in Python; yes/no close to 50:50 using minimal pairs; varied question and
answer forms; answers around 30 eojeol; Basic and Challenge stay out of training.

Evidence used for the size and mix (all read in the original, see `docs/research/literature_review.md`):

- Allen-Zhu & Li (Physics of LMs 3.1): five varied descriptions per fact gave 96.6% QA accuracy,
  five differently worded descriptions with the sentence order unchanged 41% (corrected 2026-12-28) → vary expressions, do not repeat templates.
- Mecklenburg et al. (2404.00213): atomic fact-based QA beats token-count-based generation, and
  diversity beats more epochs at the same budget.
- Yang et al. (EntiGraph, 2409.07431): synthesis over relations between entities scales better
  than paraphrasing → prioritise two- and three-concept questions.
- DistilQwen2.5 §4.8: returns diminish with more data → fill missing types, do not mass-produce.
- Gekhman et al. (2405.05904): unknown facts are learned slowly and over-training hurts →
  keep selecting checkpoints by task score.

Target: about 3,600 new rows (+39%).

| type | rows | note |
|---|---|---|
| reason / causal | ~600 | cause → effect answers |
| comparison (2 concepts) | ~600 | concepts with no comparison first; CKU contrast_with |
| counterfactual | ~400 | remove / increase / change a component |
| counter-example / limitation | ~400 | concrete breaking cases |
| application (2–3 concepts) | ~400 | scenario → conclusion |
| synthesis (3 concepts) | ~200 | concepts co-occurring on lecture pages |
| meaning of formulas (no arithmetic) | ~200 | why √d_k, why log, why a normaliser |
| judgment minimal pairs | ~400 + partners | 1 true/false pair per concept, plus true partners of existing false claims until yes:no = 50:50 |
| calculation | ~180 (5%) | formula → intermediate → result, computed in Python |

Generation: Claude Opus 5.5 (`claude -p`, no tools, no project context) per concept, grounded in
the CKU v3.1 card, up to five cited lecture pages (pdftotext) and up to six related concepts
(contrast_with, concept-map relations, concepts on the same or neighbouring lecture pages, then
the same domain). Fixed per-concept quota of 16 rows. The teacher never sees evaluation questions.

Verification: rule checks (eojeol ≤ 35, plain "~다" endings, verdict-first for yes/no, English
technical terms, no "lecture/figure/slide" mentions); an independent check by a second model
family (Codex) against the same card and pages; calculation answers computed by code.

Evaluation isolation: drop rows whose question has dice ≥ 0.6 to any Dev/test/Gold/Basic/Challenge
question, or multilingual-e5-small cosine ≥ 0.85 to any of them.

Experiment (same recipe as A0: lr 3e-5 arm, 2-epoch rung, proxy early stopping, cooldown, seed 42):

- A0: existing best model, kept unchanged as the submission candidate.
- B: v1.4–v1.6 + v1.7.
- C (quantity control): v1.4–v1.6 + the same number of paraphrase-style rows, to separate the
  effect of thinking-type diversity from the effect of more rows/steps.

Primary metric: correct rate on Basic + Challenge (220 items), by type, paired bootstrap.
Secondary: Gold, test_unseen, over-40-eojeol rate, yes/no accuracy. B replaces A0 if
P(B > A0) ≥ 0.9 on the 220 items and Gold does not drop. Limitation: repeated decisions on Basic
and Challenge make them development sets; Gold and test_unseen stay the final check.

## 5. Progress

- 2026-12-11: coverage sweep over 33 lecture PDFs (the exact duplicate skipped), 63 calls of
  ≤ 30 pages. The teacher listed 256 candidate concepts (200 distinct names) and 561 aspects of
  existing concepts. A second teacher pass merged synonyms, folded aspects into existing cards and
  kept the 50 most exam-relevant independent concepts (e.g. data sparsity, residual stream,
  sinusoidal vs learned position encoding, attention mask, logits, gradient accumulation),
  each with lecture page sources; 114 more aspects were attached to existing cards.
  New concepts get 9 rows each (including one definition, since they have no rows yet).
- 2026-12-11: minimal-pair partners: 491 unique false claims exist in v1.4–v1.6; the teacher
  wrote the true partner for 400 of them (spread over concepts). Codex check: 316 ok, 77 fixed,
  7 rejected.
- Codex quota note: the default Codex account was exhausted until 12-15; verification uses the
  second account (`CODEX_HOME=~/.codex-urp`).
- Arm C data: paraphrases of 4,000 existing non-calculation rows (25 per call, concept
  round-robin), same rule checks and eval isolation as B, trimmed to B's row count.
- Single-arm adaptive run smoke-tested locally (tiny model, CPU): rung → continue → cooldown →
  two candidate snapshots.
- 2026-12-11: generation pilot on 2 concepts: 15–16 rows each, 16–25 eojeol, grounded in the
  card and pages; minimal pairs keep the same reasoning sentence across the true and false items.
  Fixes after the pilot: related concepts widened (neighbouring pages, same domain) because some
  cards cite one page only; a rule against reusing the same lecture example across items.

- 2026-12-11 21:25: per-concept generation finished for all 249 concepts (199 existing + 50 new);
  zero failed calls after the resume. Codex checked 229 concepts (3,349 rows): 1,844 ok (55%),
  1,381 fixed (41%), 124 rejected (4%). A sample of fixes shows mostly precision edits (claims
  that hold only under unstated conditions were qualified), not factual reversals. The second
  Codex account hit its quota at that point; the last 20 concepts are checked after the reset,
  because `build` skips unverified files and those concepts (e.g. word2vec, vanishing gradient)
  should not be dropped.
- Decision (user, 2026-12-11): keep the two-model pipeline (Claude writes, Codex checks) rather
  than a single-model pipeline, so that errors one model finds plausible are caught by the other.

## 6. Handoff to Codex (2026-12-11 20:45 KST)

Claude Code stopped here at the user's request. Every stage below skips files that already exist,
so rerunning a command continues where it stopped. Nothing has been trained on v1.7 yet.

### State

| stage | output (`data_private/train/assignment_v1_7_reason/`) | status |
|---|---|---|
| coverage sweep | `coverage/*.json`, `coverage_consolidated.json` | done (50 new concepts, 114 + 561 aspects) |
| per-concept generation (Claude) | `gen/<concept>.json` | **146 / 249 concepts** |
| true minimal-pair partners | `pairs/chunk_*.json` | done (400) |
| Codex verification | `verify/gen__*.json`, `verify/pairs__*.json` | pairs done; gen 136 / 146 |
| paraphrase control (arm C) | `paraphrase_control/raw/chunk_*.json` | done (160 chunks, ~4,000 rows) |
| build B / build C | `qa.jsonl`, `paraphrase_control/qa.jsonl` | not run |
| bundle, notebook SHA, pod run | – | not run |

Generation and verification failures show up as `unparsed:` lines (e.g. a usage-limit window);
rerun the same command. The default Codex account is exhausted until 2026-12-15, so run verification
with `CODEX_HOME=~/.codex-urp`. Generation calls `claude -p` (Claude Opus 5.5, effort high).

### Remaining steps

```bash
# 1. finish generation (repeat until gen/ has 249 files and no "unparsed")
uv run python -m ktide.train_data.reasoning_qa generate --workers 6
ls data_private/train/assignment_v1_7_reason/gen | wc -l

# 2. finish verification (repeat until verify/gen__* count == gen count)
CODEX_HOME=~/.codex-urp uv run python -m ktide.train_data.reasoning_qa verify --workers 5

# 3. build arm B data, then arm C (C is trimmed to B's row count)
uv run python -m ktide.train_data.reasoning_qa build          # -> qa.jsonl + summary.json
uv run python -m ktide.train_data.reasoning_qa build-control  # -> paraphrase_control/qa.jsonl
```

Check `summary.json` before going on: rows about 3,600–4,200; yes/no over all training data
equal (partners fill the gap); calculation about 5%; filter counts plausible. Record the numbers in §5.
`build` refuses to overwrite; to rebuild, move the old `qa.jsonl` aside first (never delete results).

```bash
# 4. bundle (same file list as adaptive_v1 plus the two v1.7 files), upload, pin the SHA
T=data_private/train
uv run python -m ktide.colab_bundle --tag reason_v1_7 --with-gold --allow-unseen \
  --train $T/assignment_v1_4/qa.jsonl $T/assignment_v1_4/extra.jsonl $T/assignment_v1_4_cov/qa.jsonl \
          $T/assignment_v1_5_matrix/qa.jsonl $T/assignment_v1_6_jc/qa.jsonl \
          $T/assignment_v1_7_reason/qa.jsonl $T/assignment_v1_7_reason/paraphrase_control/qa.jsonl \
  --extra data_private/research/adaptive_v1/dev_refs.json
# split_check must pass; upload data_private/colab/ktide_bundle_reason_v1_7.zip to
# HunBot/K-TIDE-Dataset bundles/, then replace "__SHA__" in notebooks/2026-12-11/reason_v1_7.ipynb
# (generator: data_private/research/reason_v1_7/scripts/mknb_v17.py <out.ipynb>, set BUNDLE_SHA256)
uv run pytest -q && uv run ruff check src tests   # then commit (push only when the user asks)
```

5. Pod: follow `RUNPOD.md` → "사고 유형 보강 v1.7 실험": smoke, then arms B and C in sequence
   (about 1.5 h per arm on an A40, estimate).
6. Mac: import both result ZIPs (`ktide.train.select import ... --experiment reason17B|C`), judge
   Dev with `ktide.evalset.score <run> --backend claude --split dev --skip-rubric --repeats 1`, pick
   one checkpoint per arm by Dev (paired bootstrap).
7. For the picked B and C checkpoints and A0: answer the user's Basic 120 and Challenge 100 sets
   (`My-TEST/`, private, never bundled or trained on) with `ktide.generate --questions-file ...`
   (questions files: `data_private/research/adaptive_v1/{mytest,challenge100}_questions.json`;
   Colab T4 preferred by the user, local CPU also works), judge with
   `data_private/research/reason_v1_7/scripts/judge_mytest.py <run>` and compare with
   `analyze_mytest.py`. A0 answers already exist under `runs/probe/{mytest,chal}_lr3e-5_cooldown_e6/`.
8. Decision rule (§4): B replaces A0 if P(B > A0) ≥ 0.9 on Basic + Challenge (220 items, Claude
   judge, correct rate) and Gold does not drop. Report B vs C to separate diversity from quantity.
   Judge Gold and test_unseen once, for the chosen model only.

## 7. State at 2026-12-12 ~00:30 (Claude usage limit reached)

- All 249 concepts generated and Codex-checked.
- First build was rejected and moved to `rejected_build_cos085/`: an e5 cosine threshold of 0.85 left
  27 rows. Recalibrated to 0.90. At that threshold, unrelated question pairs have a median of 0.79,
  and known paraphrases have a 5th percentile of 0.896.
- Calculation rows are exempt from the cosine guard, because the same formula with different numbers
  is not a leak. A calculation row is dropped only when its numbers match the nearest eval question.
  The generator now makes 8 rows per formula type, which keeps calculation at about 5%.
- The build at 0.90, before these fixes, gave B = 2,073 rows. Yes/no over all training data was
  770:1020 with every partner used, so a `truths` stage was added: independent true claims for the
  concepts with the most "아니다" rows. Pilot quality was good.
- Unfinished, because Claude calls failed (usage limit):
  - `truths`: 9/40 chunks made, all 9 Codex-checked.
  - Extended `paraphrase --n 6500`: 183 of ~250 chunks; extra sources are limited to those with
    cosine < 0.90.
- Resume both (they skip existing files), then rebuild:
  `truths --workers 5` → `CODEX_HOME=~/.codex-urp verify` → `paraphrase --n 6500 --workers 5` →
  `build` → `build-control`. Before bundling, check: yes/no is about 50:50, calculation is about 5%,
  and C reaches B's row count. Then do the bundle steps in §6.

## 8. Final data, 2026-12-12 ~03:00 (ready for RunPod)

Steps after the usage limit reset:
- `truths` finished all 40 chunks (394 true claims). Codex check: ok 319, fix 71, reject 4.
- `paraphrase --n 6500` finished. It produced 219 chunks (5,469 sources), with none unparsed. That
  is every source below the eval cosine guard.

**Borderline yes/no rows.** Only 125 of the 390 usable true claims survived the build. The e5
cosine guard removed 263 of them; their median similarity to the nearest eval question was 0.911.
A hand-read of the pairs showed:
- in 0.90–0.93, different claims on the same topic;
- in 0.93–0.95, a mix that included the same claim reworded or with yes/no flipped;
- at 0.95 and above, near-copies.

Short yes/no questions score high on question form alone, so the guard was changed for judgment
rows only:
- rows at 0.93 and above are always dropped;
- rows in [0.90, 0.93) are kept only if a new `leakcheck` stage says "different". In that stage
  Claude (effort high) reads each row against its nearest eval question and answers "same" when in
  doubt. Rows with no verdict are dropped.

| Arm | Band rows | Different | Same |
|---|---|---|---|
| B | 506 | 278 | 225 |
| C | 224 | 110 | 112 |

The same rule is applied to C's judgment paraphrases. A hand-read of 15 "different" verdicts in B
found topic overlap only (same subject, different claim).

**Calculation.** The guard against near-copies of other new rows (`new_dice`) removed most
calculation rows. One template with different numbers looks like a near-copy, but it is a different
problem. Calculation rows are now exempt from `train_dice` and `new_dice`. Exact duplicates, eval
character dice and the same-numbers guard still apply. The generator makes 10 rows per template:
150 candidates, 113 kept.

**Arm C top-up.** With the band rule, C had 2,394 rows, short of B's 2,525. A `paraphrase2` stage
wrote a second, differently worded paraphrase for 250 existing rows. Each source's question has
eval cosine below 0.88, and the new wording must differ from the first paraphrase. These rows get
qa_id `pc2-…`; 210 of them are in the final C.

**Final data:**

| | B (v1.7 reasoning) | C (paraphrase control) |
|---|---|---|
| Rows | 2,525 | 2,525 |
| Mean answer eojeol (max) | 21.5 (34) | 16.9 (30) |
| Yes/no over all training data | 1,069 : 1,069 | 734 : 1,268 |
| Calculation | 113 (4.5%) | — |
| Concepts covered | 249 (min 4, median 17 per concept) | — |
| Exact question overlap with the other arm | 0 | 0 |

B by type: why 363, compare 254, limit 262, apply 307, formula 146, judgment 676, what-if 243,
synthesis 122, definition 39, calculation 113. Concepts per row: 1 → 1,094, 2 → 894, 3 → 537.

C cannot add new true claims, because it only re-expresses existing rows, so its yes/no ratio stays
near the original. Comparing B with C therefore tests the whole v1.7 package: thinking types,
yes/no balance and calculation, against the same number of re-expressed rows. It does not isolate
thinking-type diversity alone.

Superseded builds were moved aside, not deleted: `rejected_build_pre_truths/`,
`rejected_build_pre_leakcheck/`, `rejected_build_leak_pending/` and `rejected_build_calc_dice/`.

**Bundle and next steps.**
- `ktide_bundle_reason_v1_7.zip`: 90 files, `split_check` passed, sha256 `8b6ec183…628ee`.
- Uploaded to HF `bundles/`, and the SHA is pinned in `notebooks/2026-12-11/reason_v1_7.ipynb`.
- Next: RunPod, arms B and C (`RUNPOD.md`), then the evaluation steps 6–8 in §6.

## 9. Result: B does not replace A0 (2026-12-12)

Training (one A40, 06:41–10:25 UTC for both arms, same recipe as A0):

| | e1 | e2 | e3 | e4 | e5 | e6 | e7 | e8 | e9 | e10 |
|---|---|---|---|---|---|---|---|---|---|---|
| B | 0.2750 | 0.2992 | 0.3040 | 0.3075 | 0.3028 | 0.3090 | 0.3042 | 0.3117 | **0.3150** | 0.3111 (cooldown) |
| C | 0.2667 | 0.3002 | 0.3025 | 0.3015 | 0.3051 | 0.3086 | 0.3024 | 0.2975 | **0.3134** (cooldown) | |

Proxy (Dev) per epoch; A0 peaked at 0.3166.

Claude judge (Opus 5.5, reference + key points). Dev picked one candidate per arm (B e9, C e9).
Counts are correct answers; P is the paired bootstrap probability of beating A0 (10,000 resamples).

| Set | A0 | B e9 | P(B>A0) | C e9 | P(C>A0) |
|---|---|---|---|---|---|
| Dev (156) | **99** | 95 | 0.16 | 92 | 0.04 |
| Gold (120) | **60** | 46 | 0.01 | 53 | 0.09 |
| test_unseen (50) | 28 | **29** | 0.59 | 27 | 0.24 |
| Basic (120) | **58** | 53 | 0.19 | 52 | 0.13 |
| Challenge (100) | **15** | 13 | 0.28 | **15** | 0.45 |
| Basic + Challenge, partial = 0.5 | **104.5** | 94.0 | 0.05 | 96.5 | 0.11 |

Decision rule (§4): B replaces A0 only if P(B > A0) ≥ 0.9 on Basic + Challenge and Gold does not
drop. Neither condition holds; A0 stays the submission candidate.

Reading:
- Adding 2,525 rows lowered scores in both arms, B and C alike. Gold fell most in B (−14).
- B is not better than C on the diagnostic sets, which were written to target the new
  thinking types. In this setup, the v1.7 thinking-type rows did not transfer to those questions.
- Possible causes (not tested): the new rows dilute the existing answer style, since B answers
  average 21.5 eojeol and C answers 16.9; the longer runs (B best at e9 vs A0 e6) add
  forgetting; or 1.5B capacity limits how much reasoning-form data helps.
