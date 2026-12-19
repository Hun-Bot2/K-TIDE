# v1.8: reason first, conclusion last (2026-12-14)

Aggregate numbers only. Questions, references and model answers stay private.

## Why

- The professor said the hidden 10 questions are deliberately hard: multi-concept questions and math. The ceiling everyone hits is on the public score.
- On the user's Challenge set, A0 scored 0/20 on calculation.
  - Its answers state the value first and only then do the computation, often correctly ("0.6이다. … 2/3").
  - Under greedy decoding, the answer is committed before the work is written.
  - The verdict-first rule causes the same problem on yes/no questions: one answer opened with "그렇다" and then gave a reason for "아니다".
- The professor's judge and system prompt also require answers of 1–2 sentences.

## Data (`data_private/train/assignment_v1_8/`, bundle sha `a20a9c51…`)

- **A0 rows, rewritten** to "reason. 따라서 conclusion.":
  - 1,980 verdict rows and 335 calculation rows were converted.
  - 188 rows were dropped because they were longer than 2 sentences.
- **Calculation rows:** 419 new rows from 23 Python generators. 8 of the generator types are new.
  - All values are computed in code.
  - A row is dropped if its number set matches any eval or diagnostic question.
- **Public QA:** the 10 professor model answers plus 4 question paraphrases each. One row was removed because it was an exact Dev duplicate. This was a user decision.
- **Arm R** also gets 2,341 v1.7 reasoning rows, converted the same way.

## Arms (one 3×A40 pod, in parallel)

| arm | init | data | result |
|---|---|---|---|
| F | base | converted A0 data + calc + public | best proxy at cooldown e6 |
| R | base | F + converted v1.7 | best proxy at cooldown e5 (0.3071) |
| K | A0 | F data, lr 1e-5 | cooldown e3 |

## Results (Claude reference judge, correct answers; P = paired bootstrap P(new > A0))

| set | A0 | F cd_e6 | R cd_e5 | K best_e1 | K cd_e3 |
|---|---|---|---|---|---|
| Challenge 100 | 15 | 18 | **26** (P 0.97, CI +0..+22) | 19 | 13 |
| ├ calculation 20 | 0 | 3 | **9** | 4 | 3 |
| Basic 120 | 58 | 56 | **60** | 52 | 57 |
| Dev 156 | **99** | 94 | 96 | 94 | 91 |
| Gold 120 | **60** | – | 55 (P 0.19, CI −18..+8) | – | – |
| test_unseen 50 | 28 | – | **29** | – | – |
| Public 10, rubric (trained on) | 4.57 | 5.00 | 5.00 | 5.00 | 4.97 |
| Public 11, rubric (not trained on) | 4.64 | 4.64 | 4.52 | 4.73 | 4.73 |

Reading:

- **What helped calculation:** reason-first answers plus the v1.7 reasoning rows (R). On Challenge, calculation went from 0 to 9 and comparison from 6 to 10.
- **F did less:** F gained +3 on Challenge. F was not format-only: it also added calculation and public-question rows (see Arms), so the effect of the format alone was not isolated. (Correction note, 2026-12-19.)
- **Continued training from A0 (K) was mixed.** It gained on hard types but lost on Basic.
- **Rubric cost of verdict-last:** on a yes/no public question, the rubric judge took 1 relevance point because the verdict comes last.
- **Cost on simple items:** Gold −5 and Dev −3 are within noise, but both point down.
- A0's diagnostic answers re-generated on the A40 matched the earlier CPU answers on 217 of 220 items, so the old A0 verdicts were used as the baseline.
- All results come from one judge pass.
