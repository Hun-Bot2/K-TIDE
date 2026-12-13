# K-TIDE

Korean Terminology-aware Instruction Tuning with Domain Enrichment.

`Qwen/Qwen2.5-1.5B-Instruct`를 SFT로 Fine-tuning하여 강의 범위의 한국어 NLP/ML 질문에 답하는 모델을 만든다.
답변 조건은 한국어, **공백 기준 40어절 이하**, 최종 답만 출력하는 것이다. 전문 용어는 영어 원어(SFT, Embedding 등)로 쓴다.
K-TIDE는 모델 구조가 아니라 데이터 구축과 Fine-tuning 방법론의 이름이다.

## Base Model vs 현재 모델 (A0)

- **Base:** `Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa79`, 수정 없음.
- **A0:** adaptive_v1 `lr3e-5_cooldown_e6`.
  - 학습: 과제 QA 9,153행, Full Fine-tuning, lr 3e-5, task-metric early stopping, 1 epoch LR cooldown.
  - 원본 Tokenizer와 Chat Template, 원본 `generation_config.json`(byte-copy)을 유지한다.
- **추론:** 두 모델 모두 평가 노트북의 `load_model`·`answer_questions`를 그대로 실행한다. greedy, `max_new_tokens=128`.

### 정답 수 (Claude Opus 5.5 reference judge, correct / partial / incorrect)

| 평가셋 | n | Base | A0 | 차이 (95% CI) |
|---|---:|---:|---:|---:|
| Dev | 156 | 4 (2.6%) | **99 (63.5%)** | +95 (83–107) |
| Gold QA | 120 | 10 (8.3%) | **60 (50.0%)** | +50 (39–62) |
| test_unseen | 50 | 2 (4.0%) | **28 (56.0%)** | +26 (19–33) |
| Basic (진단용) | 120 | 18 (15.0%) | **58 (48.3%)** | +40 (27–52) |
| Challenge (진단용) | 100 | 2 (2.0%) | **15 (15.0%)** | +13 (6–21) |

partial을 0.5점으로 친 점수(0–1)는 다음과 같다.

| 평가셋 | Base | A0 |
|---|---:|---:|
| Dev | 0.18 | **0.75** |
| Gold QA | 0.25 | **0.66** |
| test_unseen | 0.21 | **0.69** |
| Basic | 0.33 | **0.59** |
| Challenge | 0.15 | **0.34** |

- 차이의 95% CI는 같은 문항끼리 짝지은 paired bootstrap(10,000회)으로 구했다. 다섯 평가셋 모두 P(A0 > Base) ≥ 0.999이다.
- 모든 평가셋은 학습 데이터와 분리되어 있다. 문자 3-gram Dice와 Embedding cosine으로 근접 중복을 걸렀다.
- **Dev는 checkpoint 선택에 반복 사용했으므로 A0에 유리하게 편향되어 있다.** 모델 선택에 쓰지 않은 Gold QA와 test_unseen이 더 공정한 비교다.
- Basic과 Challenge는 진단 전용이며 학습에 쓰지 않는다. Challenge는 비교, 다개념 종합, 계산, 오개념 판별 같은 사고형 문항이다.

### 평가 노트북의 rubric 채점 (Accuracy, Relevance, Constraints, 각 1–5점)

참조 답 없이 평가 노트북의 Judge Prompt로 Claude가 1회 채점했다.

| 질문 묶음 | n | Base 평균 | A0 평균 | Base 만점 문항 | A0 만점 문항 |
|---|---:|---:|---:|---:|---:|
| 공개 질문 A | 10 | 2.93 | **4.57** | 0 | **6** |
| 공개 질문 B | 11 | 3.45 | **4.64** | 1 | **9** |

- n이 작고 Judge 노이즈가 크다. 같은 답을 다시 채점하면 평균이 0.15 정도 움직였다.

### 형식 지표 (540문항, 규칙 기반)

| 지표 | Base | A0 |
|---|---:|---:|
| 40어절 이하 준수율 | 88.3% | **100%** |
| 평균 어절 수 | 19.0 | 16.0 |
| 128 토큰 한도에 걸려 잘린 답 | 42 | **0** |
| 한자 섞인 답 | 11 | **0** |
| 존댓말 답 | 444 | **0** |

### 측정 조건

- A0의 540문항 답변은 RunPod A40(CUDA FP16)에서, Base 답변은 로컬 CPU(FP32)에서 생성했다.
  Base는 공개 질문 11개에서 두 환경의 답이 byte 단위로 같았다(`docs/progress/P1_baseline_B0.md`).
- Judge는 LLM이므로 절대 점수가 아니라 두 모델의 상대 비교로 읽어야 한다.
- 문항, 참조 답, 모델 답변 원문은 비공개이고, 이 저장소에는 집계 수치만 둔다.

## 문서

- [`TECHNIQUES_REPORT.md`](TECHNIQUES_REPORT.md): 지금까지 시도한 기법과 결과 전체 (평가 체계, 데이터, 학습, 기법별 판정)
- `docs/progress/`: 단계별 진행 기록
- `docs/decisions/`: 결정 기록(ADR). ADR-0001은 `generation_config.json` byte-copy 규칙이다.
- `AGENTS.md`: 저장소 작업 규칙

## 사용법

```bash
uv sync
uv run pytest -q
uv run python -m ktide.generate --model-dir <dir> --condition <ID>
uv run python -m ktide.evalset.score <run_dir> --backend claude --split gold_qa --skip-rubric --repeats 1
```
