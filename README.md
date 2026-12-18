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

## Full Fine-tuning vs 고랭크 LoRA (2026-12-19)

최종 모델 K-TIDE Soup은 Full Fine-tuning 모델 세 개의 가중치 평균이다. 세 모델 모두 48GB GPU(A40)에서 학습했다. Full FT는 기울기와 Adam 상태만 계산해도 18.5GB(1.54B × 12바이트)라 16GB GPU에 들어가지 않는다.
제출 뒤에 질문 하나를 확인했다. **16GB GPU(T4) 메모리 안에서 LoRA로도 같은 수준이 나오는가?**

### 설정

같은 데이터(23,473행), 같은 출발점(원본 Qwen2.5-1.5B-Instruct), 같은 8 epoch에서 학습 방법만 바꿨다.

| | K-PA@8 (Full FT) | K-LoRA256 |
|---|---|---|
| 학습 파라미터 | 전체 1.5B | LoRA 어댑터만 (rank 256, α 512, 모든 linear 층), 원본 가중치 고정 |
| 학습률 | 3e-5 고정, 마지막 epoch만 선형 cooldown | 1e-4, cosine 감소 |
| 정밀도 | BF16 | FP16 (T4는 BF16 미지원) |
| GPU 메모리 | 최대값 기록 없음 (48GB A40에서 학습). 기울기+Adam 상태 계산값 18.5GB | 프로세스 메모리를 15,000MiB로 제한. 실제 최대 할당 **10,706MiB** (기울기+Adam 계산값 3.5GB) |
| 학습 시간 (A40, `train_runtime` 합, 평가 제외) | 11,462초 | 9,402초 |

### 결과 (Dev3 dev 1,330문항, 같은 Claude 채점기)

| 모델 | 완전정답 | 부분정답 | 점수 (0/1/2 합) |
|---|---:|---:|---:|
| K-RF | 285 | 380 | 950 |
| K-PA@8 (Full FT) | 354 | 419 | 1,127 |
| **K-LoRA256** | **391** | 379 | 1,161 |
| K-TIDE Soup (Full FT 3개 평균, 최종) | 411 | 394 | 1,216 |

- 완전정답 부호검정 결과, K-LoRA256은 K-PA@8보다 유의하게 높았다(157승 120패, p = 0.030).
- K-TIDE Soup과는 유의한 차이가 없었다(126승 146패, p = 0.25). Soup이 숫자로는 앞서므로 최종 모델은 그대로 둔다.
- K-LoRA256은 용어 회상, 비교, 이유 설명 유형에서 Soup과 같거나 조금 높았다. 정의, 나열, 응용 유형에서는 낮았다.

### 학습 비용 (같은 A40 GPU, `train_runtime` 합, 평가 제외)

| | 학습 횟수 | 필요 GPU 메모리 | 학습 시간 | Dev3 dev 완전정답 |
|---|---:|---|---:|---:|
| K-TIDE Soup | 3회 (K-RF 3,449초 + K-PA 11,462초 + K-CFT 4,435초) + 가중치 평균 | 48GB A40 (16GB 초과, 계산값) | 19,346초 (5.4시간) | 411 |
| K-LoRA256 | 1회 | 16GB 이내 (최대 10.7GB) | 9,402초 (2.6시간) | 391 (Soup과 차이 유의하지 않음, p = 0.25) |

- 학습 1회짜리 LoRA가 Full FT 학습 3회를 합친 모델과 통계적으로 구분되지 않았다. GPU 시간은 약 절반이고, GPU 메모리는 16GB 이내였다.
- Soup의 K-CFT는 4 epoch를 학습한 뒤 epoch 1을 골랐다. 1 epoch만 학습하면 1,118초(실측)이므로 Soup을 다시 만드는 데 드는 시간은 16,029초다.
- 두 모델 모두 같은 23,473행 데이터를 썼다. 데이터 구축 비용은 위 표에 들어 있지 않다.

### 한계

- **방법만 바꾼 비교가 아니다.** K-PA@8과 비교하면 학습률 일정(고정+cooldown vs cosine)과 정밀도(BF16 vs FP16)도 달랐다.
- **이전 실험과 결과가 반대다.** 906행, LoRA rank 16 조건에서는 LoRA가 Full FT에 졌다(Dev 156문항 정답 6 vs 24, p = 0.001). 23,473행, rank 256에서는 반대로 나왔다. 두 조건 사이의 어느 요인이 결과를 바꿨는지는 따로 실험하지 않았다.
- **T4에서 직접 학습하지 않았다.** 학습은 A40에서 했고, 메모리만 16GB 아래로 제한했다. T4 학습 시간은 GPU 성능 비율(T4가 A40의 1/2.5–1/4)로 계산한 추정치 6.5–10.5시간이다.
- **평가 조건이 하나다.** 평가셋 1개(Dev3 dev), 채점기 1개(Claude), 시드 1개다. epoch별 체크포인트를 저장하지 않아 epoch 8 외의 시점은 평가하지 못했다.
- validation loss는 epoch 1 이후 계속 올랐다(0.88 → 1.16).
- K-LoRA256 학습 중 몇 분 동안 같은 GPU에서 다른 추론 테스트가 함께 돌았다. 9,402초는 단독 실행보다 약간 길 수 있다.

## 추론 시점 실험: 계산기 tool calling과 MBR (2026-12-19)

계산 문제는 최종 모델의 가장 약한 유형이다(Dev3 dev 계산 102문항 중 완전정답 13).
틀린 89문항을 원인별로 나누면 개념 37, 식 세우기 31, 산술 15, 미완성 6이었다.
학습을 더 하지 않고 추론 단계에서 두 가지를 시험했다.

| 실험 | 방법 |
|---|---|
| V3 tool calling | Soup에서 1 epoch 이어 학습(Full FT, lr 1e-5, 8,004행 = 계산기 호출 행 2,004 + 기존 데이터 6,000, A40 743초). 모델이 `calculate(expression)`을 호출하면 안전한 수식 계산기(AST, eval 없음)가 값을 돌려준다. 형식이 틀리면 도구 없이 다시 생성한다 |
| V2 MBR | Soup에서 샘플 5개(temperature 0.7, top-p 0.9)를 뽑고, 서로 글자 3-gram이 가장 많이 겹치는 답을 고른다 |

### 결과 (Dev3 dev 계산 102문항, 같은 Claude 채점기)

| 모델 | 완전정답 | 부분정답 | 점수 |
|---|---:|---:|---:|
| K-TIDE Soup (greedy) | 13 | 5 | 31 |
| V3 tool calling | 7 | 3 | 17 |
| V2 MBR | 15 | 5 | 35 |

- V3 vs Soup: 1승 7패(p = 0.070). 개선 근거가 없다.
- V2 vs Soup: 7승 5패(p = 0.77). 차이가 없다.
- 두 실험 모두 채택하지 않았다. 계산 외 유형은 채점하지 않았다.

### V3: 계산기를 불렀지만 결과를 쓰지 않았다

- 계산 문제 102개 중 101개에서 계산기를 호출했다. 호출 형식은 148회 중 135회(91%) 올바랐다. 계산이 아닌 문제에서도 47회 호출했다.

| 계산 문제에서의 행동 | 문항 | V3 완전정답 | 같은 문항의 Soup |
|---|---:|---:|---:|
| 계산기 결과를 최종 답에 씀 | 33 | 7 | 7 |
| 계산기 결과를 무시함 | 63 | 0 | 4 |
| 형식 오류로 도구 없이 재생성 | 5 | 0 | 2 |
| 호출 안 함 | 1 | 0 | 0 |

- 결과를 쓴 경우와 무시한 경우의 정답률 차이는 유의했다(Fisher p = 0.0004).
- 결과를 써도 33문항 중 7문항만 맞았고, Soup과 같았다. 계산기는 산술만 고친다. 오답 대부분은 식을 세우는 단계에서 생겼다.

### V2: 샘플이 서로 다른 답을 냈다

- 샘플 5개의 최종 숫자가 2개 이하로만 일치한 문항이 102개 중 51개였다. 5개 모두 같은 문항은 17개였다.
- 샘플 하나의 정답률이 낮으면 다수결이나 중심 선택은 흔한 오답을 고른다. 또 글자 일치도는 정답 여부가 아니라 표현의 흔함을 잰다.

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
