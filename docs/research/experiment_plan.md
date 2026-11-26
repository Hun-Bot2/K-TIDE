# 실험 계획: 데이터 선별과 학습 규모

작성 2026-11-26. 설계 단계이며 실행하지 않았다. 선별 후보 규모는 `dataset_audit.md`의 실제 분석 결과로 정했다(§2).
근거 표기는 `training_pipeline.md`와 같다([L-n] 논문, [A] 데이터 감사, [E] 우리 실험).

## 1. 고정하는 것 (통제 변수)

- 시작 모델 `Qwen2.5-1.5B-Instruct`, 원본 tokenizer·chat template, 평가와 같은 system prompt.
- LoRA r16·α32·all-linear, AdamW lr 1e-4, cosine, warmup 3%, 유효 배치 32, max_len 256, FP16, 같은 워크스테이션 GPU.
- 도메인 QA 294개(M2 형식: 영어 용어 보존) = 학습 280 + 검증 14. 검증 14개는 M1·M2와 같은 항목으로 **고정**하고 공개 행은 모두 학습에 쓴다(지금 코드는 합친 전체에서 5%를 떼므로 실행 전 수정 필요).
- 평가: dev 156문항으로만 선택. test_seen·test_unseen은 최종 1회. 평가 조건(노트북, FP16 greedy, Judge 프롬프트)은 바꾸지 않는다.
- Unseen 개념 25개: 선별 실험(연구 트랙)의 학습 데이터에서 **매칭된 행까지 모두 제외**한다. 과제 제출 모델은 평가 프로토콜대로 모든 개념으로 학습할 수 있고, 그 경우 test_unseen은 그 모델의 일반화 측정이 아니라 단순 정확도로만 해석한다.

## 2. 실험군

**순서: 선별 방법 비교(같은 수량·예산) → 이긴 방법으로 규모 실험.** 상세 설계와 선별 타당성 검증은 `selection_validation.md` §2·§3.

### 2.0 단계 1: 선별 방법 비교 (공개 500행, 같은 토큰 예산)

| Experiment | Domain QA | Public QA | 선별 |
|---|---:|---:|---|
| Domain Only | 294(280+14) | 0 | — |
| Random | 294 | 500 | 같은 후보 풀·품질·재작성·검증 통과 행에서 무작위 |
| Keyword | 294 | 500 | CKU 용어 매칭 + BM25 순위 |
| Semantic | 294 | 500 | 질문 임베딩과 CKU 카드·도메인 질문의 최대 코사인 순위 |
| Proposed | 294 | 500 | Keyword ∪ Semantic → Gold 개발 세트로 정한 임계 → 개념 × 유형 층화 |

### 2.1 단계 2: 규모와 결합 방식 (단계 1의 승자 기준)

규모는 공개 QA 행 수(`data_v2_plan.md` §5).

| Experiment | Domain QA | Public QA | 선별 | 목적 |
|---|---:|---:|---|---|
| Baseline (M0) | 0 | 0 | — | 기준(완료) |
| Domain Only (M2 data-v1) | 294 | 0 | — | 기준(완료) |
| Public Only | 0 | 500 | targeted | 공개 데이터 단독 효과 |
| Selected S | 294 | 250 | targeted | 규모 곡선 |
| Selected M | 294 | 500 | targeted | 규모 곡선, H1·H2 |
| Random M | 294 | 500 | random(같은 원천 풀, 같은 필터·재작성 후 무작위) | H2 대조군 |
| Selected L | 294 | 1,000 | targeted | 규모 곡선, 포화 |
| Selected XL | 294 | 2,000 | targeted | L까지 곡선이 오를 때만 |
| Sequential M | 294 | 500 | targeted | Mixed vs Sequential |
| Equal-token S / L | 294 | 250, 1,000 | targeted | 같은 토큰 예산(H5) |

- S ⊂ M ⊂ L ⊂ XL(중첩): 같은 순위 목록의 앞부분을 쓴다.
- Random M은 Selected M과 **같은 후보 풀·같은 품질 필터** 뒤에서 무작위로 뽑는다(선별 기준 효과만 분리).
- 규모는 `data_v2_plan.md` §5: **S 250, M 500, L 1,000, XL 2,000**(XL은 L까지 곡선이 오를 때만). 초기 후보 4,000은 감사 결과로 제외했다.

## 3. 같은 epoch vs 같은 토큰 예산

| 비교 | 고정 | 달라지는 것 | 무엇을 검증 |
|---|---|---|---|
| 같은 epoch(기본 3) | epoch | 업데이트 횟수, 본 토큰 수가 데이터와 함께 증가 | 실무적 총효과("데이터를 더 넣고 같은 레시피로 학습하면?") |
| 같은 토큰 예산 | 답변 토큰 × epoch(예: Selected L 3 epoch의 토큰 수) | 작은 데이터는 더 많이 반복 | 새 예시의 가치(다양성·커버리지) vs 반복 학습. 업데이트 횟수가 거의 같아 학습량 효과가 빠진다 |

같은 epoch에서만 규모가 이기면 학습량 효과일 가능성이 크고, 같은 예산에서도 이기면 데이터 자체의 이득이다.

## 4. 평가 지표

| 구분 | Metric | 정의 |
|---|---|---|
| 정확성 | Answer Correctness | 정답 기반 Judge(정답 1, 부분 0.5) 평균, 엄격 정확도, 루브릭 accuracy |
| 강건성 | Paraphrase Accuracy | 같은 개념의 다른 표현 문항(평가셋 `variant_group`, 표기 형태 ko/en/abbr/mixed) 정확도와 그 최저값 |
| 일반화 | Unseen Concept Accuracy | test_unseen(학습에서 제외한 25개념) 정확도 — 최종 평가에서만 |
| 제약 충족 | Constraint Satisfaction | 1~2문장·30어절 동시 충족률, 루브릭 constraints |
| 데이터 | Coverage, Diversity | 학습 데이터가 다루는 CKU 개념 수, 개념×유형 엔트로피(진단용 NovelSum[L-7]) |
| 학습 | Train/Val loss | W&B 실시간 |
| 비용 | Training time, GPU hours, Judge 호출 수 | run config |
| 효율 | Accuracy gain per GPU hour | (정확도 − Domain Only) / GPU 시간 |

차이 판정은 `judge_uncertainty.md` §4.4(paired CI가 0 제외, MDE 미만은 "검출하지 못함").

## 5. 종료 기준

- Selected M이 Domain Only보다 paired CI로 낫지 않고 Random M도 그렇다면: 공개 데이터 방향을 멈추고 도메인 데이터 품질(비교형 QA 등) 개선으로 돌아간다.
- 규모를 한 단계 올린 이득이 MDE(reference score 약 0.07, Judge total 약 0.20) 미만이면 그 단계에서 멈춘다(포화).
- 마감 일정: 12/10 점검(`goals_and_timeline.md`)까지 최종 후보가 없으면 그때까지의 최고 dev 모델로 제출 준비.

## 6. 예상 비용

| 항목 | 단위 비용(관측/추정) | 비고 |
|---|---|---|
| 학습 | M1·M2 294개 3 epoch: 17~19초(관측, RTX 5000 Ada) | 데이터 규모에 거의 비례한다고 가정(미검증) |
| 답변 생성 | dev 156문항 수 분(관측) | 규모와 무관 |
| Judge 채점 | run당 Codex 약 16회 호출(156문항 ÷ 20 × 2종) | 주 비용. 실험군 9개 × 1회 |
| 공개 데이터 재작성·검증 | L 1,000행 기준 약 200회 호출(10행씩 작성·검증) | 후보 대부분이 형식 부적합(감사 §3)이라 전부 재작성 |
EOF
echo ok