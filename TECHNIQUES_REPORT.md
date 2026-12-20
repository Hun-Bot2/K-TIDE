# K-TIDE 기법 보고서: 시도한 방법, 결과, 공부 자료 (2026-11-24 ~ 2026-12-19)

> 0~8절은 2026-12-12 기준 기록이다. 12-14 ~ 12-19 후속은 [9절](#9-후속-요약-2026-12-14--12-19), 공부와 다음 단계 자료는 [10~12절](#10-공부-가이드-주제별로-우리가-한-것과-읽을-논문)에 있다.

작성 2026-12-12. 실행해서 기록된 수치만 쓴다. 문항, 참조 답, 모델 답변 원문은 넣지 않는다(집계 수치만).
출처: `docs/progress/*.md`, `docs/research/*.md`, `docs/decisions/`, 실험 로그
`docs/progress/reasoning_augmentation_v1_7.md`. 각 절 끝에 근거 문서를 적는다.

---

## 0. 요약

- **과제:** `Qwen/Qwen2.5-1.5B-Instruct`를 SFT로 Fine-tuning한다. 강의 범위의 한국어 NLP/ML 질문에
  40어절 이하로 답하는 **closed-domain QA 모델**을 만든다.
  - 추론은 교수님 노트북에서 greedy decoding(질문당 출력 1개)으로 고정된다.
  - 그래서 성능을 바꿀 수 있는 것은 **학습 데이터와 학습 절차**뿐이다.
- **현재 최고 모델 A0**(adaptive_v1 `lr3e-5_cooldown_e6`):
  - 학습: 9,153행 과제 QA, Full Fine-tuning, 학습률 3e-5, task-metric early stopping과 LR cooldown.
  - Claude Judge 정답 수: Dev 99/156, Gold 60/120, test_unseen 28/50, Basic 58/120, Challenge 15/100.
  - 원본 모델은 Dev 4/156, Gold 10/120, test_unseen 2/50, Basic 18/120, Challenge 2/100이다(2026-12-13 같은 Judge로 측정).
- **효과가 확인된 것**
  - LoRA에서 **Full Fine-tuning**으로 전환
  - validation loss 기준을 버리고 **과제 지표(Judge 정확도) 기준으로 모델 선택**
  - **질문 표현 다양화**(paraphrase, inversion)
  - **개념×의도(intent) 행렬 커버리지**
  - **LR cooldown**
- **효과가 없었거나 역효과였던 것**
  - LoRA로 학습 데이터를 암기시키기
  - 공개 ML/NLP 데이터셋으로 하는 1단계 지식 학습(효과가 오차 범위 안)
  - **v1.7 사고 유형 보강 데이터(+2,525행).** Dev·Gold·Basic에서 A0보다 낮았고(Gold −14), test_unseen은 B가 29 vs 28로 비슷했다. Challenge는 C가 A0와 같았다.

---

## 1. 문제 정의와 제약

| 항목 | 내용 |
|---|---|
| 모델 | Qwen2.5-1.5B-Instruct (decoder-only Transformer, 1.5B parameters), revision 고정 |
| 학습 방식 | Supervised Fine-Tuning (SFT). 대화 1턴: system + user(질문) → assistant(답) |
| 출력 조건 | 한국어, 공백 기준 40어절 이하, 최종 답만. 전문 용어는 영어 원어(SFT, Embedding 등) |
| 추론 조건 | 교수님 `answer_questions` 그대로: greedy decoding (`do_sample=False`, `num_beams=1`), `max_new_tokens=128` |
| 제출 조건 | 원본 Tokenizer, Chat Template, Special Tokens 유지. 비양자화 Full Model safetensors ZIP. 입력은 `MODEL_ZIP_URL`뿐 |
| 금지 | System Prompt나 Glossary를 Template에 주입하기, 추론 시 반복 샘플링(self-consistency 등) |

**ADR-0001 (generation config pinning).**
- transformers 4.57.1에서는 `generation_config.json`의 `transformers_version`이 4.50 이상이면, 호출자가
  넘긴 기본값 필드를 모델 파일 값으로 덮어쓴다.
- `save_pretrained`가 이 버전을 4.57.1로 다시 찍으면, 교수님의 greedy 설정이 **sampling(T=0.7, top_p=0.8)으로
  조용히 바뀐다.**
- 그래서 원본 파일을 **byte-for-byte로 복사**하고, 내보내기 단계에서 실효 디코딩 설정이 greedy인지 assert한다.
  오늘 받은 B/C 모델도 이 파일이 A0와 byte 단위로 같음을 확인했다.

근거: `docs/decisions/0001-preserve-original-generation-config.md`, `docs/progress/P1_baseline_B0.md`

---

## 2. 평가 체계 (Evaluation Protocol)

### 2.1 평가셋

| 평가셋 | 크기 | 용도 | 비고 |
|---|---|---|---|
| Dev (during_development) | 156 | 모델·checkpoint 선택 | 선택에 반복 사용되어 **낙관적 편향**이 있다 |
| test_seen / test_unseen | – / 50 | 최종 확인 | unseen = 학습 개념에서 뺀 25개념(연구 트랙). 과제 트랙은 전 개념을 학습 |
| Gold QA | 120 | 깨끗한 최종 확인 | 교수님 형식, 사용자 검토 완료(118 수용, 2 수정). 학습 질문과 문자 Dice 0.6 이상인 근접 중복 없음. 공개 QA와 같은 개념을 다루는 문항 15개 포함 |
| Basic (사용자 작성) | 120 | 진단 전용, 학습 금지 | 정의 42, 원리 41, 비교 15, 계산 16, 적용 6 |
| Challenge (사용자 작성) | 100 | 진단 전용, 학습 금지 | 심화 30, 비교 25, 3개념 종합 15, 계산 20, 참/거짓 오개념 10 |

모든 평가셋은 강의 개념 지도의 영역(D01–D10)으로 **층화 추출**(stratified sampling)했다.

### 2.2 채점: LLM-as-a-Judge

- **Reference-based judging:** 참조 답과 key point를 주고 correct / partial / incorrect를 판정한다.
  주 지표는 **strict accuracy**(correct 비율)이고, 보조 지표로 partial을 0.5점으로 친 점수를 쓴다.
- **Rubric judging:** 교수님의 Judge Prompt로 Accuracy, Relevance, Constraints를 1–5점으로 매긴다(참조 답 없음).
  초기(M0–A3)의 주 지표였다.
- **Judge 교체:** 처음에는 Codex(`gpt-6.2-sol`)를 썼다. Codex 사용 한도가 소진된 뒤 Claude Opus 5.5로 바꿨다.
  - 같은 Dev 답변 936개에서 두 Judge의 판정 일치율은 86.6%, **Cohen's κ = 0.78**이다.
  - run 순위의 **Spearman 상관은 1.0**이다.
  - 그래서 Claude 기준 수치끼리만 비교한다.
- **Judge 노이즈:** 같은 답을 두 번 채점하면 11문항 중 7문항의 점수가 바뀌었다(B0).
  - 그래서 문항 단위 쌍 비교를 쓴다.
  - 초기 오차 범위는 **계층적 bootstrap**(문항 × Judge 반복)으로 계산했다.

### 2.3 통계적 비교

- **Paired bootstrap resampling** (Koehn 2004): 두 모델의 문항별 정오 차이를 10,000번 재표본해 P(B > A)와 95% CI를 구한다.
- **Paired sign test**: diag v1 단계에서 사용했다.
- **채택 규칙:** P(new > A0) ≥ 0.9이고 Gold가 떨어지지 않을 때만 교체한다.
  여러 번의 선택에서 생기는 우연한 이득(winner's curse)을 줄이기 위한 보수적 규칙이다.

### 2.4 값싼 대리 지표 (Proxy Metric)

- **정의:** proxy = 0.5 · chrF(β=2, 문자 단위) + 0.5 · key-point bigram coverage
- **목적:** 학습 중 epoch마다 Judge를 부를 수 없어서 쓴다. Judge 판정에 대해 검증했다.
- **검증 결과:**

| 수준 | 결과 |
|---|---|
| run 수준 (표본 외) | Pearson 0.976, Spearman 0.943 |
| 문항 수준 (Dev) | AUC 0.85 |
| 문항 수준 (Gold, key point 없이 chrF만) | AUC 0.60 |

- **결론:** **run의 순위는 잘 맞히지만 개별 답의 정오는 잘 가리지 못한다.** 그래서 학습 중 결정에만 쓰고,
  최종 선택은 Judge와 bootstrap으로 한다.

### 2.5 오염 방지 (Decontamination / Train–Eval Isolation)

- **문자 3-gram Dice 계수:** 평가 질문과 0.6 이상(일부 단계 0.8)이면 학습에서 제외한다.
- **Dense embedding cosine** (multilingual-e5-small): 평가 질문과 0.90 이상이면 제외한다.
  - **보정 근거:** 무관한 질문 쌍은 중앙값 0.79이고, 알려진 paraphrase 쌍은 5백분위수가 0.896이다.
  - 처음 0.85로 두었더니 같은 주제 질문이 거의 다 걸렸다. 3,676개 이상의 후보 중 3,867개가 cosine 단계에서 걸렸고 27행만 남았다.
- **예/아니오 질문 경계 구간 [0.90, 0.93):**
  - 짧은 예/아니오 질문은 형식만으로 cosine이 높게 나온다.
  - 그래서 이 구간의 행은 Claude가 가장 가까운 평가 질문과 **같은 주장인지 판정**했다(이른바 same/different leak check).
    애매하면 "same"으로 처리하고, "different"인 행만 남긴다.
- **계산 문항:** 숫자만 다른 같은 공식은 유출로 보지 않는다. 가장 가까운 평가 문항과 **숫자 집합이 같을 때만** 제외한다.
- **번들 단계 `split_check`:** 실패하면 번들 생성을 중단한다. 사용자 진단셋(Basic/Challenge)은 번들과 학습에 넣지 않는다.

근거: `docs/research/evaluation_protocol.md`, `judge_uncertainty.md`, `statistics_primer.md`, v1.7 로그 §1·§7·§8

---

## 3. 지식 베이스 구축 (Knowledge Engineering)

| 단계 | 기법 | 결과 |
|---|---|---|
| P2 강의 코퍼스 감사 | PDF 텍스트 레이어 추출(Poppler), SHA-256 완전 중복 탐지, 정규화 페이지 정렬로 판본 비교, 페이지 유형 분류 | 34 PDF, 1,518쪽. 텍스트 추출 95.8% |
| P2d 정제 | 사용자 라벨 + 중복·반복 슬라이드 제거 | 학습 코퍼스 1,518 → 1,086쪽 |
| P2b/c 개념 지도 | 개념 추출과 통합, 영역 분류, coverage depth(core/supporting/mention), facet(정의·원리·한계 등) 채움 | 176 → 191개념. 정의 채움 19.9% → 79.6% |
| P2e CKU (Canonical Knowledge Unit) | 개념마다 정의·원리·목적·한계·오해·비교·공식을 구조화한 지식 카드. 근거 출처(`lecture`/`model_knowledge`)를 필드 단위로 표기 | 191개념, core answer 평균 12–13어절 |
| 교차 검증 (cross-model verification) | 작성자(Codex)와 다른 모델(Claude)이 인용 페이지를 대조해 검증 | correct 135, minor 55, incorrect 1. 수정 480건 반영(v2) |
| 시각 판독 (visual read) | 이미지·수식 페이지 270쪽을 직접 판독, 신뢰도 기록 | v2.1: 199개념(+8), 90개념 근거 보강 |
| P2g 교재 근거 (SLP grounding) | 교재 14개 장의 355쪽과 대조 | 177/199 근거 확인. 21필드 교정, 58필드 보강 → **CKU v3/v3.1** |

- 이후 모든 학습 데이터는 CKU v3.1을 **지식 근거**(grounding source)로 쓴다.
- 교사 모델이 쓴 지식은 `provenance: "llm_teacher"`로 강의 근거와 분리해 저장한다.

근거: `docs/progress/P2_*.md`, `P2e_canonical_knowledge.md`, `P2g_slp_grounding.md`

---

## 4. 학습 데이터 기법 (Data-centric 접근)

### 4.1 연구 트랙의 통제 데이터 (M1–M4)

- **설계:** 같은 질문 294개(167개념)에 답의 근거와 용어 표기만 바꾼 **2×2 통제 설계**다.
  - 근거: 강의 vs CKU
  - 용어 표기: 한국어 번역 vs 영어 원어
- **목적:** 지식 근거 효과와 용어 표기 효과를 분리해서 측정한다.
- **M1 결과**(LoRA, Dev, Codex):
  - 형식 지표는 크게 좋아졌다: 30어절 준수 0.79 → 0.97, 1–2문장 준수 0.78 → 1.00.
  - 정답 기반 점수는 0.218로 변화가 없었다. **소량 SFT는 형식(format)을 가르치지만 지식(knowledge)은 가르치지 못했다.**
  - 존댓말이 0.96 → 0으로 바뀌는 등, 답변 문체는 학습 답을 그대로 따랐다(**style imitation**).

### 4.2 과제 트랙 데이터 버전

| 버전 | 기법 | 행 수 |
|---|---|---|
| v1 → v1.2 | 교사(Codex) 합성: 교수님 공개 QA 10쌍을 형식 예시(few-shot format exemplar)로 주고, 199개념 × 유형(정의·원리·이유·한계/오해) + 비교·관계 쌍. 질문 표기는 한국어/영어/약어로 순환. Gold 보호(같은 개념×유형 조합 사전 제외, 3-gram 재생성). 층화 15% 표본 검증으로 오류율 8.1% → 4.4%(표기 규칙 수정) → 사용자 지정 용어 반영 | 906 |
| v1.3 augmentation | 질문 다양화(**paraphrase** 1,740), **inversion**(답 → 질문 역방향 187), CKU 미변환 필드 변환(176) | +2,103 |
| v1.4 alignment + coverage | 기존 답을 질문 형태에 맞춰 첫머리 정렬(answer–question form alignment, 2,961행 재작성), 한국어 용어 변형 1,517 추가. 비어 있던 유형 보강: 비교 136, 계산 126, 오개념 134 | 906 + 3,619 + 396 |
| v1.5 intent matrix | **개념 × 의도 행렬**: 정의·목적·원리·장점·한계·결과 6개 intent마다 짧은 정답 하나. Gold 쌍 72개 제외, 기존·평가 근접 중복 제거 | 2,956 |
| v1.6 judgment + calculation | 판단(예/아니오) 1,057행(yes 537 / no 520), verdict-first 답. 계산 219행은 39개 Python 생성기로 **프로그램 생성**(정답은 코드로 계산) | 1,276 |
| **v1.4–v1.6 합계 (A0 학습 데이터)** | | **9,153** |
| v1.7 reasoning types | 아래 §4.4 | +2,525 (B) |

### 4.3 공개 데이터와 교사 재작성 (Knowledge Distillation 계열)

- **1단계 지식 풀(stage-1 pool):** 공개 ML/NLP QA 20,000행을 **재작성 없이** 그대로 썼다.
  - 구성: 도메인 14.2K + 일반 한국어 5.8K.
  - 라이선스: 학습과 모델 공개를 허용하는 것만 썼다(Apache-2.0, MIT).
  - 필터: 문자 3-gram Dice로 평가 오염을 제거했다.
  - 방식: **2단계 학습**(sequential SFT). 1단계에서 지식을 학습하고 2단계에서 과제 형식을 복원한다.
- **교사 재작성 실험 (DistilQwen2.5의 black-box rewriting):**
  - 설계: 같은 4,979행을 원문(A4)과 GPT 재작성(A5)으로 **paired arm**을 구성했다.
  - Claude 재작성은 안전 분류기 오탐(무해한 ML 질문 배치의 약 70% 거절) 때문에 중단했다. 우회하지 않았다.
  - **데이터 준비까지 마쳤고, 학습·평가 결과는 없다.**
- **용어 구분:** 교사 모델이 logits를 주지 않으므로 white-box KD(logit matching)는 불가능하다.
  교사가 만든 텍스트로 학습하는 것은 **sequence-level distillation(= SFT on teacher outputs)**이다.

### 4.4 v1.7 사고 유형 보강 (2026-12-11 ~ 12)

**동기.** A0는 Challenge에서 15%에 그쳤다. 기존 데이터를 분석하니 사고 유형별 행이 크게 치우쳐 있었다.

| 유형 | 비중 | 해당 유형 행이 0인 개념 |
|---|---|---|
| 가정 (counterfactual) | 0.4% | 177/199 |
| 적용 (scenario) | 2% | 133 |
| 비교 | 2% | 65 |

예/아니오 답도 아니다:그렇다 = 63:37로 치우쳐 있었다(**label imbalance**). 실제로 진단셋에서 "아니다"로 시작하는
**편향**이 관찰됐다.

**생성 (grounded synthetic data generation).**
- Claude Opus 5.5가 개념마다 다음을 근거로 16행을 썼다: CKU 카드, 인용 강의 페이지 최대 5장, 관련 개념 최대 6개.
- 유형: 이유, 비교, 가정, 한계·반례, 적용, 2–3개념 종합, 수식 의미.
- 교사는 평가 문항을 보지 않는다.

**검증 (cross-model verification).**
- Codex가 같은 카드와 페이지로 ok / fix / reject를 판정했다. 결과는 ok 55%, fix 41%, reject 4%이다.

**예/아니오 균형.**
- **Minimal pair:** 기존 거짓 주장마다 짝이 되는 참 주장을 만들었다.
- **독립 참 주장(true claim):** 학생이 흔히 틀리게 부정하는 참 명제를 추가했다.
- 결과: 전체 학습 데이터 기준 yes:no = **1069:1069**.

**계산.**
- 공식 → 중간값 → 결과 형식이고, 값은 Python으로 계산했다. 113행(4.5%).

**규칙 필터.**
- 35어절 이하, 평서형 "~다", 예/아니오 질문은 verdict-first, 영어 용어, 출처 언급("강의에서") 금지.

**통제 실험 설계 (ablation).**
- **arm B:** 기존 9,153 + v1.7 2,525
- **arm C (quantity control):** 기존 9,153 + 같은 수 2,525행의 기존 문항 재표현
  - 목적: 데이터 양·학습 step의 효과와 사고 유형 구성의 효과를 분리한다.
  - **알려진 교란 요인(confound):** C는 새 참 명제를 추가할 수 없어 yes:no가 734:1268로 남는다.
    그래서 B와 C의 비교는 "사고 유형 + 균형 + 계산" 전체 패키지의 효과를 잰다.

근거: `docs/progress/assignment_training_data-v1.md`, `stage1_pool_v1.md`, `M1_*.md`, `M3_M4_*.md`,
`docs/research/rewrite_experiment.md`, v1.7 로그 §2–§8

---

## 5. 학습 기법

### 5.1 공통 설정

- **Loss masking (response-only loss):** 답변 토큰과 닫는 `<|im_end|>`에만 cross-entropy를 걸고, 나머지는 label −100으로 둔다.
- **Prompt 일관성:** 평가 노트북과 같은 system prompt를 학습에도 넣는다(train–inference consistency).
- **긴 예시 처리:** `max_len`을 넘는 예시는 자르지 않고 오류로 멈추거나, 데이터 단계에서 제외한다.
- **최적화:** AdamW, warmup.
- **배치:** gradient accumulation으로 effective batch 32. A40에서는 per-device 4 × accumulation 8이고, 8로 올리면 OOM이 났다.
  `expandable_segments` allocator를 썼다.
- **정밀도:** mixed precision FP16 AMP. T4는 BF16 판정 오류가 있어 FP16으로 고정했다.
- **재현성:** seed 42. 데이터 번들, 학습 데이터, 노트북은 **SHA-256으로 고정**했다.
- **재개 가능한 파이프라인:** 중단되면 기존 학습 기록을 옮기고 다시 시작한다.

### 5.2 연대별 학습 방식

| 시기 | 방식 | 핵심 설정 | 결과 |
|---|---|---|---|
| M1–M4, A1 | **LoRA** (PEFT) | r16, α32, all-linear, lr 1e-4, 약 108 step | 형식은 학습, 지식 정확도는 정체 (A1 Judge 정확성 약 2.5/5) |
| A2 / A3 | **2단계 학습**: 1단계 공개 풀 20K → 2단계 과제 QA | A2: 1단계 Full FT lr 1e-5 3 epoch. A3: 1단계 LoRA r256/α512 | A1 대비 정확성 +0.19 / +0.15. **95% CI가 0을 포함.** 1단계 eval loss가 epoch 3에서 상승(overfitting). A3는 Constraints가 유의하게 하락 |
| diag v1 | **Full FT vs LoRA**, 학습 길이 비교 (906행) | F2: Full FT lr 2e-5, 6 epoch (train NLL 0.01) | Dev 정답 F2 24 vs L1 6 (sign test p=0.001). LoRA 10 epoch(L4)는 9로 효과 없음. **validation loss/NLL이 최저인 설정이 Judge로는 최악** |
| fullft v3 | Full FT + v1.3 augmentation | AUG_e6: 2e-5, 6 epoch | Dev 53 vs F2 24 (p<0.0001; 실험 당시 채점. §6.1의 56은 Claude Judge로 다시 채점한 값이라 다르다). compute-matched AUG_e2는 33 |
| adaptive v1 → **A0** | **Adaptive full FT** (9,153행) | 아래 §5.3 | Dev 99, Gold 60, test_unseen 28 |
| v1.7 B / C | A0와 같은 레시피 + 2,525행 | 같음 | A0보다 낮음 (§6) |

### 5.3 Adaptive 학습 파이프라인 (`ktide.train.adaptive`)

- **Rung-based successive halving:**
  - 학습률 후보 {2e-5, 3e-5, 5e-5}를 각각 2 epoch 학습한다(rung).
  - 그다음 **bootstrap halving**으로 줄인다. 선두 arm이 P ≥ 0.9로 앞선 arm만 탈락시키고, 최대 2개를 남긴다.
    Hyperband와 Successive Halving 계열의 조기 탈락 방식이다.
- **Task-metric early stopping:** validation loss가 아니라 Dev proxy로 판단한다. patience는 2 epoch이다.
  - 근거: diag v1에서 validation loss는 epoch 2부터 올랐지만 과제 지표는 계속 올랐다.
    두 지표가 어긋나므로(**loss–metric divergence**) loss로는 고를 수 없다.
- **LR cooldown:** 멈춘 뒤 1 epoch 동안 학습률을 0까지 선형으로 줄인다. Warmup–Stable–Decay 스케줄의 decay 단계와 같은 형태다.
  - A0 arm에서 cooldown checkpoint가 cooldown 전보다 **Dev +13문항**이었다(CI 3–22).
- **후보 처리:** 상위 snapshot들을 제출 형식 ZIP으로 패키징하고, `unpack_model`로 검증한 뒤 평가 문항 540개에 답한다.
- **결과 관리:** 결과는 HF dataset repo에 올린다.
  - 최종 선택은 로컬 Judge와 bootstrap으로 한다.
  - Gold와 test는 고른 모델에만 한 번 채점한다(**holdout reuse 최소화**).

근거: `docs/research/training_pipeline.md`, `stage1_pool_v1.md`, v1.7 로그 §1·§9, diag·adaptive 실험 기록

---

## 6. 결과 정리

### 6.1 주요 모델 비교 (Claude Judge, 정답 수)

| 모델 | 학습 | Dev /156 | Gold /120 | test_unseen /50 | Basic /120 | Challenge /100 |
|---|---|---|---|---|---|---|
| 원본 Qwen | – | 4 | 10 | 2 | 18 | 2 |
| F2 (diag) | Full FT, 906행, 6 ep | 24 | 24 | – | – | – |
| AUG_e6 (fullft v3) | Full FT, +v1.3, 6 ep | 56 | 53 | 19 | – | – |
| **A0** (adaptive v1) | Full FT, 9,153행, lr 3e-5, cooldown e6 | **99** | **60** | 28 | **58** | **15** |
| B e9 (v1.7) | + 사고 유형 2,525행 | 95 | 46 | **29** | 53 | 13 |
| C e9 (v1.7 통제) | + 재표현 2,525행 | 92 | 53 | 27 | 52 | 15 |

- 초기 Codex Judge 수치(M0–A3, rubric 1–5점)는 Judge와 척도가 달라 이 표에 섞지 않았다.
- A0 vs AUG_e6: Dev +43 (CI 30–56), Gold +7 (P=0.83), test_unseen +9 (P=0.97).
- B vs A0: Basic+Challenge 220문항에서 P(B > A0) = 0.16. Gold −14 (P(B > A0) = 0.01). **채택 조건 미충족.**

### 6.2 기법별 판정

| 기법 | 판정 | 근거 |
|---|---|---|
| Full FT (vs LoRA) | **효과 있음** (906행, LoRA r16 조건) | diag v1, p=0.001. 23,473행, r256에서는 LoRA가 같은 데이터 Full FT보다 높았다(2026-12-19, `README.md`) |
| 긴 학습 + 과제 지표 기반 선택 (vs loss 기반) | **효과 있음** | loss 최적 설정이 Judge로는 열세 |
| 질문 표현 다양화 (paraphrase, inversion) | **효과 있음** | AUG_e6 vs F2. 단, 증강 설계를 Dev 실패에서 도출함 |
| 개념×intent 커버리지 확대 (v1.4–v1.6) | **효과 있음** (묶음 효과) | A0 vs AUG_e6. 학습 방식 변경과 함께 바뀌어 기여를 분리할 수 없음 |
| LR cooldown | **효과 있음** | 같은 arm에서 Dev +13 |
| 2단계 학습 (공개 ML/NLP 데이터셋 → 과제 QA) | 판정 불가 | 차이가 CI 안 |
| LoRA 암기 (10 epoch) | **효과 없음** | L4 vs L1 p=0.38 |
| 교사 재작성 (A4/A5) | 미실행 | 데이터만 준비 |
| v1.7 사고 유형 데이터 | **역효과** | Dev·Gold·Basic에서 A0 이하(Gold −14). test_unseen·Challenge는 비슷 |

---

## 7. 해석과 교훈

1. **이 과제는 closed-domain fact recall이다.**
   - validation loss와 NLL은 "참조 답 문구가 나올 확률"을 잰다. 질문 표현이 바뀌어도 사실을 꺼내는 능력은 재지 못한다.
   - 그래서 **model selection은 반드시 과제 지표로** 해야 한다(Goodhart 문제를 피하기 위해 proxy는 학습 중 결정에만 쓴다).
2. **지식 주입은 Full FT, 긴 학습, 다양한 표현 조합에서 일어났다.**
   - 이는 Allen-Zhu & Li의 knowledge augmentation 결과와 같은 방향이다: 한 사실을 여러 표현으로 기술해야
     추출 가능한 지식이 된다.
   - LoRA로는 같은 데이터를 외워도 일반화되지 않았다.
3. **데이터를 더하는 것은 공짜가 아니다 (v1.7).**
   - 2,525행을 더한 B와 C가 **둘 다** 떨어졌다. 그러니 "사고 유형이 없어서 못 푼다"는 가설만으로는 설명되지 않는다.
   - 가능한 원인이지만 **검증하지 않은 가설**이다:
     - (a) 답변 **분포 이동(distribution shift)**: v1.7 답이 평균 21.5어절로 기존 15.6어절보다 길어, 기존 답의 문체가 흐려졌을 수 있다.
     - (b) 학습이 길어지며 생긴 **catastrophic forgetting**: B는 최고점이 e9, A0는 e6이었다.
     - (c) 1.5B 모델의 **용량 한계**: 추론형 질문은 형식만 학습되고 사고 능력으로 전이되지 않았을 수 있다.
4. **평가 설계의 한계.**
   - Dev는 선택에 반복 사용되어 낙관적이다.
   - Basic과 Challenge도 반복 판정에 쓰면 사실상 개발셋이 된다(**adaptive data analysis 문제**).
   - Gold와 test_unseen이 최종 확인용으로 남아 있다.
   - Judge는 LLM이므로 절대 점수가 아니라 **모델 간 상대 비교**로만 해석한다.

---

## 8. 열린 질문 (다음 실험 후보, 모두 미검증)

1. **일관성 점검과 공백 보강:** 같은 개념·같은 의도 행끼리 답이 모순되거나 모호한지 대조한다.
   비교 질문에는 대비가 담긴 답이 있는지, 공식 요소의 "왜"를 묻는 행이 있는지 확인하고 빠진 곳을 채운다.
2. **13주차 범위 확인:** CKU 개념 중 13주차 이후 내용을 표시한다. 학습 비중과 평가 해석을 범위에 맞춘다.
3. **v1.7 하락 원인 분리.**
   - 답 길이를 기존 분포(약 15어절)에 맞춘 v1.7 재생성
   - B 데이터로 A0에서 짧게 이어 학습하는 continued fine-tuning (forgetting 확인)
4. **혼합 비율 실험.** v1.7을 전부가 아니라 일부(예: 500행)만 섞는 data mixture ablation.
5. **교사 재작성(A4/A5) 실행.** 준비된 paired 데이터로 재작성 효과를 측정한다.
6. **최종 확인셋 보호.** 남은 실험에서는 Gold와 test_unseen을 선택에 쓰지 않는다.

---

## 9. 후속 요약 (2026-12-14 ~ 12-19)

상세 기록: [`docs/progress/v2_0_final.md`](docs/progress/v2_0_final.md), [`docs/experiment-notes.md`](docs/experiment-notes.md). 정답 수는 특별한 표시가 없으면 Claude 채점기 기준이다.

| 날짜 | 실험 | 한 일 | 결과 | 판정 |
|---|---|---|---|---|
| 12-14 | K-RF (v1.8 R) | 답을 "근거 → 결론" 순서로 바꾸고 계산 행 추가 | Challenge 계산 0 → 9/20. 형식만의 효과는 분리하지 않음 | 채택 (재료) |
| 12-17 | K-PA, K-CFT (v2.0) | 답은 그대로 두고 질문 표현 11,515개 추가 | Dev2 384문항에서 K-PA@8 212 vs K-RF 158 (87승 33패, p < 0.001). Basic·Challenge는 낮았으나 유의하지 않음 | 채택 (재료) |
| 12-18 | **K-TIDE Soup** | K-RF, K-PA@8, K-CFT@1 가중치 균등 평균 | Dev3 dev 411 vs K-PA@8 354 (p = 0.0007). Codex 채점은 380 vs 354 (p = 0.13). Dev3 sealed 480/1,334 (36.0%) | **최종 제출** |
| 12-18 | K-ETA (오답 노트) | Dev3 dev 약점 개념으로 새 문항 1,418개 학습 | dev 481(+70)이었지만 sealed 492 vs 480 (p = 0.54). 참 진술 완전정답 69 → 46, 원인은 확정 못 함 | 미채택 |
| 12-19 | K-LoRA256 | 같은 데이터로 LoRA r256 1회 학습 | 391 vs Soup 411 (p = 0.25, 차이를 보이지 못함. 동등성은 검정하지 않음). 학습 시간 9,402초 vs 19,346초 (Soup은 학습 중 평가 포함) | 참고 |
| 12-19 | 계산기 tool calling | Soup에 계산기 호출 행으로 1 epoch 추가 학습 | 계산 7 vs Soup 13 (p = 0.070). 63문항에서 최종 숫자가 계산기 값과 달랐음 | 미채택 |
| 12-19 | MBR 선택 | 샘플 5개 중 글자 3-gram 중심 답 선택 | 계산 15 vs 13 (p = 0.77) | 미채택 |

이 기간의 교훈:

1. **같은 출발점과 같은 답 형식이면 가중치 평균이 단일 모델보다 나았다.** 형식이 다른 두 모델의 평균(12-15)은 실패했다. 필요조건인지는 검증하지 않았다.
2. **개발셋에서 크게 이긴 것이 새 문항에서 유지되지 않을 수 있다.** K-ETA는 dev에서 +70이었지만 sealed에서는 +12였다. 개발셋을 학습 데이터 설계에 쓰면 낙관적이 된다.
3. **도구를 부르는 법과 결과를 쓰는 법은 다르다.** 호출은 101/102문항에서 했지만 결과를 최종 답에 반영한 문항은 33개였다.

---

## 10. 공부 가이드: 주제별로 우리가 한 것과 읽을 논문

**공부 방법.** 주제마다 ① K-TIDE에서 무엇을 했고 결과가 어땠는지 말하고, ② 핵심 식이나 개념을 손으로 써 보고, ③ 아래 논문의 초록·그림·결론을 읽고 우리 조건과 다른 점을 한 문장으로 정리한다.

- **◆** = 우리가 실제로 적용한 기법의 근거 논문이다. 원문을 정독하는 우선순위가 높다.
- **◇** = 배경을 넓히는 참고 논문이다.
- 모든 링크는 2026-12-20에 arXiv 또는 ACL Anthology에서 제목, 연도, 1저자를 확인했다.

### 10.1 생성과 답 형식

- **우리가 한 것:** 평가가 greedy 1회라서, 결론을 먼저 쓰면 계산 전에 값이 정해진다. 그래서 근거를 먼저, 결론을 마지막에 쓰게 했다(K-RF).
- ◆ Wei et al., *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models* (2022). https://arxiv.org/abs/2201.11903

### 10.2 SFT 손실과 마스킹

- **우리가 한 것:** 원본 Chat Template을 유지하고 assistant 토큰에만 loss를 걸었다(`src/ktide/train/data.py`). `generation_config.json`은 바이트 그대로 복사했다(ADR-0001).
- 식: L = −(1/|A|) Σ_{t∈A} log p(y_t | y_<t), A는 assistant 토큰 집합.

### 10.3 Loss와 과제 점수가 다르게 움직이는 이유

- **우리가 한 것:** validation loss는 1~2 epoch부터 올랐지만 과제 점수는 계속 올랐다. 그래서 체크포인트를 과제 지표로 골랐다.
- ◇ Guo et al., *On Calibration of Modern Neural Networks* (ICML 2017). https://arxiv.org/abs/1706.04599
- ◇ Chang et al., *From Checkpoint Variation to Selection Gains in Supervised Fine-Tuning* (2026). https://arxiv.org/abs/2609.36569

### 10.4 옵티마이저와 GPU 메모리

- **우리가 한 것:** Full FT는 48GB A40에서, K-LoRA256은 15GB 제한 아래 최대 10.7GB로 학습했다. FP16과 gradient checkpointing을 썼다.
- ◆ Kingma & Ba, *Adam* (2014). https://arxiv.org/abs/1412.6980
- ◆ Loshchilov & Hutter, *Decoupled Weight Decay Regularization* (AdamW, 2017). https://arxiv.org/abs/1711.05101
- ◆ Micikevicius et al., *Mixed Precision Training* (2017). https://arxiv.org/abs/1710.03740
- ◆ Chen et al., *Training Deep Nets with Sublinear Memory Cost* (2016). https://arxiv.org/abs/1604.06174

### 10.5 학습률 일정

- **우리가 한 것:** K-PA는 3e-5 고정 후 마지막 epoch 선형 cooldown(WSD 형태), K-LoRA256은 cosine. A0에서 cooldown이 Dev +13이었다.
- ◆ Hägele et al., *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations* (2024). https://arxiv.org/abs/2405.18392
- ◆ Hu et al., *MiniCPM* (2024, WSD 일정). https://arxiv.org/abs/2404.06395
- ◇ Loshchilov & Hutter, *SGDR* (2016, cosine). https://arxiv.org/abs/1608.03983

### 10.6 하이퍼파라미터 탐색

- **우리가 한 것:** 학습률 후보를 2 epoch씩 돌리고, bootstrap으로 뒤질 확률이 0.9 이상인 후보만 탈락시켰다(`src/ktide/train/adaptive.py`).
- ◆ Li et al., *Hyperband* (2016, successive halving 포함). https://arxiv.org/abs/1603.06560

### 10.7 데이터: 질문 다양화와 지식 추출

- **우리가 한 것:** 같은 답에 질문 표현을 늘렸다(v1.3 증강, v2.0 11,515개). 반대로 사고 유형 데이터 2,525행 추가(v1.7)는 역효과였다.
- ◆ Allen-Zhu & Li, *Physics of Language Models: Part 3.1, Knowledge Storage and Extraction* (2023). https://arxiv.org/abs/2309.14316
- ◇ Allen-Zhu & Li, *Part 3.2, Knowledge Manipulation* (2023). https://arxiv.org/abs/2309.14402
- ◇ Berglund et al., *The Reversal Curse* (2023). https://arxiv.org/abs/2309.12288
- ◇ Muennighoff et al., *Scaling Data-Constrained Language Models* (2023, 데이터 반복). https://arxiv.org/abs/2305.16264
- ◇ Ovadia et al., *Fine-Tuning or Retrieval? Comparing Knowledge Injection in LLMs* (2023). https://arxiv.org/abs/2312.05934
- ◇ Gekhman et al., *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?* (2024). https://arxiv.org/abs/2405.05904

### 10.8 LoRA와 Full FT

- **우리가 한 것:** 906행·rank 16에서는 LoRA가 졌고(6 vs 24), 23,473행·rank 256에서는 Soup과 차이를 보이지 못했다. 두 조건 사이 어느 요인이 결과를 바꿨는지는 실험하지 않았다.
- ◆ Hu et al., *LoRA* (2021). https://arxiv.org/abs/2106.09685
- ◆ Biderman et al., *LoRA Learns Less and Forgets Less* (2024). https://arxiv.org/abs/2405.09673
- ◇ Shuttleworth et al., *LoRA vs Full Fine-tuning: An Illusion of Equivalence* (2024). https://arxiv.org/abs/2410.21228
- ◇ Kalajdzievski, *rsLoRA* (2023). https://arxiv.org/abs/2312.03732
- ◇ Hayou et al., *LoRA+* (2024). https://arxiv.org/abs/2402.12354
- ◇ Dettmers et al., *QLoRA* (2023). https://arxiv.org/abs/2305.14314

### 10.9 가중치 평균

- **우리가 한 것:** 최종 모델 K-TIDE Soup = 세 모델의 균등 평균(`src/ktide/train/merge.py`).
- ◆ Wortsman et al., *Model soups* (ICML 2022). https://arxiv.org/abs/2203.05482
- ◇ Wortsman et al., *Robust fine-tuning of zero-shot models* (WiSE-FT, 2021). https://arxiv.org/abs/2109.01903

### 10.10 평가 통계

- **우리가 한 것:** 같은 문항 위에서 두 모델을 비교했다(부호검정, paired bootstrap, 개념 단위 cluster bootstrap). sealed는 최종 판정에 한 번만 썼다.
- ◆ Koehn, *Statistical Significance Tests for Machine Translation Evaluation* (EMNLP 2004, paired bootstrap). https://aclanthology.org/W04-3250/
- ◆ Dror et al., *The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing* (ACL 2018). https://aclanthology.org/P18-1128/
- ◆ Dwork et al., *Preserving Statistical Validity in Adaptive Data Analysis* (2014, holdout 재사용 문제). https://arxiv.org/abs/1411.2664
- 저장소 문서: [`docs/research/statistics_primer.md`](docs/research/statistics_primer.md)

### 10.11 LLM-as-a-Judge

- **우리가 한 것:** Claude reference judge가 주 채점기, Codex가 두 번째 채점기. 기존 채점 1,065건과의 일치는 Claude 82.7%(0/1/2점), 88.9%(완전정답 여부)였다.
- ◆ Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (2023). https://arxiv.org/abs/2306.05685
- ◇ Wang et al., *Large Language Models are not Fair Evaluators* (2023, 위치 편향). https://arxiv.org/abs/2305.17926

### 10.12 추론 시점 기법: 도구와 샘플 선택

- **우리가 한 것:** 계산기 tool calling(V3), 샘플 5개 중 MBR 선택(V2). 둘 다 미채택.
- ◆ Schick et al., *Toolformer* (2023). https://arxiv.org/abs/2302.04761
- ◆ Freitag et al., *MBR Decoding with Neural Metrics* (2021). https://arxiv.org/abs/2111.09388
- ◆ Wang et al., *Self-Consistency Improves Chain of Thought Reasoning* (2022). https://arxiv.org/abs/2203.11171
- ◇ Gao et al., *PAL: Program-aided Language Models* (2022). https://arxiv.org/abs/2211.10435
- ◇ Yao et al., *ReAct* (2022). https://arxiv.org/abs/2210.03629

### 10.13 증류와 교사 데이터

- **우리가 한 것:** DistilQwen2.5의 하이퍼파라미터를 따랐지만(A2/A3) 효과가 신뢰구간 안이었다. 교사 모델(Claude, Codex)로 질문과 답을 만들었다.
- ◆ Wang et al., *DistilQwen2.5* (2025). https://arxiv.org/abs/2504.15027
- ◇ Hinton et al., *Distilling the Knowledge in a Neural Network* (2015). https://arxiv.org/abs/1503.02531

### 10.14 추천 읽는 순서

처음 공부한다면 이 순서를 권한다. 앞의 다섯 편이 최종 모델 설명에 직접 필요하다.

1. Model soups → 2. Physics of LMs 3.1 → 3. LoRA → 4. LoRA Learns Less and Forgets Less → 5. Koehn 2004 / Dror 2018
6. Chain-of-Thought → 7. Judging LLM-as-a-Judge → 8. Hägele 2024 → 9. Dwork 2014 → 10. Toolformer, Self-Consistency

---

## 11. 다음 단계(업그레이드)를 위한 읽을거리

아직 적용하지 않았고, 다음 실험의 근거가 될 수 있는 논문이다. 적용 전에 진단과 전제 조건을 먼저 확인한다(사용자 규칙, 2026-12-14).

| 방향 | 논문 | 우리 조건과 연결되는 질문 |
|---|---|---|
| 균등 평균 대신 병합 방법 개선 | Ilharco et al., *Editing Models with Task Arithmetic* (2022) https://arxiv.org/abs/2212.04089 | 재료 모델의 "변화량"을 더하고 빼면 균등 평균보다 나은가 |
| | Yadav et al., *TIES-Merging* (2023) https://arxiv.org/abs/2306.01708 | 재료끼리 부호가 충돌하는 파라미터를 정리하면 나아지는가 |
| | Yu et al., *Language Models are Super Mario* (DARE, 2023) https://arxiv.org/abs/2311.03099 | 변화량 일부를 버리고 다시 맞춰도 성능이 유지되는가 |
| 교정 학습의 부작용 | Huang et al., *Large Language Models Cannot Self-Correct Reasoning Yet* (2023) https://arxiv.org/abs/2310.01798 | K-ETA에서 참 진술 정답이 줄어든 현상과 관련이 있는가 |
| | Kumar et al., *Training Language Models to Self-Correct via Reinforcement Learning* (SCoRe, 2024) https://arxiv.org/abs/2409.12917 | 모델이 만든 교정 기록으로 SFT를 하면 행동이 무너진다는 보고를 우리 조건에서 재현할 수 있는가 |
| | Wang et al., *From Passive Response to Proactive Correction* (2026) https://arxiv.org/abs/2608.25894 | 잘못된 전제를 고치도록 학습하면 맞는 전제까지 의심하게 되는가 |
| LoRA와 Full FT의 차이 | Shuttleworth et al., *LoRA vs Full Fine-tuning: An Illusion of Equivalence* (2024) https://arxiv.org/abs/2410.21228 | 점수 차이를 보이지 못해도 모델 내부가 다르다면 무엇이 다른가 |
| 체크포인트 선택 | Chang et al. (2026) https://arxiv.org/abs/2609.36569 | 검증 예산을 늘릴수록 선택 이득이 얼마나 커지는가 |

---

## 12. 용어집

| 용어 | 한 줄 설명 | 이 저장소에서 |
|---|---|---|
| SFT (Supervised Fine-tuning) | 질문-답 쌍으로 사전학습 모델을 추가 학습하는 것 | 전체 프로젝트 |
| Full Fine-tuning | 모델의 모든 가중치를 학습하는 방식 | K-RF, K-PA, K-CFT |
| LoRA | 원래 가중치는 고정하고 작은 저랭크 행렬 두 개만 학습하는 방식. rank는 그 행렬의 크기 | K-LoRA256 (rank 256) |
| Chat Template | 대화를 모델 입력 토큰으로 바꾸는 규칙. 바꾸면 학습과 추론 형식이 어긋난다 | 원본 유지 |
| Assistant-only loss masking | system·user 토큰은 손실에서 빼고 답 토큰에만 손실을 거는 것 | `train/data.py` |
| Greedy decoding | 매 단계 확률이 가장 높은 토큰만 고르는 생성 방식. 앞 토큰을 되돌릴 수 없다 | 평가 조건 |
| NLL / validation loss | 정답 문구가 나올 확률의 음의 로그. 표현이 다른 맞는 답에는 불리하다 | 체크포인트 선택에 쓰지 않음 |
| Epoch | 학습 데이터를 한 번 다 보는 단위 | K-PA@8 = 8 epoch 체크포인트 |
| Warmup / Cosine / WSD / Cooldown | 학습률을 처음에 올리고, 줄이는 방식. WSD는 일정하게 두다 마지막에 짧게 줄인다 | K-PA는 WSD 형태 |
| Successive halving | 여러 설정을 짧게 돌려 나쁜 것을 버리고 남은 것에 예산을 몰아주는 탐색 | adaptive 학습 |
| AdamW | 기울기의 평균과 분산을 추적하는 옵티마이저 Adam에 weight decay를 분리한 것 | 모든 학습 |
| Mixed precision (FP16/BF16) | 계산 일부를 16비트로 해서 메모리와 시간을 줄이는 것 | FP16 (T4 호환) |
| Gradient checkpointing | 중간 계산을 저장하지 않고 다시 계산해 메모리를 아끼는 것 | K-LoRA256 |
| Model Soup / 가중치 평균 | 같은 출발점에서 학습한 모델들의 가중치를 평균해 하나로 만드는 것. 추론 비용은 늘지 않는다 | K-TIDE Soup |
| 앙상블 | 여러 모델을 각각 돌려 답을 합치는 것. 추론 비용이 모델 수만큼 는다 | 쓰지 않음 |
| Paraphrase augmentation | 답은 그대로 두고 질문 표현을 늘리는 데이터 증강 | v2.0 11,515개 |
| Knowledge extraction | 학습한 사실을 다른 형태의 질문에서도 꺼내는 능력 | v2.0 동기 |
| Catastrophic forgetting | 새 데이터를 학습하면서 이전에 익힌 능력을 잃는 현상 | v1.7 원인 후보(미검증) |
| Distribution shift | 학습 때와 다른 분포의 데이터가 들어오는 것 | v1.7 원인 후보(미검증) |
| Decontamination | 평가 문항과 비슷한 학습 데이터를 제거하는 것 | 글자 3-gram Dice ≥ 0.6 제거 |
| Dice 유사도 | 두 문자열이 공유하는 n-gram 비율. 2×공유 / (A + B) | 오염 검사 |
| LLM-as-a-Judge | LLM이 기준 답과 비교해 모델 답을 채점하는 방식 | Claude, Codex 채점기 |
| Reference judge | 참고 답을 함께 주고 채점하는 judge | 0/1/2점, 2 = 완전정답 |
| Paired comparison | 같은 문항에서 두 모델을 비교하는 것. 문항 난이도의 영향을 없앤다 | 모든 비교 |
| 부호검정 (sign test) | 승패가 갈린 문항만 세어 승리 수가 우연(반반)으로 설명되는지 보는 검정 | 예: 166승 109패, p = 0.0007 |
| Paired bootstrap | 문항을 복원추출해 두 모델 점수 차이의 분포를 만드는 방법 | 신뢰구간, 탈락 규칙 |
| Cluster bootstrap | 문항 대신 개념 묶음 단위로 복원추출하는 것. 같은 개념 문항끼리의 상관을 반영한다 | Dev3 249개 개념 |
| 신뢰구간 (CI) | 차이가 있을 법한 범위. 0을 포함하면 방향을 확정하지 못한다 | LoRA −3.9 ~ +0.9%p |
| p-value | 실제 차이가 없을 때 이만큼 큰 차이가 나올 확률. p ≥ 0.05는 "차이를 보이지 못했다"이지 "같다"가 아니다 | 표기 규칙 (AGENTS.md) |
| 동등성 검정 (TOST) | 미리 정한 마진 안에서 두 모델이 같다는 것을 보이는 검정. 일반 검정과 따로 해야 한다 | 하지 않음 |
| Holdout / sealed set | 최종 판정에만 한 번 쓰려고 떼어 둔 평가셋 | Dev3 sealed 1,334 |
| Adaptive data analysis | 같은 평가셋을 여러 번 보며 결정을 내리면 그 셋의 점수가 낙관적이 되는 문제 | Dev, Dev3 dev |
| Proxy metric | 비싼 지표 대신 학습 중에 쓰는 값싼 지표. Goodhart 문제를 피하려고 최종 선택에는 쓰지 않는다 | chrF + 핵심어 |
| Chain-of-Thought | 답 전에 중간 추론을 쓰게 하는 것 | 근거 → 결론 형식 |
| MBR | 여러 샘플 중 다른 샘플들과 가장 잘 맞는 답을 고르는 선택 방식 | V2 (미채택) |
| Self-consistency | 여러 추론 경로를 샘플링해 최종 답을 다수결로 고르는 것 | V2와 비교 대상 |
| Tool calling | 모델이 계산기 같은 외부 도구를 호출하고 결과를 받아 답하는 것 | V3 (미채택) |
| Knowledge distillation | 큰 교사 모델의 출력으로 작은 학생 모델을 학습시키는 것 | 교사 데이터 생성 |
