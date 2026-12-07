# 학습 방법론과 전체 순서도

작성 2026-11-26. 이 문서는 설계다. 아래의 실험은 아직 실행하지 않았다.
근거 표기: [L-n]은 `literature_review.md`의 n번 논문, [A]는 `dataset_audit.md`, [E]는 지금까지의 우리 실험 결과(`report_course/report.md`, W&B `K-TIDE`).

## 1. 현재 학습 코드 (분석 결과)

| 항목 | 현재 값 (`src/ktide/train/sft.py`, `train/data.py`) |
|---|---|
| 시작 모델 | `Qwen/Qwen2.5-1.5B-Instruct`(revision 고정 기록) |
| Tokenizer·Chat template | 원본 그대로. 평가 노트북과 같은 system prompt를 학습에도 넣는다 |
| 형식 | system + user(질문) + assistant(답) 한 턴 |
| Loss | 답변 토큰과 닫는 `<|im_end|>`에만 cross-entropy(나머지 label −100). 마스킹 점검 스크립트 통과 |
| 길이 | `max_len` 256. 넘는 예시는 **오류**로 멈춘다(자르지 않음) |
| 학습 방식 | LoRA r16, α32, dropout 0.05, 모든 선형층(q,k,v,o,gate,up,down) |
| 최적화 | AdamW(torch), lr 1e-4, cosine, warmup 3%, weight decay 0 |
| 배치 | per-device × accumulation = 유효 32 |
| 정밀도 | FP16(연구용 고정), FP16 점검(NaN/Inf, grad scale) 기록 |
| 검증 | 학습 데이터의 5%(무작위) 검증 손실, epoch마다 |
| 체크포인트 | 마지막 epoch만(`save_strategy=no`) |
| 내보내기 | FP32로 병합 → FP16 저장, 원본 `generation_config.json` 바이트 복사, 평가 노트북 `unpack_model` 검증 |

## 2. 학습 방식 비교와 선택

| 선택지 | 판단 | 근거 |
|---|---|---|
| Base vs **Instruct** | **Instruct에서 시작** | 평가 노트북이 원본 chat template로 답을 생성한다. Instruct는 이미 그 형식을 따른다([E] M0가 형식 지시 없이도 답을 생성). DistilQwen2.5도 Instruct 학생을 쓴다[L-1]. Base 시작은 수백~수천 예시로 대화 형식부터 다시 배워야 해 위험. **가설로만 보류**. |
| Full FT vs **LoRA** vs QLoRA | **LoRA**(주), Full FT는 보류 | 1.5B 전체 미세조정은 32GB에서 FP16 혼합정밀도+AdamW 상태로 빠듯하고, 수백~수천 예시에서 과적합 위험이 크다. LESS도 선별·학습 모두 LoRA[L-2]. QLoRA는 메모리가 부족하지 않아 이점이 없고 양자화 오차만 더한다(제출은 비양자화 병합). |
| **Domain-only** | 기준 조건 | [E] 도메인 294(학습 280)로 형식은 학습, 지식은 개선 없음. |
| Public-only | 비교 조건 | 공개 데이터 자체의 기여를 분리해서 보기 위해. |
| **Mixed SFT** | **기본 방식** | 한 단계 학습. 도메인 예시의 비중을 샘플링 가중치로 지킨다(아래 §4). 단계가 하나라 망각·순서 효과가 없다. |
| Sequential SFT | 비교 조건 | 공개 → 도메인 순서. 마지막 단계가 도메인이라 형식은 잘 맞출 수 있으나 공개 단계의 지식이 잊힐 수 있다(검증 대상). |
| Knowledge Distillation(logits) | **제외** | 우리 교사(Codex, Claude)는 logits를 주지 않는다. DistilQwen2.5의 white-box 단계[L-1]는 적용 불가. |
| 공개 증류 데이터로 SFT | 허용(이것은 KD가 아니라 SFT) | 교사가 만든 **텍스트**로 학습하는 것은 일반 SFT다. logits를 맞추는 KD와 구분한다. |

## 3. 학습 조건 (설계값, 실험으로 확정)

| 항목 | 설계 | 이유 |
|---|---|---|
| Tokenizer·Template | 원본 고정 | 제출 조건(원본 tokenizer·template·special tokens 유지) |
| Prompt·Response | 평가와 같은 system prompt + 질문 → 1~2문장 답 | 평가 조건과 학습 조건 일치 |
| Loss·Masking | 답 토큰만(현재와 같음) | 질문을 외우지 않고 답만 배우게 |
| Learning rate | 1e-4 고정(이후 5e-5·2e-4 비교는 별도) | LoRA 일반 범위, 현재 레시피와 비교 가능하게 |
| Epoch | **규모 실험에서는 토큰 예산으로 정한다**(§5) | 규모와 업데이트 횟수를 분리하기 위해 |
| Batch·Accumulation | 유효 32 유지(A2 Full FT는 A40 48GB에서 per-device 8이 OOM이라 4 × accum 8) | 현재와 비교 가능 |
| Optimizer·Scheduler | AdamW, cosine, warmup 3% | 현재와 같음 |
| Max length | 256 유지, 넘는 예시는 선별 단계에서 제외(자르지 않음) | 긴 답은 과제 형식과 맞지 않음 |
| LoRA | r16, α32, all-linear | [L-2]와 같은 계열, 현재 결과와 비교 가능 |
| Sampling weight | Mixed에서 도메인 예시를 반복해 매 epoch 도메인 비중 ≥ 25% | 공개 데이터가 많아도 수업 형식·용어가 묻히지 않게(가설, 비중은 실험 변수) |
| Early stopping | 쓰지 않음(검증 손실은 기록만) | 검증 14개로는 신호가 약하고, 손실과 정답률이 어긋날 수 있다(LESS 한계[L-2]) |
| Checkpoint 선택 | epoch마다 저장 → dev 156문항 **규칙 지표 + 정답 기반 Judge 1회**로 선택 | 선택은 dev로만, test는 최종 평가에만 |
| Seed | 42(탐색), 최종 후보는 seed 3개 | seed 변동은 CI에 안 들어감(`statistics_primer.md` §13) |
| Token budget | 각 run의 "답변 토큰 × epoch" 총량을 기록 | 규모 비교의 축 |

## 4. 데이터를 언제 합치나

- **Mixed**: 선별된 공개 QA와 도메인 QA(학습 280)를 학습 전에 한 데이터셋으로 합친다. 도메인 예시는 샘플링 가중치로 비중을 맞춘다. 검증은 M1·M2와 **같은 도메인 14개로 고정**한다(목표 분포의 손실, 실험 간 비교 가능성). 현재 코드는 합친 전체에서 5%를 떼므로 실행 전에 고친다.
- **Sequential**: 1단계 공개만 학습 → 그 LoRA를 이어서 2단계 도메인만 학습(같은 LoRA 파라미터를 계속 갱신).
- 어느 쪽이든 업데이트되는 것은 **LoRA 행렬(A, B)뿐**이고 기반 가중치는 고정이다. 내보낼 때 병합한다.

## 5. 규모 효과와 업데이트 횟수를 섞지 않기

- **같은 epoch 비교**: 데이터가 많을수록 업데이트 횟수와 본 토큰 수가 함께 는다. "더 많은 데이터를 같은 횟수만큼 보았을 때"의 총효과를 본다. 데이터 효과와 학습량 효과가 섞인다.
- **같은 토큰 예산 비교**: 모든 run이 같은 수의 답변 토큰(예: 120K 토큰 ≈ 업데이트 횟수도 거의 같게)을 보게 epoch를 조정한다. 작은 데이터는 여러 번 반복하고 큰 데이터는 적게 본다. **반복 대신 새 예시를 보는 것의 효과**(다양성·커버리지 효과)를 분리한다.
- 두 비교를 모두 하면: 같은 예산에서도 규모가 이기면 데이터 자체가 이득, 같은 epoch에서만 이기면 학습량 효과일 가능성이 크다.

---

## 6. 순서도

### 6.1 Overall Research Pipeline

```mermaid
flowchart TD
  A["1 과제·제약 정의<br/>입력: 과제 공지, 평가 노트북<br/>출력: 답변 조건(1~2문장, 30어절, 영어 용어), 평가 조건"] --> B
  B["2 기존 CKU·QA 분석<br/>입력: CKU 199, 도메인 QA 294(학습 280+검증 14), 평가셋 v1<br/>출력: 개념별 커버리지, 부족 유형(비교형 등)"] --> C
  C["3 Baseline 평가<br/>M0·M1·M2 dev 156 (완료)<br/>출력: 기준 점수, 오차 범위"] --> D
  D["4 공개 데이터 확보<br/>출력: 후보 목록"] --> E
  E["5 Dataset Audit<br/>출력: 규모·길이·개념 매칭·오염"] --> F
  F{"6 라이선스·품질 통과?"} -- 아니오 --> D
  F -- 예 --> G["7 CKU 기준 선별<br/>+ Gold Set으로 선별 타당성 검증 (6.2)"] --> H["8 중복·평가 오염 제거"] --> I
  I{"9 개념 커버리지·다양성 충분?"} -- 아니오: 부족 개념 --> J["부족 개념만 추가 생성 검토<br/>(교사 생성 + 검증)"] --> H
  I -- 예 --> K["10 규모별 데이터 구성<br/>S⊂M⊂L (nested)"] --> L["11 토큰화·형식 변환<br/>길이 초과는 제외"] --> M
  M["12 학습 방식·하이퍼파라미터 선정"] --> N["13 Fine-tuning (LoRA, FP16)"] --> O["14 Dev 평가<br/>규칙 지표 + Judge"] --> P["15 오류 분석"] --> Q
  Q{"16 개선 여지?<br/>dev 개선이 MDE 이상이고 비용 허용"} -- "데이터 문제" --> G
  Q -- "학습량·설정 문제" --> M
  Q -- "포화 또는 예산 소진" --> R["17 최적 모델 선정 (dev 기준)"] --> S["18 Test 평가 (1회, 선택에 쓰지 않음)"] --> T["19 결과·비용 분석, 보고"]
```

근거: 데이터 선별을 학습 반복 바깥에 두는 구조는 LESS·Superfiltering·KoQuality가 공통으로 쓰는 "선별 → 학습 → 평가" 흐름[L-2, L-6, L-8]. dev로 선택하고 test는 최종에만 쓰는 규칙은 InsTa의 "검증은 학습 과제에서만"[L-5]과 같은 원칙이며 우리 평가 프로토콜(`evaluation_protocol.md`).
판단 조건의 MDE는 `judge_uncertainty.md` §3에서 계산한 값(Judge total 약 0.20, reference score 약 0.07).

### 6.2 Data Curation Pipeline

```mermaid
flowchart TD
  A["후보 데이터셋 목록<br/>(HF 카드·API)"] --> B{"라이선스: 학습+모델 공개 허용?<br/>NC/ND/미기재/gated 제외"}
  B -- 아니오 --> X1["제외 (감사 문서에 기록)"]
  B -- 예 --> R["revision 고정<br/>main SHA + refs/convert/parquet SHA"]
  R --> C["1단계 추출: 질문 열만 스트리밍<br/>(columns=, 주제 열은 filters=)<br/>기존 캐시 parquet 재사용"]
  C --> Q0["기본 품질: 빈 답·언어·문맥 의존 표시"]
  Q0 --> G0["Gold Relevance Set 층화 추출 (400, seed 고정)<br/>채택 예상 영역 + 키워드 제외 + 미매칭 영역<br/>개발 200 / 보고 200"]
  G0 --> GL["Gold 라벨: Claude (점수·결정 비공개)<br/>+ 사용자 표본 100, Cohen's κ"]
  GL --> K{"κ ≥ 0.6?"}
  K -- 아니오 --> GL2["라벨 지침 수정, 사용자 라벨 우선"] --> GL
  Q0 --> S1["점수 계산<br/>Keyword(BM25) · Semantic(임베딩) · Proposed"]
  K -- 예 --> V["Gold 개발 세트로 임계값 결정<br/>P·R·F1, PR 곡선"]
  S1 --> V
  V --> T{"보고 세트에서 Precision·Recall<br/>기준 충족?"}
  T -- 아니오 --> S1
  T -- 예 --> D["2단계 추출: 후보 행의 답만 읽기"]
  D --> H["정확·의미 중복 제거 (집합 내부, 도메인 294와)"]
  H --> I["평가 오염 제거<br/>3-gram ≥0.8 또는 임베딩 ≥0.9 제외, unseen 25개념 제외"]
  I --> J["재작성 (Codex): 한국어 1~2문장, 20어절 미만, 영어 용어<br/>자르지 않고 핵심을 다시 씀"]
  J --> L["검증 (Claude): CKU 대조 → 맞음/수정/폐기"]
  L --> I2["재작성 후 평가 오염 재검사"]
  I2 --> M["층화 순위: 개념 × 질문 유형<br/>→ 250 ⊂ 500 ⊂ 1,000 ⊂ 2,000 + 같은 풀의 무작위 대조군"]
  M --> P["출처 레코드 + selection_config + 데이터 해시 (재구성 가능)"]
```

각 단계가 필요한 이유와 빼면 생기는 문제:

| 단계 | 필요한 이유 | 빼면 |
|---|---|---|
| 라이선스 필터 | 번들과 모델을 공개 저장소에 올린다 | 재배포 금지 데이터가 공개됨 |
| 메타데이터 필터 | 대량 후보를 싸게 줄인다 | 매칭 비용과 오탐 증가 |
| 키워드·BM25 | CKU 용어가 질문에 직접 나오는 행을 잡는다(LESS의 BM25 기준선[L-2]) | 관련 행을 못 찾음 |
| 의미 유사도 | 용어 표기가 다른 관련 행(한영 혼용)을 잡는다(InsTa[L-5], QDIT의 임베딩[L-3]) | 표기가 다른 관련 행 누락 |
| 표본 정밀도 검사 | 키워드 오탐(예: 일반어 "정확도", "모델")을 잡는다 | 무관한 데이터가 섞임 |
| 중복 제거 | 같은 내용 반복은 다양성을 줄인다(NovelSum의 중복 문제[L-7]) | 특정 질문 과적합 |
| 평가 오염 제거 | dev·test 점수가 부풀려지는 것을 막는다 | 결과 무효 |
| unseen 개념 제외 | unseen 문항은 "학습하지 않은 개념" 일반화를 재는 용도 | 일반화 측정 무효 |
| 형식 처리(재작성) | 답 형식이 다르면 형식까지 학습된다([E] M1이 학습 답 문체를 그대로 따름) | 길고 장황한 답 학습 → constraints 하락 |
| 품질 검증 | 공개 합성 데이터에 환각이 있다(GLAN 카드 경고[A]) | 오답 학습 |
| 층화 표본 | 개념·유형 다양성은 최악의 경우 성능에 기여(QDIT[L-3]) | 일부 개념에 몰림 |
| 중첩 구성 | 규모 외의 데이터 차이를 없앤다 | 규모 효과와 구성 효과가 섞임 |

### 6.3 Model Training Pipeline

```mermaid
flowchart TD
  A["시작: Qwen2.5-1.5B-Instruct (고정 revision)<br/>원본 tokenizer·chat template"] --> B["LoRA 부착<br/>r16 α32, all-linear<br/>학습 대상: LoRA A,B만 (기반 가중치 고정)"]
  D1["도메인 QA 294 (보존)<br/>학습 280 + 고정 검증 14"] --> M
  D2["선별 공개 QA (S/M/L/XL)"] --> M
  M{"결합 방식"} -- Mixed --> M1["한 데이터셋으로 결합<br/>도메인 가중 샘플링 (비중 ≥25%)<br/>검증 5%는 도메인에서만"]
  M -- Sequential --> M2["1단계 공개만 → 2단계 도메인만<br/>같은 LoRA를 이어서 갱신"]
  M1 --> T
  M2 --> T
  B --> T["학습: FP16, AdamW lr 1e-4, cosine, warmup 3%<br/>유효 배치 32, max_len 256<br/>Loss = 답 토큰 cross-entropy (프롬프트 마스킹)<br/>epoch = 토큰 예산으로 결정"]
  T --> C["epoch마다 저장 + 검증 손실 + FP16 점검<br/>(W&B 실시간)"]
  C --> E["병합·내보내기 (FP32 병합 → FP16, 원본 generation_config)<br/>평가 노트북 unpack_model 검증"]
  E --> F["dev 156 답 생성 (평가 노트북 조건: FP16 greedy)"]
  F --> G["채점: 규칙 지표 + 정답 기반 Judge (+ 루브릭 Judge)"]
  G --> H{"결과"}
  H -- "형식 지표 하락" --> R1["데이터 형식 재점검 / 도메인 비중 ↑"] --> M
  H -- "지식 정확도 정체" --> R2["선별 기준·규모 변경"] --> D2
  H -- "검증 손실 상승(과적합)" --> R3["epoch ↓ 또는 lr ↓"] --> T
  H -- "dev 개선 ≥ MDE" --> K["후보 등록 → seed 3개 재학습"]
```

근거: 답 토큰만 학습하는 마스킹은 현재 코드와 같고 LESS도 완료 토큰 기준으로 기울기를 계산한다[L-2]. LoRA만 갱신하는 설정은 [L-2]와 같다. 도메인 비중을 지키는 가중 샘플링은 우리 가설(H1과 함께 검증). 체크포인트 선택을 dev 점수로 하는 이유: 검증 손실과 정답률이 어긋날 수 있다(LESS 한계[L-2]).

### 6.4 Experiment Decision Pipeline

```mermaid
flowchart TD
  A["Gold 보고 세트로 선별 타당성 확인<br/>(Precision·Recall·정확도·오염)"] --> A1{"타당성 통과?"}
  A1 -- 아니오 --> A2["선별 기준 수정 (6.2로)"]
  A1 -- 예 --> B["단계 1: 같은 500행·같은 토큰 예산<br/>Domain Only · Random · Keyword · Semantic · Proposed (seed 1)"]
  B --> C{"어떤 방법이든 Domain Only보다<br/>paired CI > 0 ?"}
  C -- 아니오 --> Z1["공개 데이터 효과 없음 결론<br/>→ 도메인 데이터 품질 개선으로 전환"]
  C -- 예 --> D{"최선 방법 − Random<br/>CI > 0 ?"}
  D -- 아니오 --> D1["선별 이득 없음: 무작위로 충분 (싼 쪽 채택)"] --> E
  D -- 예 --> D2["상위 2개 방법 seed 3개로 재확인"] --> E
  E["단계 2: 승자 방법으로 250 → 500 → 1,000 (→ 2,000)<br/>같은 epoch + 같은 토큰 예산, Random은 500·1,000 동반"]
  E --> F{"한 단계 증가 이득 ≥ MDE<br/>그리고 비용 허용?"}
  F -- 예 --> E
  F -- 아니오: 포화 --> G["Ablation(조건부): 비교형 행 제외"]
  G --> I["Mixed vs Sequential (최적 규모)"]
  I --> J["최종 후보 seed 3개 → dev 선택 → test 1회"]
```

근거: 선별 타당성(관련성)과 학습 기여도를 분리해 먼저 확인하는 구조는 `selection_validation.md`. 무작위 대조군을 함께 두는 이유는 무작위가 강한 기준선이기 때문이다(Superfiltering Table 3, LESS Table 3[L-6, L-2]). 포화 판단은 데이터가 늘수록 이득이 줄어든다는 보고(DistilQwen2.5 §4.8[L-1])를 우리 데이터로 확인하는 절차다. MDE·paired CI 규칙은 `judge_uncertainty.md` §4.4.
