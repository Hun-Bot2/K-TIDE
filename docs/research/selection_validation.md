# 데이터 선별의 타당성과 학습 기여도 검증 설계

작성 2026-11-26. 설계 문서다. 아직 선별·재작성·학습을 실행하지 않았다.
관련 문서: `dataset_audit.md`(후보 데이터), `data_v2_plan.md`(데이터 구성), `experiment_plan.md`(실험), `training_pipeline.md`(순서도), `literature_review.md`(근거).

**각 필드·결정의 정당화(논문 근거용)는 `gold_design_rationale.md`에 모았다.**

**두 가지 주장을 분리해서 검증한다.**

| 주장 | 무엇으로 검증 | 어디서 |
|---|---|---|
| A. 선별된 데이터가 CKU 개념과 관련 있고 정확하다(선별의 타당성) | 독립 Gold Relevance Set에 대한 Precision·Recall·정확도 등 | §2 |
| B. 그 데이터가 모델 학습에 도움이 된다(학습 기여도) | 같은 수량·같은 예산의 통제 실험(dev 정확도) | §3 |

A가 성립해도 B가 성립한다는 보장은 없다(관련 있지만 이미 모델이 아는 내용일 수 있다). 반대로 B만 보고 A를 주장하지도 않는다.

---

## 0. 숫자 정리

- **도메인 QA 294 vs 280**: M1·M2 학습 데이터는 294개다. 학습 코드(`ktide.train.data.build`)가 seed 42로 섞은 뒤 5%(14개)를 검증용으로 떼어 **실제 기울기 업데이트에 쓰인 것은 280개**다(`train_config.json`의 `n_train` 280, `n_val` 14). 이후 문서는 "도메인 QA 294(학습 280 + 검증 14)"로 쓴다.
  공개 데이터를 섞을 때 지금 코드는 합친 전체에서 5%를 떼므로 검증 집합이 바뀐다. 통제 실험에서는 **M1·M2와 같은 도메인 검증 14개를 고정**하고 공개 행은 모두 학습에 쓴다(코드 수정 필요, 실행 전 단계에서 반영).
- **158/174 개념 커버리지는 단순 키워드 매칭 수치다.** 품질 검증을 통과한 수치가 아니다. 표본 정밀도가 데이터셋마다 약 25%~90%였으므로(`dataset_audit.md` §3) 실제로 관련 있고 정확한 행으로 채워지는 개념 수는 이보다 작을 수 있다. 이후 커버리지는 세 단계로 구분해 보고한다:
  `coverage/keyword`(매칭) → `coverage/gold_relevant`(Gold Set 기준 관련 추정) → `coverage/verified`(재작성·검증 통과 행이 있는 개념).

---

## 1. 공개 데이터 추출 (필요한 것만)

### 1.1 확인한 사실

공식 문서(`datasets` v5.2.0, https://huggingface.co/docs/datasets/en/stream, https://huggingface.co/docs/datasets/en/package_reference/loading_methods, 2026-11-26 열람):

- `load_dataset(..., streaming=True)`는 미리 내려받지 않고 순회하며 읽는 `IterableDataset`을 준다. Parquet는 일부 열만(`columns=`) 스트리밍하고, 열 통계로 행을 거를 수 있다(`filters=`).
- `ParquetConfig.filters`는 가능하면 파티션 정보나 Parquet 통계로 파일·row group을 건너뛰고, 아니면 읽은 batch를 거른다(**최선 노력**이지 보장이 아니다).
- `revision=`에 커밋 SHA나 태그를 주어 버전을 고정할 수 있다.
- 스트리밍 `shuffle`은 버퍼(기본 1,000) 기반이라 근사적이다. `take`·`skip`은 이후 `shuffle`을 막는다.

직접 실험(2026-11-26):

| 실험 | 결과 |
|---|---|
| `khrisham/deep-learning-domain-qa`(원본 parquet), `streaming=True, columns=["instruction","topic"], filters=[("topic","in",[...])]` | 동작. 162행, 4.6초 |
| `lcw99/DistilQwen_100k_korean`, `columns=` | **실패**: 원본이 JSONL이라 JSON builder에는 `columns`가 없다 |
| 같은 데이터의 자동 변환 parquet(`hf://datasets/<id>@refs%2Fconvert%2Fparquet/default/train/*.parquet`)를 `load_dataset("parquet", ..., streaming=True, columns=["instruction_kr"])` | 동작. 질문 열만 2,000행 6.5초 |
| `pyarrow.parquet.read_table(<hf:// 경로>, filesystem=HfFileSystem(), columns=..., filters=...)` | 동작(필요한 열만 원격에서 읽음) |

### 1.2 추출 방식

1. 데이터셋마다 **두 개의 revision을 기록**한다: 원본 저장소 `main`의 커밋 SHA, 자동 변환 parquet 브랜치 `refs/convert/parquet`의 커밋 SHA. 읽기는 변환 parquet의 SHA로 고정한다(원본 형식이 JSONL이어도 열 선택이 가능).
2. **1단계(질문만)**: 질문 열(+ 필요하면 주제·범주 열)만 읽어 개념 매칭·점수를 계산한다. 답 열은 읽지 않는다.
3. **2단계(후보만)**: 후보로 남은 행의 답만 읽는다. 행 위치(파일, row group, 행 번호)로 해당 row group의 답 열만 읽는다.
4. **저장**: 데이터셋 전체를 저장하지 않는다. 후보 행과 그 출처 정보만 `data_private/selection/<version>/`에 저장한다(§4).
5. **기존 다운로드 재사용**: 감사 때 받은 parquet(`~/.cache/ktide_public_audit/`)는 datasets-server가 제공한 변환 parquet이므로, 그 파일 SHA-256과 변환 브랜치 SHA를 기록하고 1·2단계 입력으로 그대로 쓴다. 새 데이터셋만 원격에서 열 단위로 읽는다.
6. 주제 열이 있는 데이터(khrisham의 `topic`·`category`, GLAN의 `subject`)는 `filters=`로 먼저 줄인다. 자유 텍스트 키워드는 Parquet 통계로 거를 수 없으므로 1단계에서 질문 열을 읽어 처리한다.

---

## 2. 선별 타당성 검증 (주장 A)

### 2.1 독립성 원칙

| 역할 | 수행자 | 이유 |
|---|---|---|
| 선별 점수(키워드·BM25·의미 유사도) | 결정적 스크립트(`ktide`) | 재현 가능 |
| 형식 재작성 | Codex(`gpt-6.2-sol`) | 기존 교사 |
| 재작성 결과 검증 | Claude | 작성자-검증자 분리(CKU와 같은 방식) |
| **Gold 라벨** | **사용자**(유일한 사람 라벨러) + Claude **보조 라벨**(선별 점수·결정을 보지 않고) | 선별기가 자기 정확도를 평가하지 않게. Claude 라벨은 독립 라벨이 아니라 보조 라벨이며, 사용자 라벨과의 일치도로만 신뢰도를 판단 |
| Gold 라벨 신뢰도 | 사용자-Claude 일치도(Cohen's κ) | Claude 라벨이 사용자 판단과 맞는지 확인 |

- Gold 라벨 작업에는 행의 원문만 보여 주고, 어느 선별 방법이 골랐는지, 점수가 얼마인지는 숨긴다.
- 사용자 검토 표본에서 κ가 0.6 미만이면 라벨 지침을 고친 뒤 다시 라벨링하고, 사용자 라벨을 정답으로 쓴다.
- Claude는 재작성 검증에도 쓰이므로 완전한 독립은 아니다. 그래서 Gold의 **정답성(answer correctness)** 라벨은 사용자 검토 표본으로 별도 보고한다.

### 2.2 Gold Relevance Set 구성

**모집단**: 라이선스 필터와 기본 품질 조건(빈 답 없음, 언어 확인)을 통과한 모든 후보 행.

**층화(구현, gold_v1, 2026-12-06)**: 선별 방법이 아직 정해지지 않았으므로, 어떤 방법과도 독립적인 두 신호로 나눴다.
데이터셋 × 키워드 매칭(CKU 용어가 질문에 있음/없음) × 의미 유사도 구간(질문과 CKU 카드의 최대 코사인, `intfloat/multilingual-e5-small`@614241f, MIT; 데이터셋 안에서 상위 10% = high, 다음 30% = mid, 나머지 = low).
이렇게 하면 나중에 정하는 어느 방법(무작위·키워드·의미·결합)이든 층 가중치로 Precision·Recall을 추정할 수 있다.

| 층(데이터셋마다) | 의미 | 표본 |
|---|---|---:|
| 키워드 O × high/mid/low | 채택 후보 영역 + 키워드 오탐 | 20 / 15 / 15 |
| 키워드 X × high/mid/low | **False Negative**(표기가 다른 관련 행) | 25 / 15 / 10 |

데이터셋 4개(khrisham, smolify, AI-Glossary, DistilQwen_100k_korean) × 100 = **400**. 층이 할당보다 작으면 전부 뽑고 모자란 수를 가장 큰 층에 더했다(smolify 키워드X·high 10개 → 키워드X·low에 15개 추가, AI-Glossary 키워드O·low 14개 → 키워드X·low에 1개 추가). 층별 모집단 크기 $N_h$는 `population.json`에 있다.
층마다 무작위로 반씩 나눠 개발용 192 / 보고용 208(홀수 층 때문에 정확히 반이 아님). 선별 규칙과 임계값은 개발용으로만 정하고, 발표하는 수치는 보고용으로만 낸다(Gold에 맞춰 규칙을 고치는 과적합 방지). Gold는 선별 방법을 정하기 **전에** 뽑아 고정했다. 재현: `uv run --with pyarrow --with sentence-transformers --with transformers==4.57.1 python -m ktide.gold_set`(seed 20261206).

품질 조건 후 모집단: khrisham 9,925, smolify 991(정확 중복 질문 2,315 제거), AI-Glossary 10,200, DistilQwen_100k_korean 97,356.

- 사용자 검토: `uv run python -m ktide.gold_review subset`으로 100개를 한 번 고정(가능성 높은 영역 50 / 나머지 50, 데이터셋·개발/보고 고르게) → `uv run python -m ktide.gold_review`로 로컬 웹(127.0.0.1)에서 라벨. 화면에는 질문·답만 보인다.
- Claude 보조 라벨: 400개를 4개로 나눠 Claude 하위 에이전트가 질문·답·CKU 참조표·지침만 보고 라벨(`labeling/claude_labels_*.jsonl`). 같은 모델 계열이므로 **독립 라벨러가 아니다**.

**라벨 항목(행마다)**

| 항목 | 값 |
|---|---|
| relevant | 질문이 어떤 CKU 개념 **자체**를 묻는가(예/아니오) |
| cku_ids | 관련 CKU ID(여러 개 가능) |
| question_type | 정의 / 원리 / 목적 / 한계 / 비교 / 오해 / 결과 / 계산 / 기타 |
| answer_correct | 원문 답이 CKU와 맞는가(맞음 / 부분 / 틀림 / 판단 불가) |
| usable | 1~2문장 형식으로 옮길 수 있는가(문맥 의존·코드 과제면 아니오) |

### 2.3 지표

층화 표본에서 모집단 값을 추정하므로 층 가중치를 쓴다. 층 h의 모집단 행 수를 $N_h$, 표본 수를 $n_h$, 표본 중 관련 행 비율을 $\hat p_h$라 하면

- 관련 행 수 추정: $\hat R = \sum_h N_h \hat p_h$
- 방법 M이 채택한 층 집합 $S_M$에 대해
  $$\text{Precision}_M = \frac{\sum_{h\in S_M} N_h \hat p_h}{\sum_{h\in S_M} N_h},\qquad \text{Recall}_M = \frac{\sum_{h\in S_M} N_h \hat p_h}{\hat R},\qquad F_1 = \frac{2PR}{P+R}$$
- 구간: 층 안에서 재표본하는 bootstrap(층별 크기 유지) 95% CI. 표본이 작은 층은 CI가 넓게 나오는 대로 보고한다.

| 지표 | 정의 | 비고 |
|---|---|---|
| Precision / Recall / F1 | 위 식, 관련성 기준 | 방법별, 데이터셋별 |
| Concept Coverage | 174개념 중 관련·정확(`relevant ∧ answer_correct=맞음`) 행이 k개 이상인 개념 수, k=1·3 | keyword / gold 추정 / verified 세 단계로 따로 |
| Question Type Coverage | 개념 × 질문 유형 칸 중 채워진 칸의 비율 | 도메인 294와 합친 상태로도 계산 |
| Answer Correctness | 채택 행 중 원문 답이 맞는 비율(Gold), 재작성 후 검증 통과율 | 사용자 표본으로 따로 보고 |
| Duplicate Rate | 채택 집합 안의 정확 중복 + 근접 중복(3-gram Dice ≥ 0.8 또는 임베딩 코사인 ≥ 0.9) 비율, 도메인 294와의 근접 중복 비율 | |
| Evaluation Leakage Rate | 재작성된 한국어 질문이 평가셋 420문항과 근접 중복인 비율(3-gram ≥ 0.8, 임베딩 ≥ 0.9 둘 다), unseen 25개념 매칭 행 비율 | 0이 목표. 걸리면 제외 |

---

## 3. 학습 기여도 검증 (주장 B): 통제 실험

### 3.1 단계 1 — 선별 방법 비교 (같은 수량, 같은 예산)

공개 QA **500행**(M 규모), 같은 도메인 데이터(294: 학습 280 + 고정 검증 14), 같은 학습 예산(답 토큰 × epoch 동일), 같은 재작성·검증 파이프라인.

| 실험군 | 선별 | 정의 |
|---|---|---|
| Domain Only | — | 도메인 280만(이미 있는 M2 data-v1 결과를 재사용하지 않고 같은 코드·고정 검증으로 다시 학습) |
| Random | 무작위 | 라이선스·기본 품질·재작성·검증을 통과한 후보 풀에서 seed로 무작위 500 |
| Keyword | 키워드 + BM25 | CKU 용어로 매칭된 행을 BM25 점수(질의 = CKU 용어·정의) 순으로 500 |
| Semantic | 의미 유사도 | 질문 임베딩과 CKU 카드(정의·원리)·도메인 질문의 최대 코사인 순으로 500(InsTa의 임베딩 유사도 선택을 예시 단위로 옮긴 것) |
| Proposed | 결합 + 품질 + 층화 | Keyword ∪ Semantic 후보 → Gold 개발 세트로 정한 점수 임계 → 개념 × 질문 유형 층화(개념당 상한), 도메인에 적은 개념 우선 |

- 모든 실험군이 **같은 후보 풀**과 **같은 재작성·검증**을 거친 행만 쓴다(선별 기준 외의 차이 제거).
- 토큰 예산은 답 토큰 합으로 맞춘다. 재작성 후 길이가 비슷하므로 행 수가 같으면 거의 같지만, 차이가 5%를 넘으면 행 수로 조정한다.
- 반복: 1차 비교는 seed 1개, 상위 두 방법은 seed 3개로 다시 학습해 seed 변동을 확인한다.
- 판정: dev 156문항 paired CI(`judge_uncertainty.md` §4.4). "Proposed가 Random보다 낫다"는 CI가 0을 넘을 때만.
- LESS(기울기 기반)는 이 단계에서 넣지 않는다. 비용이 크고(LESS Table 4: warmup 66h, 기울기 계산 48h, A100), 무작위·키워드·의미 유사도와의 차이가 확인된 뒤 추가 비교로만 고려한다.

### 3.2 단계 2 — 규모 (단계 1에서 이긴 방법만)

250 / 500 / 1,000 / 2,000(같은 순위 목록의 앞부분, 중첩). 각 규모에서 같은 epoch와 같은 토큰 예산 두 가지로 학습. Random도 500·1,000에서 함께 학습해 "규모 효과가 선별 방법에 따라 다른가"를 본다. 지표: 정확도, constraints, 학습 시간, 재작성·검증·채점 호출 수.

### 3.3 Ablation (필요한 것만)

- **채택**: 질문 유형 그룹 하나 — 비교형 행을 뺀 Proposed vs 전체 Proposed. dev-0210 같은 비교 문항 실패(리뷰)를 직접 겨냥하므로 가치가 있다. 단계 1에서 Proposed가 Random을 이길 때만 한다.
- **제외**: 개념 그룹별(도메인 10개) ablation — 그룹당 dev 문항이 4~25개라 MDE보다 작은 차이를 구분할 수 없다(`judge_uncertainty.md` §3). 질문 유형 전체 ablation — 실험 수가 많아 비용 대비 정보가 적다.

---

## 4. 데이터 출처 추적 (Provenance)

후보 행 하나당 한 레코드(`data_private/selection/<version>/candidates.jsonl`):

```json
{
  "candidate_id": "sha256(dataset|revision|split|row_id)[:16]",
  "source": {"dataset": "khrisham/deep-learning-domain-qa", "url": "https://huggingface.co/datasets/...",
             "main_revision": "<sha>", "parquet_revision": "<refs/convert/parquet sha>",
             "config": "default", "split": "train", "file": "0000.parquet", "row_group": 0, "row_index": 123,
             "license": "apache-2.0", "file_sha256": "<cached parquet sha256>"},
  "original": {"question": "...", "answer": "...", "content_sha256": "..."},
  "matching": {"cku_ids": ["adam"], "keyword_terms": ["Adam"], "bm25": 7.3, "semantic": 0.81,
               "semantic_model": "<id@revision>"},
  "decision": {"method": "proposed", "selected": true, "rank": 57, "reasons": ["score>=t", "stratum adam/definition"],
               "excluded_reason": null},
  "question_type": {"label": "definition", "by": "rule|claude", "gold": null},
  "rewrite": {"by": "codex gpt-6.2-sol", "prompt_sha256": "...", "question_ko": "...", "answer_ko": "...",
              "date": "..."},
  "verification": {"by": "claude", "verdict": "correct|fixed|rejected", "cku_ref": "adam", "note": "..."},
  "leakage": {"eval_max_trigram": 0.21, "eval_max_cosine": 0.44, "unseen_concept": false, "passed": true},
  "gold": {"in_gold_set": false, "split": null}
}
```

- **데이터셋 버전**: 선별 설정(방법, 임계값, 층화 규칙, 규모, seed), 입력 revision 목록, 코드 커밋을 하나의 `selection_config.json`으로 저장하고, 결과 학습 파일의 SHA-256과 `sha256(config + 입력 revision + 코드 커밋)`을 버전 ID로 쓴다.
- **재구성**: 같은 config와 seed로 `ktide` 선별 스크립트를 다시 돌리면 같은 `candidate_id` 목록과 같은 학습 파일 해시가 나와야 한다. 재작성은 LLM 호출이라 다시 돌리면 달라지므로, 재작성 결과는 레코드에 저장된 것을 쓰고 재실행하지 않는다(재작성 프롬프트 해시로 추적).
- W&B: 선별 결과를 데이터 run(`stage=data`, `condition=selection-<method>-<size>`)으로 기록하고, 입력 데이터셋 revision과 출력 학습 파일 해시를 `input_datasets`/`output_datasets`에 둔다(기존 receipt 체계).

---

## 5. W&B 시각화

선별 데이터 run(job_type `data`)과 학습·평가 run(기존)으로 나눈다. 값이 측정되기 전에는 패널만 둔다.

| 시각화 | 목적 | 구현 | Metric key / 데이터 |
|---|---|---|---|
| 단계별 채택·제외 수량 | 어느 단계에서 얼마나 걸러지는지(깔때기) | 데이터 run summary + 막대 | `selection/funnel/{candidates,license_ok,matched,quality_ok,dedup_ok,leakage_ok,rewritten,verified,selected}` |
| Data Selection Confusion Matrix | 선별 결정 vs Gold 관련성 | `wandb.plot.confusion_matrix`(Gold 보고용 200) | `selection/gold/confusion/<method>` (TP·FP·FN·TN은 summary `selection/gold/<method>/{tp,fp,fn,tn}`) |
| Precision–Recall Curve | 점수 임계값에 따른 trade-off, 임계 선택 근거 | 층 가중 P·R을 임계값마다 계산해 `wandb.Table` → `wandb.plot.line_series` | `selection/gold/pr/<method>` 표(열: threshold, precision, recall), summary `selection/gold/<method>/{precision,recall,f1}` + `_ci95_low/_high` |
| CKU별 Concept Coverage Heatmap | 개념별로 몇 행이 채워졌나(keyword/gold/verified) | matplotlib heatmap 이미지(기존 heatmap 방식) | `selection/heatmap/coverage` 이미지, summary `coverage/{keyword,gold_relevant,verified}/ge{1,3}` |
| Concept × Question Type Matrix | 유형 편향과 빈 칸 | heatmap 이미지(도메인 + 선택 합산) | `selection/heatmap/concept_type`, summary `coverage/type_cells_filled` |
| Selection Method vs Accuracy | 주장 B의 핵심 비교 | 평가 run을 `config.selection.method`로 그룹, 막대 + CI | `reference/score/during_development/mean`, `uncertainty/reference/score/ci95_{low,high}`, `rubric/accuracy/...` |
| Dataset Size vs Accuracy | 규모 효과와 포화 | 평가 run의 `config.data.public_rows` x축, method 별 선 | 위 정확도 키 |
| Accuracy–Cost Pareto Frontier | 비용 대비 최선 | 점 그래프(x `cost.total_gpu_hours` 또는 `cost.llm_calls`, y 정확도) + Pareto 점 표시(스크립트로 계산한 `pareto=true` config) | `cost.{gpu_hours,rewrite_calls,verify_calls,judge_calls}`, 정확도 키 |

선별 run은 `study_phase=selection` 저장 뷰로 따로 묶어 통제 실험(M1~M4) 뷰와 섞지 않는다.

---

## 6. gold_v1 중간 결과 (Claude 라벨만, 2026-12-06)

**사용자 검토(100개) 전의 잠정 수치다.** Claude 보조 라벨(하위 에이전트 4개, 각 100개, 선별 점수·층 비공개)만 썼다. 독립 사람 라벨이 아니므로 사용자 라벨로 검증하기 전에는 참고치다. `unsure`(41개)는 관련 없음으로 셌다. 재현: `uv run python -m ktide.gold_eval --split all|report`.

라벨 분포(400): 관련 141, 관련 없음 218, 불확실 41. 불확실은 대부분 **CKU에 없는 인접 개념**(underfitting, batch normalization, weight initialization, cross-validation, exploding gradient 등)이거나 같은 개념의 다른 모달리티 적용(ViT, 음성 LM)이었다 → 사용자 검토에서 지침을 정할 지점.

| 규칙(선별 신호) | Precision(전체 400) | Recall | F1 | 보고용 208: Precision [95% CI] | Recall [95% CI] |
|---|---:|---:|---:|---|---|
| 키워드 매칭 | 0.572 | 0.902 | 0.700 | 0.624 [0.488, 0.774] | 0.925 [0.870, 0.975] |
| 의미 유사도 high(상위 10%) | 0.119 | 0.327 | 0.174 | 0.130 [0.104, 0.157] | 0.333 [0.255, 0.428] |
| 의미 유사도 mid 이상 | 0.072 | 0.791 | 0.132 | 0.071 [0.053, 0.090] | 0.749 [0.642, 0.863] |
| 키워드 ∪ 의미 high | 0.241 | 0.919 | 0.382 | 0.263 [0.206, 0.326] | 0.941 [0.890, 0.985] |
| 키워드 ∩ 의미 mid 이상 | 0.613 | 0.720 | 0.662 | 0.632 [0.466, 0.798] | 0.693 [0.584, 0.807] |

(층 가중치 $N_h/n_h$로 모집단을 추정한 값. CI는 층 내 bootstrap 1,000회.)

- **키워드 매칭이 가장 낫다**: Recall 약 0.9, Precision 약 0.6. 키워드에 안 걸린 관련 행(FN)은 추정상 약 10%.
- **CKU 카드와의 의미 유사도(e5-small)는 관련성 신호로 약하다**: 상위 10%만 골라도 Precision 0.12. 질문을 개념 정의 문장과 비교하는 방식이 맞지 않을 가능성이 있다(같은 분야의 다른 개념도 비슷하게 높게 나옴). 의미 신호는 단독 선별이 아니라 키워드 후보 안의 재순위·개념 할당에 쓰는 쪽을 검토한다.
- 개념 할당: 관련 행 141개 중 키워드가 찾은 CKU가 라벨과 겹친 것 105/109(키워드 매칭된 관련 행 기준), 의미 유사도 최상위 CKU가 라벨에 포함된 것 117/141.
- 데이터셋별 관련 행 추정치(모집단): khrisham 약 3,355(관련 비율 0.338), smolify 약 425(0.429), AI-Glossary 약 289(0.028), DistilQwen_100k_korean 약 243(0.0025).
- 관련 행의 원문 답 정확성(Claude 판정): 맞음 126, 부분 14, 틀림 1. 모두 형식 변환 가능(usable). 질문 유형: 정의 79, 목적 22, 비교 15, 원리 12, 결과 7, 한계 5.
- 158/174(키워드 매칭 커버리지)과 달리, 표본에서 **관련으로 확인된** CKU는 77개다(표본 400개 기준이라 모집단 커버리지의 하한일 뿐이다).

다음: 사용자 검토 100개 → κ 확인 → 사용자 라벨로 갱신한 수치를 보고용으로 확정.


---

## 7. Gold 기준 재정의: 교수님 공개 QA에 고정 (2026-12-06, 사용자 결정)

이 연구는 혼자 진행하므로 사람 라벨러는 사용자 한 명뿐이다. Claude 하위 에이전트는 독립 라벨러가 아니다. 그래서 "무엇이 좋은 데이터인가"의 기준을 **교수님이 올린 공개 질문·모범 답**에 고정한다. 교수님도 비공개 문항을 AI로 만들 가능성이 높으므로, 공개 QA의 형식과 질문 유형이 목표 분포의 가장 직접적인 근거다.

### 7.1 공개 QA v2 프로필 (10쌍, 비공개 저장: `data_private/professor/public_qa_v2.json`)

| 항목 | 값 |
|---|---|
| 답 길이 | 13~20어절(평균 17), 1~2문장 |
| 문체 | 평서형 "~다" 9, "~합니다" 1 |
| 영어 용어 | 원어 유지(Query, Key, Value, LoRA, SFT, Top-k 등) |
| 질문 유형 | **비교 4**, 원리(어떻게) 3, 정의·의미 2, 이유 1 |
| CKU 매핑 | 10개 모두 CKU 범위. 그중 BIO 태깅·top-p는 연구용 unseen 개념 |
| 우리 데이터와의 근접도 | 평가셋 최대 3-gram 유사도 0.49, M1 학습 질문 최대 0.45(근접 중복 없음) |

관찰: 비교형 비율(40%)이 우리 학습 데이터(40/294 ≈ 14%)와 Gold 관련 행(15/141 ≈ 11%)보다 훨씬 높다. 키워드 매칭은 공개 QA 중 샘플링 기법 비교 문항의 개념을 놓쳤다(CKU 별칭이 "~ sampling"처럼 붙은 형태만 있어 짧은 표기와 맞지 않음) → 키워드 사전에 짧은 표기를 보강해야 한다. 또 한 문항이 묻는 최적화 도구 개념은 CKU에 없다.
교수님 질문과의 임베딩 유사도(e5-small)도 관련성 신호로 시험했으나 Precision 0.03 이하로 쓸 수 없었다(CKU 정의와의 유사도와 같은 문제).

### 7.2 바뀌는 것

1. **라벨 기준**: `relevant`의 판단 기준을 "공개 QA와 같은 종류의 질문인가"로 구체화한다. 수업 범위(CKU) 개념에 대해, 문맥 없이 답할 수 있고, 정의·원리·비교·이유를 묻는 질문. 지침의 예시를 교수님 공개 QA 형식으로 바꾼다(공개 문서에는 원문을 싣지 않고 형식만 기술).
2. **라벨의 권위**: Gold 정답은 사용자 라벨. Claude 보조 라벨은 사용자 라벨과의 일치도(κ)가 확인된 범위에서만 나머지 문항에 쓰고, 그때도 "보조 라벨"로 표시한다.
3. **교수님 형식 Gold QA**: 교수님 공개 QA 10쌍을 형식 예시로 삼아, CKU 근거로 교수님 형식의 질문·모범 답을 만든다(교수님이 AI로 출제하는 방식을 흉내). 용도는 (a) 선별의 목표 예시, (b) 학습 데이터가 교수님 형식 질문에 도움이 되는지 보는 평가. 질문 유형 비율은 공개 QA를 따른다(비교 비중 높게).
4. **공개 QA 자체의 용도**: 연구 트랙의 학습·평가에는 넣지 않는다(기존 원칙 유지). 형식 기준과 생성 예시로만 쓰고, 생성한 Gold QA가 공개 QA와 근접 중복이면 제외한다. 과제 제출 모델의 학습 포함 여부는 기존 계획(과제 모델에만 포함)을 따른다.
5. **unseen 처리**: 공개 QA에 연구용 unseen 개념(BIO 태깅, top-p)이 있다. 연구 트랙 Gold QA는 unseen 개념을 test_unseen 용도로만 두고, 과제 트랙은 모든 개념을 쓴다.

### 7.3 교수님 형식 Gold QA v1 (생성, 2026-12-06)

- 생성: `uv run python -m ktide.gold_qa`(Codex `gpt-6.2-sol` high, 프롬프트 `prompts/codex_gold_qa.md`, 공개 QA 10쌍을 형식 예시로 실행 시 주입, 근거는 CKU v3). 결과 `data_private/selection/gold_qa_v1/gold_qa.jsonl`.
- 구성: seen 100(비교 40, 원리 30, 정의 20, 이유 10; 개발 50 / 보고 50) + unseen 20(비교 8, 원리 6, 정의 4, 이유 2). 비교형은 CKU 비교 쌍에서 골랐고, **공개 QA가 이미 비교한 개념 쌍은 뺐다**. 영역은 라운드로빈으로 고르게.
- 점검: 120개 모두 첫 생성에서 형식 점검 통과(물음표 한 문장, 답 1~2문장 13~22어절, 평서형). 답 평균 17.6어절(공개 QA 평균 약 17). 기존 문항(공개 QA, 이전 공개 질문 11개, 평가셋 420, M1 학습 질문)과의 최대 문자 3-gram 유사도 0.73(중앙값 0.37).
- 표시: 15개는 공개 QA와 같은 개념을 다룬다(`touches_public_qa_concept`, 비교 쌍은 피했지만 단일 개념 문항은 겹칠 수 있음). 지우지 않고 포함/제외 두 가지로 분석한다.
- 검증: Claude 보조 검증(CKU 대조) → **사용자 검토가 최종**(`uv run python -m ktide.gold_qa_review`, 127.0.0.1:8772; 채택/수정/폐기, 보조 검증 의견은 눌러야 보임).
- Claude 보조 검증 결과(2026-12-06): 맞음 118, 수정 제안 2(gq-001 포함 관계 누락, gq-103 두 개념의 유도 관계 누락), 폐기 0. 질문 유형 불일치 1(gq-118: 원리형이지만 사실상 정의를 물음). 얇지만 맞다고 본 경계 사례 4(gq-028, gq-059, gq-091, gq-114). 같은 모델 계열의 보조 판정이므로 최종 판단은 사용자 검토로 한다.

- **사용자 검토 결과·최종 확정(2026-12-06)**: 120개 모두 사용 — 채택 118, 수정 2, 폐기 0. 최종 파일 `data_private/selection/gold_qa_v1/gold_qa_final.jsonl`(SHA-256 앞자리 501d8681b44a).
  - gq-103(비교): 두 개념의 관계(Bayes Rule이 조건부 확률 정의에서 나옴)를 보완한 답으로 수정(26어절, 1문장).
  - gq-118(Code Switching): "언어 변종"은 쓰지 않는 표현이라 영어 전문 용어 **language variety**로 교정, 문장 사이·문장 내부 전환을 inter-/intra-sentential switching으로 명시(27어절, 1문장). 질문의 같은 표현도 교정. 이 용어들은 CKU v3 카드에 없던 표기이며 사용자 판단으로 넣었다.
  - gq-016: 검토 도구에서 누락돼 채팅으로 채택 확정.
  - gq-001: 보조 검증이 포함 관계 보완을 제안했으나 사용자가 원본으로 채택.
  - 사용자는 120개 중 95개에서 보조 검증 의견을 열어 봤다(판단 기록 `user_review.json`의 `saw_verification`). 논문에는 검토자가 대부분 문항에서 보조 의견을 참고했다고 적는다.
- **용어 교정의 파급**: 같은 표기가 CKU v3 카드(`code_switching`, 2곳)에 있어 **CKU v3.1**(`cku_v3_1.jsonl`, 해당 카드만 교정, v3는 그대로 보존)을 만들었다. 평가셋 2문항(test_seen 1, dev 1)도 같은 표기를 쓰지만, 지금 고치면 M0~M2 채점과 비교가 깨지므로 평가셋 동결 때 함께 고치도록 `data_private/evalset/pending_fixes_v1.json`에 기록했다. 학습 데이터(M1~M4)와 번역표에는 없다.
