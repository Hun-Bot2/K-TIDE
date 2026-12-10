# 공개 데이터셋 감사

작성 2026-11-26. 두 단계로 했다.

- **카드·API 확인**: Hugging Face 데이터셋 카드, `huggingface.co/api/datasets/<id>`, datasets-server `/info`·`/splits`·`/first-rows`, AI Hub 공개 페이지. 로그인, 약관 동의, 접근 요청은 하지 않았다.
- **실제 다운로드 분석**: 라이선스가 학습과 모델 공개를 허용하는 데이터만 datasets-server가 제공하는 parquet로 받아 `ktide.public_audit`로 분석했다(§3). 결과 원본: `data_private/audit/public_datasets.json`(비공개, 개념별 매칭 수 포함).

표의 "확인 방식"은 **카드/API**(받지 않음)와 **다운로드 분석**을 구분한다. 확인하지 않은 통계는 쓰지 않는다.

## 1. 요청된 데이터셋

| 데이터셋 | 원천 | 라이선스(표기) | 접근 | 규모(/info) | 형태 | 확인 방식 | 판단 |
|---|---|---|---|---|---|---|---|
| lcw99/DistilQwen_100k_korean | alibaba-pai/DistilQwen_100k의 한국어 번역(번역 도구 미기재) | Apache-2.0 | 공개 | train 97,532 | 일반 지시(긴 마크다운 답) | 다운로드 분석 | §3 |
| alibaba-pai/DistilQwen_100k | DistilQwen2.5 학습 데이터 일부(교사 미기재) | Apache-2.0 | 공개 | train 100,000(카드 본문은 "10k"라 적어 API와 불일치) | 일반 지시, 영어(일부 중국어) | 다운로드 분석 | §3 |
| daekeun-ml/GLAN-qna-kr-300k | GLAN 방식 합성, 생성 모델 Phi-3.5-MoE-instruct(카드) | OpenRAIL + "PoC 목적" 면책 문구 | 공개 | train 303,581 | 교재식 QA(긴 답) | 다운로드 분석 | §3. 카드가 근거 없는 합성·환각 가능성을 경고, 사용 범위 문구가 모호 |
| DILAB-HYU/KoQuality | KoAlpaca-v1.1a·kullm-v2·OIG-small-chip2-ko에서 1.04% 선별 | CC-BY-4.0(원천 라이선스 별도 확인 필요) | 공개 | train 4,006 | 일반 지시 | 다운로드 분석 | §3 |
| beomi/KoAlpaca-RealQA | 카드 열람 불가 | API 태그 CC-BY-SA-4.0 | **gated**(로그인·동의 필요) | 확인 불가 | 확인 불가 | 카드 접근 불가 | **보류**: 사용자가 직접 접근 신청해야 함. ShareAlike |
| lcw99/wikipedia-korean-20240501-1million-qna | 한국어 위키백과 + LLM 생성 QA(생성 모델 미기재) | **미기재**(위키백과 원문은 CC BY-SA) | 공개 | train 990,023 | 문맥(위키 조각) 포함 QA | 다운로드 분석(5개 parquet 중 1개만, **표본**) | §3. 라이선스 불명 |
| raghu298/ml-interview-sft-dataset | 면접 준비 문서 15개 이상 + 수작업(원 문서 라이선스 불명) | Apache-2.0 | 공개 | train 566 | 면접 QA(긴 답, 코드 포함) | 다운로드 분석 | §3 |
| allenai/qasper | S2ORC NLP 논문 1,585편, 전문가 작성 질문·답(NAACL 2021) | CC-BY-4.0 | 공개 | 논문 수 train 888 / val 281 / test 416(카드: 질문 5,049) | 논문 단위 독해(문맥 의존) | 다운로드 분석(질문만) | §3. 개념 QA가 아니라 논문 세부 질문 |
| AI Hub 기술과학 문서 기계독해(71533) | 학술 논문·전문 출판물(경북대 등) | AI Hub 이용 정책: 학습용 허용, **제3자 제공 금지**, 해외 반출 별도 협약 | **로그인+승인, 내국인만** | 페이지 기준 QA 400,346 | 기계독해(문맥 의존) | 카드/페이지 | **제외**: 번들을 공개 HF에 올리는 우리 흐름과 충돌 |
| AI Hub 한국어 LLM 학습 데이터(71748) | 기증·공공 데이터, 저작권 만료 고전 등 | 레코드별 CCL + AI Hub 정책 | **로그인+승인, 내국인만** | 페이지 기준 SFT 1.3만 QA 등(머리 수치와 통계표 불일치) | 말뭉치·SFT·RLHF | 카드/페이지 | **제외**: 같은 이유 |
| LGCNS/KorQuAD_1.0 | 한국어 위키백과, SQuAD 형식 | 카드 본문: **CC BY-ND 2.0 KR** | 공개 | train 60,407 / val 5,774 | 추출형 독해 | 카드/API | **제외**: 변경 금지, 주제 무관 |
| K-University-AIED/level-aware-qa-dataset | 딥러닝 강의 자료 49개에서 GPT-4o 생성, 교차 검증·전문가 검토(카드) | **CC-BY-NC-ND-4.0**, 사용 전 저자 통보 요구 | 공개(통보 요구) | train 5,087 | 강의 기반 개념 QA, **1~2문장 답**(형식이 가장 가까움) | 카드/API(첫 행) | **제외(학습)**: ND·NC, 형식 변환·모델 공개와 충돌. 참고만 |

## 2. 추가로 찾은 데이터셋

| 데이터셋 | 라이선스(표기) | 규모(/info) | 내용 | 판단 | 확인 방식 |
|---|---|---|---|---|---|
| whoashish115/AI-Glossary-Reference | MIT | train 10,200 | 용어 + 한 문장 정의, 38개 범주(카드: NLP 385, Deep Learning 559, ML 629, Signal & Information Theory 177 등). 정의 작성 방식은 카드에 없음 | **후보**(한 문장 정의 = 우리 형식) | 다운로드 분석 §3 |
| smolify/smolified-ml-interview-teacher-distillation | Apache-2.0 | train 3,306 | 합성 증류(교사 미기재), "L1 vs L2" 같은 비교 질문 | 후보(압축·사실 확인 필요) | 다운로드 분석 §3 |
| khrisham/deep-learning-domain-qa | Apache-2.0(태그) | train 7,994 / val 999 / test 1,000 | instruction·response·topic·category. **카드 비어 있음**(출처 불명) | 주의 후보 | 다운로드 분석 §3 |
| NeuralVulture/ai-concepts-qa | Apache-2.0 | train 400 | 튜터 대화, 생성 모델 미기재 | 소규모, 출처 약함 | 카드/API |
| mjphayes/machine_learning_questions | **미기재** | 508 / 128 | 짧은 영어 ML QA | 라이선스 불명 → 제외 | 카드/API |
| prsdm/Machine-Learning-QA-dataset | **미기재**(카드 없음) | 101 | 기초 ML QA | 제외 | 카드/API |
| win-wang/Machine_Learning_QA_Collection | MIT(라이선스 불명 원천 포함) | 8,652 / 1,235 / 2,471 | StackOverflow식 디버깅 질문 다수 | 적합도 낮음 | 카드/API |
| cais/mmlu(machine_learning 등) | MIT | machine_learning test 112 | 영어 4지선다 벤치마크 | **평가 전용**, 학습 금지(오염) | 카드/API |
| openai/MMMLU(KO_KR) | MIT | test 14,042 | MMLU 한국어 번역 | **평가 전용** | 카드/API |
| HAERAE-HUB/KMMLU | CC-BY-ND-4.0 | 전체 train 208,522 / test 35,030 | 한국어 시험형 객관식 | 벤치마크·ND → 학습 금지 | 카드/API |

검토 후 제외: EunsuKim/CLIcK(라이선스 태그 없음, 문화·언어 객관식), skt/kobest_v1(분류 과제 벤치마크), LGAI-EXAONE/KMMLU-Redux·Pro(gated, NC-ND),
maywell/korean_textbooks(긴 교재 산문, MMLU 주제 파생 부분은 오염 위험), beomi/KoAlpaca-v1.1a(라이선스 표기 없음),
Nembi/llm-job-interview-dataset(50개, 면접 질문 생성용), aheadmint/machine-learning-glossary-ai(/info 오류, 홍보성 카드).

## 3. 다운로드 분석 결과

도구: `uv run --with pyarrow python -m ktide.public_audit`(2026-11-26). 토큰은 Qwen2.5 tokenizer로 데이터셋마다 무작위 5,000행 표본에서 잰 평균이다(총량은 평균 × 행 수의 **추정**).
개념 매칭: CKU 199개념의 영문명·약어·한글명·번역어가 **질문**에 나오는지(키워드). 일상어 겸용 용어(accuracy, attention, zero, 정확도 등)는 같은 질문에 ML/NLP 맥락어(모델, 학습, token 등)가 있을 때만 센다.
"개념 ≥k"는 unseen 25개념을 뺀 학습 대상 174개념 중 매칭 행이 k개 이상인 개념 수. 평가 오염은 한국어 데이터의 매칭 행과 평가셋 420문항의 문자 3-gram Dice ≥ 0.8.

| 데이터셋 | 범위 | 행 | 답 어절 중앙값(p90) | 형식 적합률¹ | 답 토큰 평균 | 질문 중복 | 개념 매칭 행 | 개념 ≥1/≥5/≥20 | unseen 매칭 행 | 평가 근접 중복 |
|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|
| lcw99/DistilQwen_100k_korean | 전체 | 97,532 | 220 (368) | 0.011 | 626.5 | 176 | 1,176 | 97 / 49 / 25 | 92 | 0 |
| alibaba-pai/DistilQwen_100k | 전체 | 100,000 | 299 (504) | 0.012 | 476.4 | 527 | 1,235 | 103 / 57 / 19 | 94 | — |
| daekeun-ml/GLAN-qna-kr-300k | 전체 | 303,581 | 242 (369) | 0.009 | 661.1 | 1 | 3,715 | 97 / 79 / 65 | 517 | 0 |
| DILAB-HYU/KoQuality | 전체 | 4,006 | 46 (190) | 0.232 | 210.0 | 19 | 19 | 14 / 0 / 0 | 3 | 0 |
| lcw99/wikipedia-korean-…-qna | **표본**(parquet 1/5) | 198,005 | 33 (95) | 0.445 | 153.8 | 990 | 419 | 28 / 8 / 4 | 13 | 0 |
| raghu298/ml-interview-sft-dataset | 전체 | 566 | 86 (139) | 0.004 | 198.6 | 35 | 201 | 81 / 11 / 2 | 18 | — |
| whoashish115/AI-Glossary-Reference² | 전체 | 10,200 | 12 (17) | 0.934 | 18.0 | 0 | 424 | 131 / 19 / 1 | 60 | — |
| smolify/…-teacher-distillation | 전체 | 3,306 | 73 (85) | 0.001 | 95.6 | **2,315** | 974 | 43 / 30 / 14 | 101 | — |
| khrisham/deep-learning-domain-qa | 전체(3 split) | 9,993 | 39 (57) | 0.236 | 49.6 | 68 | 4,957 | 93 / 64 / 40 | 677 | — |
| allenai/qasper³ | 전체 | 5,049 질문 | — | — | — | 434 | 489 | 60 / 23 / 6 | 14 | — |

¹ 답이 30어절 이하이면서 2문장 이하인 비율. ² 질문 자리에 용어(term), 답 자리에 정의. ³ 질문만 분석(답은 논문 근거 span이라 형식 비교 의미 없음). "—": 영어 데이터라 한국어 평가셋과의 근접 중복을 재지 않음.

**표본 정밀도(직접 판정, 데이터셋마다 무작위 매칭 행 25~40개, 판정 기준은 "질문이 그 개념 자체를 묻는가")** — 대략값이며 판정자 1명:

| 데이터셋 | 개념 자체를 묻는 질문 | 메모 |
|---|---|---|
| DistilQwen_100k_korean | 약 10/40 | 대부분 해당 용어가 나오는 코딩 과제이거나 다른 뜻(커넥션 풀링, 색 양자화, 수학의 임베딩) |
| khrisham | 약 22/25 | ML/DL 개념 질문, 답 39단어 내외. 출처 불명 |
| AI-Glossary | 정확히 같은 개념 약 8/25, 변형 개념 약 9/25, 다른 개념 약 8/25 | 예: Zero-Inflated Model이 zero_optimizer에 매칭 |
| wikipedia-korean-qna | 20/25가 도메인 관련(15개는 "인공신경망" 문서), 5/25 다른 뜻(새뮤얼 애덤스, LORA 미사일, 이스라엘 방위군 IDF, 디자인 패턴 어댑터) | 다양성 낮음 |
| GLAN-qna-kr | 20개 중 약 10개가 수업 범위(조건부 확률, GloVe, self-attention, FastText 등), 나머지는 약동학·해양 모델·CSS 등 | 질문이 여러 문항으로 된 과제형, 답이 김 |
| smolify | 20/20 개념 질문("What is X?", "Explain X vs Y") | 질문 중복이 매우 많음(고유 질문 약 1천 개) |

**키워드 매칭은 후보일 뿐이다.** 정밀도가 데이터셋에 따라 약 25%~90%로 크게 다르다.

## 4. 집계: 공개 데이터로 채울 수 있는 개념

학습 대상 174개념(unseen 25 제외) 기준, 키워드 매칭 행 수의 합. **단순 키워드 매칭 수치이고 품질 검증을 통과한 수치가 아니다**(검증 설계: `selection_validation.md`).

| 후보 풀 | 개념 ≥1 | ≥5 | ≥20 | 매칭 없음 |
|---|---:|---:|---:|---:|
| 라이선스 문제 없는 데이터(위 표에서 GLAN·위키 제외) | 158 | 108 | 80 | 16 |
| GLAN·위키 포함 | 159 | 116 | 96 | 15 |
| 영어 개념 QA 3종(khrisham, AI-Glossary, smolify) | 148 | 73 | 51 | 26 |

영어 개념 QA 3종에서 매칭이 없는 개념 26개는 대부분 **수업 고유의 세부 개념**이다: 정규식 세부(capture group, character class, anchor, quantifier), n-gram 평활화(add-k, backoff, stupid backoff), 토큰화 세부(case folding, rule-based tokenization, token learner, unigram LM tokenization), code point, BIOES tagging, term-document·word-context 행렬, response masking, online softmax, LM head 등.

## 5. 감사에서 확인한 사실

1. **한국어이면서 짧은 개념 QA인 공개 데이터는 라이선스가 허용되는 것 중에 없다.** 형식이 가장 가까운 level-aware-qa는 NC-ND, AI Hub는 재배포 금지.
2. 라이선스가 허용되는 한국어 데이터(DistilQwen_100k_korean, KoQuality)는 일반 지시 데이터라 개념 관련 행이 적고(1,176행, 19행) 답이 길다(형식 적합률 1~23%).
3. 개념 관련성이 높은 데이터는 **영어**다(khrisham, smolify, AI-Glossary, ml-interview). 답 길이는 AI-Glossary(한 문장)를 빼면 우리 형식보다 길다.
4. 따라서 공개 데이터를 쓰려면 **한국어 40어절 이하 형식으로 옮기는 단계(교사 재작성 + 검증)가 필수**다. 긴 답을 잘라내는 방식은 쓰지 않는다.
5. 매칭된 한국어 행 중 평가셋 근접 중복은 0건(3-gram Dice ≥ 0.8 기준). unseen 개념 매칭 행은 데이터셋마다 있으므로(예: khrisham 677행) 선별 단계에서 반드시 제외한다.
6. 매칭 행 중 영어 용어를 포함한 한국어 답의 비율: DistilQwen_100k_korean 0.92, GLAN 0.97, KoQuality 0.79, 위키 QnA 0.38(영어 용어 보존 정책과의 정합은 재작성 단계에서 맞춘다).
