# 1단계 지식 풀 v1 (공개 ML/NLP QA, 재작성 없음)

작성 2026-12-07. 집계 수치만 기록한다. 데이터는 `data_private/train/stage1_pool_v1/`(비공개).

## 배경

A1(과제 QA 1.15K, LoRA 108 step)은 Judge 제약 점수를 4.94까지 올렸지만 Judge 정확성은 약 2.5/5에 머물렀고 M2와 유의한 차이가 없었다.
사용자 결정(2026-12-07): 지금까지는 시스템 구축·검증 단계로 보고, 데이터를 크게 늘려 DistilQwen2.5 수준으로 학습한다.

- 1단계(지식): 공개 개념 QA를 **원문 그대로**(대부분 영어, 긴 답) 학습한다. 교사 재작성 비용이 없다.
- 2단계(형식): 과제 QA(한국어 1~2문장, 영어 원어 용어)로 형식을 복원한다.
- Full fine-tuning(DistilQwen2.5: lr 1e-5, 3 epoch)과 LoRA를 같은 데이터로 비교한다.
- Large Language Monkeys식 반복 샘플링은 평가 노트북이 질문당 greedy 답 하나만 만들기 때문에 추론 단계에서는 쓸 수 없다. 쓴다면 학습 데이터 구축(여러 답 생성 → CKU 대조 검증 → 통과한 답으로 재학습) 단계에서 쓴다.

## 구성

생성기 `ktide.train_data.stage1_pool`. 감사(`ktide.public_audit`) 때 내려받은 parquet 캐시를 읽고, 파일별 SHA-256을 요약 파일에 남긴다.

| 원천 | 라이선스 | 규칙 | 행 |
|---|---|---|---:|
| khrisham/deep-learning-domain-qa | Apache-2.0(태그, 카드 비어 있음) | 전 split, 고정 템플릿에서 질문만 추출 | 9,143 |
| whoashish115/AI-Glossary-Reference | MIT | ML/NLP 계열 10개 범주 + 개념 매칭 행, 질문은 "What is X?" 고정 템플릿 | 3,151 |
| smolify/smolified-ml-interview-teacher-distillation | Apache-2.0 | 질문당 답 하나 | 852 |
| raghu298/ml-interview-sft-dataset | Apache-2.0 | 보기 없는 퀴즈 행 제외 | 497 |
| lcw99/DistilQwen_100k_korean (개념) | Apache-2.0 | 일상어가 아닌 개념 용어 + ML/NLP 문맥어가 있는 질문 | 481 |
| alibaba-pai/DistilQwen_100k (개념) | Apache-2.0 | 같은 규칙, 한국어판에서 이미 뽑은 행 제외 | 72 |
| lcw99/DistilQwen_100k_korean (일반) | Apache-2.0 | 개념 매칭 없는 행 무작위(seed 0), 20K까지 채움 | 5,804 |
| **합계** | | 도메인 14,196 + 일반 5,804 | **20,000** |

- 언어: 영어 13,913 / 한국어 6,087. 토큰(질문+답, Qwen) 합계 약 481만, 중앙값 78.
- 공통 필터: 빈 행, 1,024토큰 초과, 정규화한 질문의 완전 중복, 평가셋·Gold QA·교수님 공개 질문과 문자 3-gram Dice 0.8 이상(최대 잔존 유사도 0.79). 영어 행이 한국어 평가 질문을 번역한 경우는 3-gram으로 잡히지 않는다(한계).
- 개념 키워드 매칭(검증 전 후보): 1개 이상 168개념, 5행 이상 95개념. unseen 평가 개념에 걸린 행은 과제 트랙용으로 남기고 `touches_unseen`으로 표시한다(연구 트랙은 제외).
- 일반 한국어 조각은 행 수로는 29%지만 답이 길어 토큰으로는 절반을 넘는다. `source_role`로 빼고 학습할 수 있다.

## 점검 과정

표본을 보며 규칙을 세 번 고쳤다(재작성이 아니라 기계적 정리와 필터).

1. khrisham 질문이 모두 "Topic/Difficulty/Question:" 템플릿에 싸여 있어 질문만 남겼다. 그 결과 주제만 다른 같은 질문 850개가 중복으로 걸렸다.
2. ml-interview의 퀴즈 행(보기 없이 "정답: b)"만 있는 답) 31개를 뺐다.
3. DistilQwen 개념 매칭에 엉뚱한 행이 많았다(일상어 "zero", 약어 "F1" 등). 일상어가 아닌 개념 용어와 ML/NLP 문맥어를 함께 요구하자 표본 15개 중 약 12개가 관련 있는 행으로 바뀌었다(이전 약 절반).

## 다음

- 워크스테이션에서 1.5B Full fine-tuning 메모리 확인(1,024토큰).
- 1단계(Full FT / LoRA) → 2단계(과제 QA) → dev 156·Gold QA 120 채점, A1과 같은 문항 쌍 비교.
