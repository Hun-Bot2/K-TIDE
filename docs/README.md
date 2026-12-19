# 문서 안내

K-TIDE 저장소에서 무엇이 어디에 있는지 정리한 지도다. 공개 문서는 집계 수치만 담는다.

## 먼저 읽을 것

| 문서 | 내용 |
|---|---|
| [`../README.en.md`](../README.en.md) | 영어 요약 (해외 채용용) |
| [`../README.md`](../README.md) | 최종 모델 K-TIDE Soup 결과, 초기 모델 A0 vs Base, Full FT vs K-LoRA256, 추론 시점 실험 |
| [`../TECHNIQUES_REPORT.md`](../TECHNIQUES_REPORT.md) | 평가 체계, 데이터 구축, 학습 방법, 기법별 판정 전체 |
| [`progress/v2_0_final.md`](progress/v2_0_final.md) | v1.8 → v2.0 → 최종 모델: 모델 계보, 학습 시간, Dev3, 오답 노트 E |
| [`../AGENTS.md`](../AGENTS.md) | 작업 규칙(비공개 경계, 연구 무결성, 결과 표기 규칙), 현재 단계 |

## 모델 이름

| 공개 이름 | 내부 ID | 설명 |
|---|---|---|
| K-TIDE Soup | ABR | 최종 제출 모델 = (K-PA@8 + K-CFT@1 + K-RF)/3 |
| K-RF | R | 근거 → 결론 형식, v1.8 |
| K-PA@8 | v2.0 A_e8 | 재표현 질문 추가, epoch 8 |
| K-CFT@1 | v2.0 B_e1 | K-RF에서 이어 학습, epoch 1 |
| K-ETA | E | 오답 노트 학습, 미채택 |
| K-LoRA256 | L256 | LoRA rank 256, 제출 후 실험 |

## 단계별 기록 (`progress/`)

| 시기 | 문서 |
|---|---|
| 기반 구축 | `P1_baseline_B0.md`, `P2_lecture_audit.md`, `P2b_concept_map.md`, `P2c_concept_map_completion.md`, `P2d0_dedupe_filter.md`, `P2e_canonical_knowledge.md`, `P2g_slp_grounding.md` |
| 평가셋과 초기 학습 | `M0_baseline_evalset.md`, `M1_lecture_only_data.md`, `M1_training_data-v1.md`, `M3_M4_training_data-v1.md`, `assignment_training_data-v1.md`, `stage1_pool_v1.md` |
| v1.7 사고 유형 보강 | `reasoning_augmentation_v1_7.md` |
| v1.8 답 순서 실험 | `format_v1_8.md` |
| v2.0 ~ 최종 | `v2_0_final.md` |

## 결정과 연구 메모

- `decisions/`: ADR. ADR-0001은 `generation_config.json` byte-copy 규칙(greedy 디코딩 보장).
- `research/`: 데이터셋 감사, 목표와 일정, 기법 조사 메모.

## 로컬 전용 (git 미추적, 이 저장소를 내려받은 작업 환경에만 있음)

`data_private/` 아래에 있으며 공개하지 않는다. 경로만 적는다.

| 경로 | 내용 |
|---|---|
| `data_private/retrospective/RETROSPECTIVE.md` | 시행착오와 의사결정 D1–D10 |
| `data_private/retrospective/STUDY_GUIDE.md`, `STUDY_LoRA_rank.md` | 공부 자료(주제별 수학, 손 계산, 논문 링크) |
| `data_private/retrospective/EXTERNAL_REVIEW_1219.md` | 외부 모델 리뷰 해석, 수정 목록, 면접 대비 |
| `data_private/retrospective/REVIEW_PROMPTS.md` | 외부 리뷰용 프롬프트 |
| `data_private/agent/DESIGN.md` | tool calling·MBR 실험 설계와 결과 |
| `data_private/evalset/dev3/` | Dev3 평가셋, 채점 스크립트와 점수 |
