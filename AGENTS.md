# AGENTS.md — K-TIDE 작업 규칙

이 파일은 이 저장소에서 일하는 모든 코딩 에이전트(Codex, Claude Code 등)가 따르는 규칙이다.
규칙이 사용자 지시와 충돌하면 작업을 멈추고 사용자에게 확인한다.

## 1. 프로젝트 요약

- 목표 1: 교수님 비공개 평가(수업 전체 범위에서 무작위로 출제되는 한국어 NLP/ML 질문)에서
  `Qwen/Qwen2.5-1.5B-Instruct` SFT 모델의 성능을 높인다.
- 목표 2: 성능 개선 방법을 정량적으로 검증하여 ACL 형식 논문으로 작성한다.
- K-TIDE는 모델 구조가 아니라 데이터 구축 및 Fine-tuning 방법론의 이름이다.
- 답변 조건: 한국어, 공백 기준 40어절 이하, 최종 답만 출력.
  NLP, SFT, Tokenizer, LoRA, Embedding 등 지정된 전문 용어는 영어 원어를 유지한다.
- 이 기준은 자체 학습·추론·평가에 적용한다. 교수님 원본 노트북과 과거 결과는 당시 조건의 기록이다.

## 2. 현재 단계

- 완료(시스템 구축·검증 단계): P0~P2 강의 분석, CKU v3/v3.1, 평가셋 v1(dev 156), Gold QA 120,
  M0~M2 LoRA, 과제 모델 A1(`docs/progress/assignment_training_data-v1.md`), Judge 채점기·오차 범위, W&B 뷰.
- 진행 중(2026-12-07 사용자 결정): **데이터 확장 + DistilQwen2.5식 학습.** (A2/A3는 하이퍼파라미터만 따름. 2026-12-08부터 교사 재작성 실험: `docs/research/rewrite_experiment.md`)
  1단계(지식) = 공개 ML/NLP QA를 재작성 없이 그대로 학습(`ktide.train_data.stage1_pool`, 약 20K),
  2단계(형식) = 과제 QA로 한국어 40어절 이하 형식 복원. Full fine-tuning과 LoRA를 같은 데이터로 비교한다.
  추론 시 반복 샘플링은 교수님 노트북(단일 greedy)에서 불가하므로, 쓴다면 학습 데이터 구축 단계에서만 쓴다.
- **완료(2026-12-12): v1.7 사고 유형 보강 실험(arm B/C vs A0).** B와 C 모두 A0를 넘지 못해 A0를 유지한다(`docs/progress/reasoning_augmentation_v1_7.md` §9). 기법 전체 정리는 `TECHNIQUES_REPORT.md`, Base 대비 A0 비교는 `README.md`.
- **완료(2026-12-18): 최종 모델 ABR** = (v2.0 A_e8 + v2.0 B_e1 + R)/3 가중치 평균, HF model repo commit `1b3289d2`. 오답 노트 E와 ABR+E는 Dev3 sealed에서 기준 미달로 미채택. 정리: `docs/progress/v2_0_final.md`.
- **완료(2026-12-19, 제출 후): K-LoRA256**(LoRA r256, Dev3 dev 391 vs Soup 411, p = 0.25, 동등성 미검정)와 **추론 시점 실험**(계산기 tool calling V3, MBR V2: 둘 다 미채택). 공개 요약: `README.md`.
- **현재 단계(2026-12-19 ~ 2027-02): 포트폴리오 품질 개선과 소규모 논문 제출 준비.** 제출 모델(ABR = K-TIDE Soup)은 바꾸지 않는다.
  외부 모델 리뷰에서 지적된 과장·불일치 수정이 우선이다. 문서 위치 안내: `docs/README.md`.
- **결과 표기 규칙(2026-12-19 외부 리뷰 반영):** p ≥ 0.05는 "차이를 보이지 못했다"로 쓰고 "같은 수준/동등"이라고 쓰지 않는다(동등성은 마진을 정해 따로 검정).
  채점기가 둘 이상이면 둘 다 보고한다. 관찰과 원인 설명을 구분한다(통제 실험 없이 "때문에"라고 쓰지 않는다).
  학습 시간은 학습 중 평가 시간이 포함됐는지 밝힌다. 데이터 풀 행 수와 실제 학습 행 수를 구분한다.
- 공개 데이터는 라이선스가 학습·모델 공개를 허용하는 것만 쓰고(`docs/research/dataset_audit.md`), 출처를 행마다 남긴다.
  새 외부 데이터 원천 추가와 규모 확대(예: 100K)는 사용자 승인 후에 한다.
- **최우선 목표(2026-12-10 사용자 결정): 과제 만점과 Hall of Fame.** 기존 방법이나 평가 체계를 지키는 것은 목적이 아니다.
  새 증거가 나오면 방향을 바로 바꾸고, 이 파일의 규칙도 필요할 때 고친다(비공개 경계 §3과 연구 무결성 §4는 유지).
  과제 QA(강의·CKU 기반)의 교사 합성·재작성은 이 목표 아래에서 별도 승인 없이 진행하고, 진행 사실과 규모를 보고한다.
- **답변 표기(2026-12-10 사용자 결정):** 전문 용어는 영어 원어로 쓴다(SFT, LLM, Embedding, Fine-tuning 등).
  어색한 영어→한국어 번역투는 교수님 감점 대상이다. 질문 쪽 한국어 용어(언어모델, 임베딩)는 입력 다양성으로 학습에 넣는다.
  답의 첫머리는 질문 형태에 호응한다(예/아니오 질문은 "아니다/그렇다"로 시작, 정의 질문은 정의로 끝냄).
  표준 영어 명칭이 있는 일반 기술 용어(Scalar, Corpus, Code Point 등)도 영어로 둔다(2026-12-11 사용자 결정).
  학습, 모델, 데이터, 문장, 단어, 확률 같은 일상어는 한국어로 쓴다.
- **답 순서(2026-12-14 사용자 결정, 위 첫머리 규칙을 대체):** 계산·판별(예/아니오)·다개념 문항은 근거를 먼저 쓰고
  결론(값, "따라서 그렇다/그렇지 않다")을 마지막에 쓴다. greedy 디코딩에서 결론을 먼저 쓰면 계산 전에 값을 확정한다.
  정의형은 짧게 그대로. 모든 답은 1~2문장(교수님 Judge의 Constraints 기준), 40어절 이하.
  교수님 hidden 10문항은 다개념·수학 풀이 등 어려운 문항으로 출제된다(교수님 언급, 공개 질문 점수는 이미 천장).

### 두 개의 문서 트랙

- **트랙 A — 과제 보고서** (`report_course/`, gitignore): 교수님께 제출. 과제 조건, 교수님 노트북, 공개 질문 결과를 다룰 수 있다.
- **트랙 B — 학회 논문** (`paper/`, 공개): NAACL 2027 SRW. **과제·채점·교수님 평가를 언급하지 않는다.** 집계 수치만 쓴다.
- 두 트랙의 내용을 섞지 않는다. 트랙 A 내용을 `paper/`나 공개 문서에 옮기지 않는다.
- 상세: `docs/research/goals_and_timeline.md`

## 3. 비공개 경계 (가장 중요)

이 저장소는 **공개(PUBLIC) GitHub 저장소**다. 다음은 절대 커밋하거나 외부에 공개하지 않는다.

| 비공개 대상 | 위치 |
|---|---|
| 교수님 강의 PDF 및 노트북 | `NLP/` (읽기 전용) |
| 공식 교재 SLP 일부 장(All rights reserved) | `Speech-Language/` (읽기 전용, `_excluded/`는 범위 밖이므로 사용 금지) |
| 교재에서 파생한 텍스트·근거 | `data_private/external/slp/` |
| 교수님 평가 노트북 원본 | `data_private/professor/TEST_Qwen25_SFT.ipynb`, 루트의 `TEST_Qwen25_SFT.ipynb` |
| 교수님 공개 질문 11개, 모델 답변, Judge 결과 | `runs/`, `data_private/colab_outputs/` |
| 강의에서 추출한 텍스트·이미지·용어집·QA 등 모든 파생 데이터 | `data_private/` 아래에만 저장 |
| 모델 가중치, 제출 ZIP | `*.safetensors`, `*.zip`, `checkpoints/`, `submission/` |
| API 키 | `.env` |

규칙:

- 강의 자료에서 파생된 산출물은 **반드시 `data_private/` 아래**에 저장한다
  (예: `data_private/extracted/`, `data_private/audit/`). 그 밖의 경로에 쓰지 않는다.
- 공개 가능한 것은 코드, 설정, 연구 문서, **집계된 수치**뿐이다. 문서와 코드, 테스트에
  교수님 질문 원문, 강의 원문 문장, 모델 답변 원문을 넣지 않는다.
- **예외(2026-11-26 사용자 결정):** Colab 실행용 번들과 그 결과(`data_private/colab/`, 학습 결과 ZIP)는
  Hugging Face dataset repo `HunBot/K-TIDE-Dataset`(사용자 결정으로 **공개**)에 올린다.
  공개 범위는 사용자가 관리한다. GitHub 저장소에는 여전히 커밋하지 않는다.
- **예외(과제 요건):** 최종 과제 모델 ZIP은 테스트 노트북의 `MODEL_ZIP_URL`로 받을 수 있도록 공개 다운로드 위치
  (Hugging Face 공개 repo)에 올린다. 가중치는 여전히 GitHub에 커밋하지 않는다.
- `.gitignore`를 약화하지 않는다. `git add -A` 전에 `git status --short`로 확인한다.
- `git push`, 공개 저장소 생성, 공개 링크 생성은 사용자가 명시적으로 요청할 때만 한다.
- 커밋 전 `uv run pytest -q`를 실행한다. `tests/test_privacy.py`가 비공개 파일 추적을 막는다.

## 4. 연구 무결성

- 실행하지 않은 결과, 수치, 그래프를 만들어 내지 않는다. 가설을 사실처럼 쓰지 않는다.
- 생성된 답변을 수정하거나 요약하지 않는다. 어절 기준을 넘거나 실패한 답변도 지우지 않고 기록한다.
- `runs/` 아래의 기존 실행 결과를 덮어쓰지 않는다(새 run 디렉터리를 만든다).
- 논문 인용은 원문을 직접 확인한 것만 사용한다. 확인하지 않은 항목은 미검증으로 표시한다.
- PDF의 이미지, 수식, 다이어그램에서 확인되지 않은 내용을 추측해서 지식으로 저장하지 않는다.
- **이미지 판독(시각 분석)은 작업 지시문이 요청한 경우에 허용한다**(예: P2d, P2e 작업 1).
  이때 페이지 이미지를 직접 보고 **보이는 것만** 기록하며, 판독 결과에는 `method: "visual_read"`와
  신뢰도를 남긴다. 읽을 수 없는 부분은 추측하지 말고 읽지 못한 이유를 기록한다.
  작업 지시문이 이미지 판독을 요청하지 않았다면 텍스트 추출이 불충분한 페이지는 "시각 분석 필요"로 표시만 한다.
- 대형 모델(Teacher)이 작성한 지식은 강의 근거와 섞지 않고 `provenance: "llm_teacher"`로 분리해 저장한다.
  외부 자료는 실제로 열어 본 것만 출처로 적는다.

## 5. 교수님 평가 노트북 규칙

- 교수님 노트북은 수정하지 않는다. 입력은 `MODEL_ZIP_URL`만 허용된다.
- 제출 모델은 원본 Qwen의 Tokenizer, Chat Template, Special Tokens를 유지한다.
  Chat Template이나 Tokenizer 설정으로 System Prompt, Glossary, 예시 답변을 삽입하지 않는다.
- **ADR-0001:** `generation_config.json`은 원본 파일을 바이트 그대로 복사해서 제출한다.
  `save_pretrained`가 `transformers_version`을 4.57.1로 바꾸면 교수님 노트북의 greedy
  decoding이 sampling으로 바뀐다(`docs/decisions/0001-*.md`).
- 양자화하지 않는다. 최종 제출은 비양자화 Full Model safetensors ZIP이다.

## 6. P2 강의 자료 분석 가이드

입력: `NLP/` 의 PDF(읽기 전용). 원본 파일을 이동하거나 수정하지 않는다.

조사 항목:

- 파일별 주제, 페이지 수, 언어(한국어/영어/혼합), 추출 가능한 텍스트 비율
- 중복 파일: 완전히 같은 파일(해시 기준)과 같은 강의의 다른 버전(예: `(1)` 사본,
  `Tokenization` 계열, `Transformer` 계열)을 구분한다.
- 페이지 유형: 텍스트 중심 / 수식·표 / 정보성 이미지·다이어그램 / 장식용 / 표지·목차
- 핵심 개념 목록. 여러 파일에 겹치는 개념은 하나로 통합하고 출처를 모두 남긴다.
- 불완전한 정의, 누락된 원리, 이미지에만 있는 설명(외부 자료 보강 후보)

산출물 규칙:

- 모든 항목에 출처를 `{"file": ..., "page": ...}` 형태로 남긴다(페이지는 1부터 센다).
- 기계가 읽는 결과는 `data_private/audit/` 아래 JSON 또는 JSONL(UTF-8, `ensure_ascii=False`)로 저장한다.
- 공개 가능한 요약(파일 수, 페이지 수, 페이지 유형 비율 같은 집계 수치만)은
  `docs/progress/P2_lecture_audit.md`에 쓴다.
- 평가셋은 이 분석을 바탕으로 개념을 분류한 뒤 Stratified Sampling으로 만든다(P2 이후 단계).

## 7. 개발 환경과 명령어

- Python 3.12, `uv`. 의존성 추가는 현재 단계에 필요한 최소한으로 하고 `uv add`를 쓴다.
- 교수님 노트북과 버전을 맞춘 패키지(`transformers==4.57.1` 등)는 바꾸지 않는다.

```bash
uv sync                                   # 환경 구성
uv run pytest -q                          # 테스트
uv run ruff check src tests               # lint
uv run python -m ktide.generate --model-dir <dir> --condition <ID>   # 답변 생성
uv run python -m ktide.ingest <colab_output.txt> --condition <ID>     # Colab 출력 등록
uv run python -m ktide.judge <run_dir> --backend codex                # 교수님 Prompt로 채점
uv run python -m ktide.check_generation_config <model_dir>            # 실제 디코딩 설정 확인
```

## 8. 코드 구조

```text
src/ktide/
  professor.py               교수님 노트북을 실행 시점에 파싱(상수 + 함수 원문 실행)
  generate.py                교수님 load_model/answer_questions로 답변 생성, run 저장
  ingest.py                  외부(Colab) 출력을 run으로 등록
  judge.py                   Evaluation A: 교수님 Judge Prompt 채점
  metrics.py                 Evaluation B: 40어절, 문장 수, 언어 혼용 등 규칙 기반 지표
  artifacts.py               run 디렉터리, 스키마, 환경 정보
  check_generation_config.py 실제 적용되는 디코딩 설정 점검
docs/decisions/              결정 기록(ADR)
docs/progress/               단계별 진행 기록(집계 수치만)
```

새 모듈은 그 단계에서 실제로 필요할 때만 추가한다. 빈 파일이나 쓰지 않는 디렉터리를 미리 만들지 않는다.

## 9. RunPod 사용 중 토큰과 비용 관리

- Mac 발열로 다른 작업이 방해되므로 학습·대량 추론·대규모 모델 연산은 먼저 사용자에게 전용 Pod를 요청한다. Pod가 꺼졌거나 연결되지 않아도 Mac에서 재시작하지 않는다. 가벼운 파일 검사와 코드 준비만 로컬에서 진행한다.
- 유료 Pod를 쓰기 전에 로컬에서 데이터, 환경, 실행 명령, 시간 상한, 결과 보존 경로를 준비한다.
- 한 실험을 시작하면 정상 종료·실패·시간 초과까지 한 번의 차단 대기로 기다린다. 이 동안 GPT·Claude 호출, 중간 보고, 반복 로그 조회, 다른 분석을 하지 않는다. 사용자의 직접 중단 지시는 즉시 따른다.
- SSH가 끊기거나 모델 호출 한도에 도달해도 실험이 끝나도록 Pod 안에서 독립적으로 실행한다. 종료 상태는 기계적으로 판정하고, 답변·기록·가중치를 정지 후에도 읽을 수 있게 보존한다. 임시 컨테이너 디스크에만 두지 않는다.
- **현재 사용자가 직접 Stop한다.** 결과 회수·보존 여부와 정상 종료·실패·시간 초과를 즉시 사용자에게 알린다. Stop·삭제·임의 재가동을 실행하지 않는다.
- `src/ktide/train/pod_job.py wait`로 SSH 연결과 별개의 세션에서 한 번 실행하고 종료까지 기다릴 수 있다. 종료 제한은 학습 명령에 적용하므로 환경 설치·전송·보존을 포함한 총 사용 시간과 구분한다. 복구용 개인키는 로컬에만 둔다.
