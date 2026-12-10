# Gold Relevance Set 라벨링 지침 (v1)

`selection_validation.md` §2·§7의 Gold Set을 라벨링할 때 사용자(정답 라벨)와 Claude(보조 라벨, 독립 라벨러 아님)가 **같은 지침**을 따른다. 기준은 교수님 공개 QA의 형식이다(§7).
라벨러는 질문과 답만 본다. 어느 데이터셋에서 왔는지, 키워드·의미 유사도 점수, 층, 선별 여부는 보지 않는다.

## 항목

| 항목 | 값 | 판단 기준 |
|---|---|---|
| `relevant` | yes / no / unsure | 질문이 **CKU 개념 자체**(정의, 원리, 목적, 한계, 비교, 흔한 오해, 결과, 계산)를 묻는가. 그 개념을 이용한 코딩 과제, 다른 분야에서 같은 단어를 쓴 경우(예: 커넥션 풀링, 색 양자화, 수학의 임베딩), 특정 논문·문서의 세부 사실은 `no`. 판단이 어려우면 `unsure` |
| `cku_ids` | CKU ID 목록(0개 이상) | 질문이 묻는 개념. 여러 개념의 비교면 모두. `relevant=no`면 비움 |
| `question_type` | definition / mechanism / purpose / limitation / comparison / misconception / result / calculation / other | 질문이 요구하는 답의 종류. 두 유형이 섞이면 주된 쪽 |
| `answer_correct` | correct / partial / wrong / cannot_judge | 원문 답이 해당 CKU의 정의·원리와 맞는가. 핵심이 맞고 사소한 누락이면 `partial`, 핵심이 틀리면 `wrong`, 개념이 CKU 범위를 넘어 판단할 근거가 없으면 `cannot_judge`. 답 형식(길이, 언어)은 보지 않는다 |
| `usable` | yes / no | 40어절 이하 한국어 답으로 옮겨도 의미가 유지되는가. 문맥(지문, 코드, 표)이 있어야 답할 수 있으면 `no` |
| `note` | 자유 | 판단 근거가 애매할 때 한 줄 |

## 예시(가상, 공개 데이터가 아님)

| 질문 | relevant | cku_ids | type | 이유 |
|---|---|---|---|---|
| "Explain L1 vs L2 regularization." | yes | regularization | comparison | 개념 자체의 비교 |
| "파이썬으로 감성 분석 도구를 만드는 방법은?" | no | — | other | 개념을 쓰는 코딩 과제 |
| "RabbitMQ 연결 풀링 설정 방법은?" | no | — | other | 다른 분야의 같은 단어 |
| "Batch size가 경사 하강법에 주는 영향은?" | yes | gradient_descent, minibatch | result | 개념 간 관계 |

## 일치도

- 사용자 검토 표본(100개)에서 `relevant`의 Cohen's κ를 계산한다(yes/no만, unsure는 따로 집계).
- κ < 0.6이면 불일치 사례를 보고 지침을 고친 뒤 Claude 라벨을 다시 만든다. 최종 Gold에서 사용자 라벨이 있는 문항은 **사용자 라벨을 정답**으로 쓴다.
- `answer_correct`는 사용자 표본의 결과를 따로 보고한다(Claude가 재작성 검증도 맡아 완전히 독립이 아니기 때문).
