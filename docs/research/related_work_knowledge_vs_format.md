# 관련 연구: 지식 습득과 형식 정렬의 분리, 암기와 활용의 분리

작성: 2026-12-10. 두 논문 모두 원문을 직접 열어 확인한 범위만 적는다. 확인하지 못한 부분은 "미검증"으로 표시한다.

## 1. Mix-CPT (Jiang et al., ICLR 2025)

"Mix-CPT: A Domain Adaptation Framework via Decoupling Knowledge Learning and Format Alignment."
ICLR 2025 proceedings / arXiv 2407.10804.

**확인 범위.** arXiv v1(2024-07) HTML의 초록, §1, §2(식 1~9), §3.1, §3.2.1, Table 1. ICLR 최종본 PDF는 텍스트를 추출하지 못해 읽지 못했다. Table 2, §3.3 ablation, 결론, 한계 서술은 미검증이다.

**핵심 주장.**
- "our core idea is to decouple knowledge learning and format alignment" (§2.1).
- 문제의식(초록): 기존 파이프라인(CPT → SFT → 정렬)은 "inefficient knowledge memorization due to a lack of awareness of knowledge utilization"을 낳는다. 또 적은 표본으로 지식 활용과 형식 정렬을 동시에 배우게 하는데, §1은 두 목표가 "can be divergent in model optimization"이라고 쓴다.
- **1단계, Knowledge mixture CPT (§2.2):** 도메인 원문, SFT 쌍, DPO 긍정 응답에서 템플릿과 역할 표지를 지우고 이어 붙인다. 이것을 한 번의 next-token prediction으로 학습한다. 근거는 "knowledge utilization is indeed a general capability that can be learned from general instructions"이다.
  망각을 줄이려고 Logit Swap Self-Distillation을 쓴다. 원 모델의 최상위 예측 토큰과 정답 토큰의 logit을 맞바꾼 분포를 teacher로 두는 reverse-KL 손실이다.
- **2단계, Format alignment (§2.3, §3.1):** CPT 이후 모델 기준 perplexity가 가장 낮은 표본만 골라 SFT 10K, DPO 5K를 학습한다. 의도는 "avoids introducing new knowledge during supervised fine-tuning", 즉 형식 단계에서 새 지식을 넣지 않는 것이다.
- **실험 (§3.1, Table 1):** Llama-3-8B base, 도메인은 Wiki, Math, Code다. CPT 말뭉치는 Wiki 약 4B, Math 약 0.7B, Code 약 1B 토큰이다.
  일반 CPT는 목표 도메인 성능을 반드시 올리지는 않았다(Code 58.75 → 55.64). Mix-CPT는 59.14였다.

**우리 설정과의 차이.** 규모가 다르다(수십억 토큰 CPT 대 수천 행 SFT). 기반 모델도 다르다(base 대 Instruct). 따라서 방법을 그대로 옮기지 않고 원리만 가져온다.

## 2. Memorization vs. Reasoning (Li & Goyal, Findings of ACL 2025)

"Memorization vs. Reasoning: Updating LLMs with New Knowledge." Findings of ACL 2025, pp. 25853–25874.

**확인 범위.** 본문 PDF 1~9쪽(§1~§8). 부록은 읽지 않았다.

**설정.** Knowledge Update Playground(KUP)를 만들었다. 1,000개 개체에 대해 가상의 지식 갱신 쌍(f_old → f_new)과 증거 뉴스 말뭉치(55.7M 토큰)를 구성했다. 모델은 Llama-3.1-8B와 Mistral-7B-v0.3이고, CPT 1 epoch, LR 1e-5다.

**평가 축.**
- direct probing(암기): 갱신된 사실 자체를 묻는다. 객관식 1K와 자유응답 4.2K로 구성된다.
- indirect probing(추론): 개체를 직접 언급하지 않고, 갱신된 사실을 써야 맞힐 수 있는 질문을 한다. 60문항이다.

**결과.**
- 모든 CPT 방법이 indirect probing에서 실패했다. 갱신된 사실을 반영한 답은 0.3~3.0%에 그쳤고, 답의 78.5~83.2%가 옛 지식을 따랐다(Table 7).
- 제안 방법 MCT는 direct probing을 크게 올렸다(Llama update vs. old 7.6% → 45.1%, Table 5). 그래도 indirect는 해결하지 못했다.
- 데이터 재작성(Rephrase, GPT-4o로 다른 문체로 재작성)은 일반 CPT보다 direct probing이 높았다(Llama 20.0 → 25.7, CoT 없이, Table 5).
- 원인·영향 같은 추상적인 질문은 이름·숫자 같은 세부 사항 질문보다 잘 맞혔다(§5.1, Table 6).
- **§6: "CPT perplexity does not suggest how well M_{>T} memorizes updated knowledge."** 정답 여부에 따라 증거 문서의 perplexity가 다르지 않았다. 새 지식의 perplexity가 더 낮아도 시험에서는 옛 지식을 골랐다.

**우리 설정과의 차이.** 이 논문은 원문 CPT로 갱신된 지식이 기존 지식과 충돌하는 상황을 다룬다. 우리는 QA 형식 SFT로 수업 지식을 넣고, 충돌보다 질문 형태의 일반화를 본다.

## 3. 우리 결과와의 연결 (집계 수치)

| 관찰 | 관련 연구 |
|---|---|
| 검증 NLL이 가장 낮은 설정이 아니라, NLL이 오히려 나빠진 긴 Full FT가 Judge 정답률이 가장 높았다 | Li & Goyal §6: perplexity가 지식 회상을 예측하지 못함 |
| 같은 답을 다양한 질문으로 학습(질문 다양화)하자 정답률이 크게 올랐다 | Li & Goyal의 Rephrase가 CPT보다 높은 결과(Table 5)와 같은 방향 |
| 학습 답을 그대로 출력한 답은 정답률이 높았고(54%), 새로 구성한 답은 낮았다(15%) | direct probing(암기) 대 indirect probing(활용)의 분리 |
| 지식 정확성은 올랐지만, 질문 형태에 대한 호응(부합성)은 거의 그대로였다 | Mix-CPT: 지식 학습과 형식 정렬은 다른 목표이며 따로 다뤄야 함 |

## 4. 실험 설계에 주는 시사점

1. **분해 지표:** 답변을 "학습 답 회상"과 "새로 구성"으로 나눠 따로 보고한다. 질문 형태에 맞는 답인지(형식 호응)도 지식 정확성과 별도 지표로 둔다.
2. **2단계 학습 검토 (Mix-CPT의 원리):**
   - 1단계는 모든 QA로 지식을 학습한다.
   - 2단계는 짧은 형식 정렬 학습이다. 1단계 모델이 이미 잘 맞히는 행(낮은 loss)만 골라, 질문 형태에 맞춘 답으로 학습한다. 형식 단계에서 새 지식을 넣지 않는다.
   - 단일 단계 학습(정렬된 데이터를 한 번에 학습)과 비교한다.
3. **Perplexity로 모델을 고르지 않는다:** 선택은 정답률 판정으로 한다. 두 연구 모두 같은 결론을 지지한다.
