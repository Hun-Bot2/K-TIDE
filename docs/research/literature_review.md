# 선행 연구 검토: 목표 과제용 데이터 선별과 학습 규모

작성 2026-11-26. 열람은 원문(ACL Anthology·PMLR 랜딩 페이지, arXiv HTML 본문, 저장소 README, 데이터셋 카드)으로 했다.
도구 한계: arXiv HTML은 약 4만 자까지 원문 그대로 읽혔고 나머지는 도구의 요약으로만 받았다. 요약으로만 본 내용은 **[요약]**으로 표시하고 근거로 쓰지 않는다.
ACL PDF는 대부분 압축 바이너리로 받아져 읽지 못했다(각 항목에 기록).

판정 기준 — Reading Status: **원문 열람 완료**(방법과 핵심 실험 조건·결과를 원문으로 확인) / **부분 열람** / **Abstract만 열람** / **미열람**.

Judge 불확실성 관련 문헌(Miller, Rating Roulette 등)은 `judge_uncertainty.md` §1에 같은 원칙으로 정리했다.

---

## 1. DistilQwen2.5

| 항목 | 내용 |
|---|---|
| Title | DistilQwen2.5: Industrial Practices of Training Distilled Open Lightweight Language Models |
| Publication | ACL 2025 Industry Track (Vol. 6), pp. 32–42, DOI 10.18653/v1/2025.acl-industry.4 — ACL Anthology 랜딩 페이지로 확인. arXiv 2504.15027v1 |
| URL | https://aclanthology.org/2025.acl-industry.4/ · https://arxiv.org/abs/2504.15027 |
| Code | 본문에 저장소 링크 없음(모델·데이터를 HF에 공개했다고만 기술) |
| Reading Status | **원문 열람 완료**(§1–§6, Limitations 원문). 그림 5·6의 수치와 부록은 읽지 못함 |
| Reading Date | 2026-11-26 |
| Evidence | §3.1(black-box 4개 에이전트), Table 1, §3.2(top-K logits), §4.1(설정), §4.5, §4.6 Table 2, §4.8(본문만), §5 Table 3 |
| Findings | 시드: OpenHermes-2.5, Cleaned Alpaca, LCCD, 사내 데이터(**규모는 본문에 없음**). 확장·재작성·선택·검증 에이전트(교사 GPT-4/4o, Qwen-max) → SFT. 이어서 Qwen2.5-14B/32B/72B의 top-10 logits로 white-box KD. 학생 Qwen2.5 0.5B~7B, lr 1e-5, 3 epoch, A800×8(배치·LoRA 여부는 본문에 없음). Table 1의 1.5B: AlpacaEval LC 6.69 → 13.30(black-box) → 13.69(+white-box), IFEval strict-prompt 40.11 → 73.02 → 74.49. §4.8: 데이터가 늘수록 이득이 줄고, 큰 교사의 이점은 10K~100K 규모에서 뚜렷(본문 서술, 수치 없음) |
| Limitations | 저자: 교사 품질에 묶임, 도메인·언어 일반화는 범위 밖, 도메인 적용은 추가 작업 필요. 그 외: 영어 일반 벤치마크 중심, 데이터 규모·배치 등 재현 정보 누락 |
| Applicability | black-box 단계(제약 아래 재작성, 선택, 검증)는 공개 데이터를 우리 답변 형식으로 다듬는 데 참고 가능. white-box는 교사 logits가 없어 불가 |
| Decision | black-box 아이디어 **보류**(공개 데이터 재작성 단계에서 필요할 때만), white-box **제외**(logits 없음) |
| 재확인(2026-12-07) | arXiv HTML v1 본문 재열람. **학습 방식(Full FT/LoRA)은 본문에 없다**(§4.1은 lr 1e-5, 3 epoch만). lr 1e-5는 보통 Full FT에서 쓰는 값이라 Full FT로 **추정**할 수 있으나 저자 서술은 아니다. 배치·optimizer·시퀀스 길이·정밀도·데이터 규모도 없다. 1.5B의 큰 향상은 지시 따르기 지표(IFEval strict-prompt 40.11 → 73.02 → 74.49)이고 MT-Bench STEM은 9.65 → 9.28로 오히려 낮다(Table 2). §5.2: 일반 도메인용이며 도메인 적용은 추가 작업이 필요하다고 명시 |

## 2. LESS

| 항목 | 내용 |
|---|---|
| Title | LESS: Selecting Influential Data for Targeted Instruction Tuning |
| Publication | ICML 2024, PMLR 235, pp. 54104–54132 — PMLR 페이지로 확인. arXiv 2402.04333 |
| URL | https://proceedings.mlr.press/v235/xia24c.html · https://arxiv.org/abs/2402.04333 |
| Code | https://github.com/princeton-nlp/LESS (MIT, README 열람) |
| Reading Status | **원문 열람 완료**(§1–§8, Tables 2–6, Limitations 원문). 부록 수치는 [요약]이라 사용 안 함 |
| Reading Date | 2026-11-26 |
| Evidence | §3.1–3.2, §4.1–4.2, §5.1–5.3 Table 2·3, §6.1 Table 4·5·6, Limitations |
| Findings | 소수의 목표 과제 예시와 후보 데이터의 LoRA 기울기(Adam 보정) 코사인 유사도로 상위 5% 선택. 후보 약 270K(Flan V2, CoT, Dolly, OASST1), 모델 Llama-2-7B/13B, Mistral-7B, seed 3개 평균. Table 2: 5% 선택이 전체 데이터보다 높은 칸과 낮은 칸이 섞임(예: Llama-2-7B MMLU 50.2 vs 51.6, TydiQA 56.2 vs 54.0). Table 3: BM25 등 기준선보다 높음(Llama-2-7B MMLU 50.2 vs BM25 47.6, 무작위 46.5). 비용(Table 4, A100 시간): warmup 66h, 기울기 계산 48h, 저장 17.7GB. Table 5·6: warmup 없는 기울기는 성능이 낮음 |
| Limitations | 저자: warmup 필요, 긴 생성에서 토큰 평균 기울기는 거친 근사, 중복을 과대평가, 계산 비용 큼. 그 외: 영어 벤치마크, 우리 규모(후보 수천~수십만, 1.5B)에서 미검증 |
| Applicability | 우리 280 QA를 목표 예시로 쓰면 원리상 가능하나, Qwen·한국어 적용 공수와 비용 대비 이득이 불확실 |
| Decision | **보류** — 무작위·임베딩 유사도 선별을 먼저 하고, 그 차이가 클 때 후속 비교로 고려 |
| 우리 설계와의 연결 | `selection_validation.md` §3.1: 선별 방법 비교에서 LESS를 1차로 넣지 않는 근거(Table 4 비용). 키워드 순위 실험군(Keyword)은 LESS Table 3의 BM25 기준선과 같은 성격 |

## 3. Data Diversity Matters for Robust Instruction Tuning (QDIT)

| 항목 | 내용 |
|---|---|
| Title | Data Diversity Matters for Robust Instruction Tuning |
| Publication | Findings of EMNLP 2024, pp. 3411–3425, DOI 10.18653/v1/2024.findings-emnlp.195 — 랜딩 페이지로 확인. arXiv 2311.14736 |
| URL | https://aclanthology.org/2024.findings-emnlp.195/ · https://arxiv.org/abs/2311.14736 |
| Code | 원문에서 확인하지 못함 |
| Reading Status | **부분 열람**(방법 §3, 실험 §4.1–4.3 Tables 1–3 원문, §4.4 일부. 결론·한계·부록 미확인) |
| Reading Date | 2026-11-26 |
| Evidence | §3.1–3.2(Alg. 1), §4.2, Table 1·2·3, §4.4 일부 |
| Findings | QDIT: (1−α)·다양성(임베딩 코사인 기반 facility location) + α·품질 점수를 탐욕적으로 최대화. LLaMA-1 7B. Table 1(Ultrachat에서 10K): 평균 HH 점수 무작위 6.219 / 품질 6.961 / QDIT 6.993, 하위 10% 무작위 2.620 / 품질 3.405 / QDIT 3.497. 소규모(Table 2, Dolly 1K) 하위 10%: 1.474 / 2.082 / 2.229. 벤치마크 평균(Table 3)은 5개 중 4개에서 QDIT가 높지만 Alpaca 3K는 무작위보다 낮음(51.44 vs 52.18). α 0.5~0.9가 대체로 좋음 |
| Limitations | 영어 일반 대화 데이터, 품질 점수는 ChatGPT·보상 모델, Claude 2 판정. 이득이 작고 데이터셋마다 섞임 |
| Applicability | 다양성은 **최악의 경우(하위 문항) 성능**에 도움이 된다는 근거. 우리는 "개념 커버리지와 질문 유형 다양성"으로 옮길 수 있음 |
| Decision | **적용(선별 실험군 하나로)** — 개념·유형 층화와 임베딩 기반 다양성 선택을 무작위와 비교 |

## 4. Smaller Language Models are capable of selecting Instruction-Tuning Training Data for Larger Language Models

| 항목 | 내용 |
|---|---|
| Title | Smaller Language Models are capable of selecting Instruction-Tuning Training Data for Larger Language Models |
| Publication | Findings of ACL 2024, pp. 10456–10470, DOI 10.18653/v1/2024.findings-acl.623 — 랜딩 페이지로 확인. arXiv 2402.10430 |
| URL | https://aclanthology.org/2024.findings-acl.623/ · https://arxiv.org/abs/2402.10430 |
| Code | https://github.com/dheeraj7596/Small2Large |
| Reading Status | **부분 열람**(방법·전이 분석·Table 1–3 원문, Table 4 이후·인간 평가·한계는 [요약]) |
| Reading Date | 2026-11-26 |
| Evidence | §2–3(LP 정의, Fig. 2–7, Table 1), §4(Eq. 1–2, Table 2·3) |
| Findings | 학습 백분율 LP(i) = (P_{i−1} − P_i)/(P_0 − P_n)로 "어려운" 예시를 클러스터마다 선택. OPT 350M~13B, Llama-2 7B/13B, Alpaca 52K·Dolly 15K. Alpaca에서 OPT-13B가 LP 하위 3%로 전체 데이터보다 높음. 작은 선별 모델의 순위가 큰 모델과 상관(Kendall τ 0.52~0.75). 상위 LP(쉬운) 33%는 모든 모델에서 무작위보다 낮음 |
| Limitations | 선별 모델을 후보 전체로 한 번 이상 학습해야 함. 영어 일반 데이터만 |
| Applicability | 후보 전체 학습 비용이 들고, "어려움" 기준이 1문장 지식 QA에 맞는지 미검증 |
| Decision | **보류** — 무작위·도메인 유사도 선별이 둘 다 약할 때 재검토 |

## 5. Instruction Matters (InsTa)

| 항목 | 내용 |
|---|---|
| Title | Instruction Matters: A Simple yet Effective Task Selection for Optimized Instruction Tuning of Specific Tasks |
| Publication | EMNLP 2024 main, pp. 18620–18642, DOI 10.18653/v1/2024.emnlp-main.1036 — 랜딩 페이지로 확인. arXiv 2404.16418 |
| URL | https://aclanthology.org/2024.emnlp-main.1036/ · https://arxiv.org/abs/2404.16418 |
| Code | https://github.com/CHLee0801/INSTA (원문 각주, 저장소 미열람) |
| Reading Status | **부분 열람**(§1–4.3, Tables 1–4 원문. §5–6 분석과 부록은 [요약]) |
| Reading Date | 2026-11-26 |
| Evidence | §3.1–3.3(Eq. 1–3), §4.1–4.3, Table 2(P3), Table 3(BIG-bench), Table 4(BBH) |
| Findings | 과제 지시문의 문장 임베딩 코사인 유사도로 학습 과제 상위 k개 선택(P3 top-5/35, NIV2 top-70/756), 선택 모델을 같은 과제/다른 과제 지시문으로 정렬 학습. T5-3B. P3 평균(Table 2): 정렬 InsTa 57.97, pairwise transfer 57.86, T0-3B 50.87, 무작위 5개 43.94 |
| Limitations | 과제 단위 선택, encoder-decoder T5-3B, 영어 메타 데이터셋. 원문에 내부 불일치(NIV2 보류 과제 수) |
| Applicability | 예시 단위가 아니라 과제(데이터셋) 단위 선택. 우리에겐 "어떤 공개 데이터셋을 후보로 쓸지"를 지시문·질문 유사도로 정하는 단계에 개념만 참고 |
| Decision | **보류** — 데이터셋 단위 사전 선별의 참고로만 |
| 우리 설계와의 연결 | `selection_validation.md` §3.1의 Semantic 실험군: 문장 임베딩 코사인 상위 k 선택(§3.1, Eq. 1·3)을 과제 단위가 아니라 **예시 단위**로 옮겨 쓴다. 예시 단위 선택은 원 논문이 원문으로 검증하지 않은 적용이라 가설로 둔다 |

## 6. Superfiltering

| 항목 | 내용 |
|---|---|
| Title | Superfiltering: Weak-to-Strong Data Filtering for Fast Instruction-Tuning |
| Publication | ACL 2024 long, pp. 14255–14273, DOI 10.18653/v1/2024.acl-long.769 — 랜딩 페이지로 확인. arXiv 2402.00530 |
| URL | https://aclanthology.org/2024.acl-long.769/ · https://arxiv.org/abs/2402.00530 |
| Code | https://github.com/tianyi-lab/Superfiltering (미열람) |
| Reading Status | **원문 열람 완료**(§2–§5.2, Tables 1–4 원문). §5.3 이후·부록은 [요약] |
| Reading Date | 2026-11-26 |
| Evidence | §2.1(Eq. 1–2), Table 1, §3.3, §4.1–4.2, Table 2·3·4, §5.1 |
| Findings | IFD(y|x) = PPL(y|x)/PPL(y)(지시문이 답 생성을 얼마나 돕는가)를 GPT-2(124M)로 계산해 상위 k% 선택. GPT-2와 LLaMA2-7B의 IFD 순위 상관 0.68~0.80(Table 1). Alpaca 52K·Alpaca-GPT4, LLaMA2-7B/13B. Table 2: 5~15% 선택이 전체 데이터와 비슷하거나 높음(예: Alpaca, 7B, 5% 짝 비교 점수 1.133). Table 3: 무작위 5% 0.936, perplexity 기준 0.261. Table 4: 점수 계산 8분(GPT-2) vs 161분(LLaMA2-7B IFD) |
| Limitations | IFD는 난이도만 보고 다양성은 다루지 않음(저자, [요약]). 영어·LLaMA2. GPT-4 판정 |
| Applicability | 지시문과 답의 정합(질문이 답을 잘 설명하는가)을 싸게 거르는 신호로, 공개 QA의 "질문-답 불일치" 제거에 쓸 수 있음. 작은 한국어 가능 모델(Qwen2.5-0.5B)로 계산 가능하나 한국어에서 미검증 |
| Decision | **적용(시험적)** — 품질 필터 후보 하나로, 무작위와 같은 예산에서 dev로 비교한 뒤에만 채택 |

## 7. Measuring Data Diversity for Instruction Tuning (NovelSum)

| 항목 | 내용 |
|---|---|
| Title | Measuring Data Diversity for Instruction Tuning: A Systematic Analysis and A Reliable Metric |
| Publication | ACL 2025 long, pp. 18530–18549, DOI 10.18653/v1/2025.acl-long.908 — 랜딩 페이지로 확인. arXiv 2502.17184 |
| URL | https://aclanthology.org/2025.acl-long.908/ · https://arxiv.org/abs/2502.17184 |
| Code | https://github.com/UmeanNever/NovelSum |
| Reading Status | **부분 열람**(§1–3, §4 설정 원문. 실험 결과·NovelSelect·한계는 [요약]) |
| Reading Date | 2026-11-26 |
| Evidence | §1, §2.1–2.3(Findings 1–4), §3(Eq. 7–9) |
| Findings | 기존 다양성 지표 11개(TTR, vocd-D, 거리 합, KNN, Vendi, facility location 등)의 실패 유형 분석: 어휘 지표는 구분 못함, 분포 지표는 멀리 떨어진 표본을 과소평가, 거리 지표는 정보 밀도와 중복을 못 봄. NovelSum(근접 가중·밀도 인식 거리 합)이 성능과 평균 상관 0.97(Pearson 0.98, Spearman 0.95). LLaMA-3-8B, 10K 표본 데이터셋 53개 |
| Limitations | 10K 규모 영어 일반 대화에서 검증. 수백 개 규모·한국어·도메인 과제에서는 미검증 |
| Applicability | 선별 결과의 다양성 **진단**용. 선택 규칙이나 합격 기준으로는 쓰지 않음 |
| Decision | **보류(진단용)** — 계산이 싸므로 선별안들의 다양성 비교표에만 사용 |

## 8. KoQuality

| 항목 | 내용 |
|---|---|
| Title | KoQuality(데이터셋·저장소). 저장소가 인용하는 논문: "KoQuality: 한국어 언어 모델을 위한 고품질 명령어 데이터 큐레이션"(HCLT 2023) |
| Publication | **정식 논문 원문을 열지 못함.** 저장소 README가 HCLT 2023(제35회 한글 및 한국어 정보처리 학술대회) pp. 306–311을 인용 — 인용만 확인, 원문 미확인 |
| URL | https://huggingface.co/datasets/DILAB-HYU/KoQuality · https://github.com/nayohan/KoQuality |
| Code | https://github.com/nayohan/KoQuality |
| Reading Status | **부분 열람**(데이터셋 카드, README. 결과는 이미지라 수치 없음) |
| Reading Date | 2026-11-26 |
| Evidence | 카드의 "Selection method", "Used datasets", README 단계 0–4와 학습 설정 |
| Findings | KoAlpaca-v1.1a 21,155 + kullm-v2 152,630 + OIG-small-chip2-ko 210,282 = 384,067개에서 길이 5그룹 × KoSimCSE 임베딩 K-means(K=100) 후 polyglot-ko-1.3b perplexity로 군집마다 약 1% 선택 → 4,006개(1.04%). polyglot-ko-5.8b 전체 미세조정. 라이선스 CC-BY-4.0(원천 데이터 라이선스는 별도 확인 필요). README 서론과 카드의 원천 목록이 일부 다름 |
| Limitations | 논문 원문·수치 미확인, 일반 지시 데이터, 미리보기에서 지시-답 불일치 사례가 보임 |
| Applicability | "군집 → 군집별 소량 선택" 절차는 우리 선별(개념별 층화)과 같은 구조. 데이터 자체는 NLP 수업 지식과 거리가 있음 |
| Decision | **보류** — 방법은 개념 층화 설계의 참고, 데이터 자체는 감사(`dataset_audit.md`) 결과로 판단 |

---

## 8-1. Large Language Monkeys

| 항목 | 내용 |
|---|---|
| Title | Large Language Monkeys: Scaling Inference Compute with Repeated Sampling |
| Publication | arXiv 2407.21787(v3, 2024-12-30). 학회 게재는 arXiv 페이지에서 확인되지 않음(preprint로 표기) |
| URL | https://arxiv.org/abs/2407.21787 |
| Code | 미확인 |
| Reading Status | **부분 열람**(초록, §1~§3 원문, §4 이후·부록은 [요약]) |
| Reading Date | 2026-12-06 |
| Evidence | §2(coverage·pass@k 정의, 결과), §2.3 Table 1·Figure 4(비용), §3.1 Eq. 2–3(지수화된 멱법칙), Figure 7(다수결·보상 모델) |
| Findings | 같은 문제를 여러 번 샘플링하면 "k개 중 하나라도 맞힐" 비율(coverage)이 4자릿수 범위에서 대략 로그-선형으로 오른다. 예: SWE-bench Lite에서 DeepSeek-Coder-V2 1회 15.9% → 250회 56%, MATH에서 Pythia-160M pass@1 0.27% → pass@10k 57%. **자동 검증기(단위 테스트, Lean 증명기)가 있을 때만** coverage가 실제 성공률이 된다. 검증기가 없으면 다수결·보상 모델 선택은 약 100~수백 샘플에서 정체(MATH, Llama-3-8B-Instruct: 100→10,000 샘플에서 40.50%→41.41%) |
| Limitations | 저자: 확장 가능한 검증이 병목. 학습 데이터 생성에 쓰는 실험은 없음(읽은 범위) |
| Applicability | **시험 시점 반복 샘플링은 불가**(채점 노트북이 greedy 1회 고정). 대신 **학습 데이터를 만들 때** 반복 샘플링 + 검증기로 맞는 답만 남기는 데 적용 가능. 계산 문항은 Python이 완전한 검증기. 이 논문은 "검증된 샘플로 학습하면 greedy 1회 정확도가 오른다"를 검증하지 않았으므로 그 부분은 우리 가설 |
| Decision | **적용(데이터 구축 단계)**, 시험 시점 적용은 제외 |

## 8-2. LoRA Learns Less and Forgets Less

| 항목 | 내용 |
|---|---|
| Title | LoRA Learns Less and Forgets Less (Biderman et al.) |
| Publication | TMLR 2024, arXiv 2405.09673 (v2, 2024-09-20) |
| URL | https://arxiv.org/abs/2405.09673 |
| Reading Status | **부분 열람**: Abstract, §1–3, §4.1–4.3, 그림 1–4 캡션, Table 1은 원문. §4.4 이후·부록 수치는 도구 요약으로만 확인(아래 [요약] 표시) |
| Reading Date | 2026-12-07 |
| Findings | Llama-2-7B만 사용. 코드·수학에서 지속 사전학습(CPT, 최대 20B 토큰)과 지시 미세조정(IFT, 약 100K 쌍·73M~103M 토큰)을 비교. **CPT에서는 LoRA가 모든 설정에서 Full FT보다 낮다**(코드 HumanEval 20B 토큰: Full 0.263, LoRA r=256 0.224). **IFT에서는 높은 rank가 Full FT에 근접**(코드: LoRA r=256 0.498 vs Full 0.497, r=64 0.417, r=16 0.358). LoRA는 원래 능력을 덜 잊는다(§4.2, 망각 정도는 rank로 조절). Full FT의 가중치 변화는 일반적인 LoRA rank보다 10~100배 높은 rank(Abstract). LoRA는 모든 linear 모듈, α=2r 권장. [요약] LoRA 최적 lr은 Full FT의 약 10배, 코드에서는 r 16~64로 부족 |
| Limitations | 7B 한 크기만(1~2B는 다루지 않음), 규모 효과는 후속 과제로 남김. [요약] rank 분석은 CPT만 |
| Applicability | 우리 1단계는 약 480만 토큰 × 3 epoch로 이 논문의 IFT 규모(약 1억 토큰)보다도 작다. 규모로는 IFT에 가까워 높은 rank의 LoRA가 Full FT에 근접할 수 있고, 목적(새 지식 주입)으로는 CPT에 가까워 Full FT가 유리할 수 있다. 어느 쪽인지는 1.5B·이 규모에서 검증되지 않았으므로 A2(Full FT)와 A3(LoRA)를 같은 데이터로 비교해 확인한다 |
| Decision | A3의 LoRA는 모든 linear 모듈·α=2r 유지, rank는 논문 권장 쪽으로 높이는 것을 검토(r=64 → 256) |

## 8-3. 미세조정으로 지식 주입하기 (2026-12-08 검토)

열람 방식: 서브에이전트가 arXiv 본문(HTML, LIMA는 PDF)을 열람. Allen-Zhu & Li는 본문 검색까지 직접 확인, 나머지 5편(HTML)은 본문을
요약 도구로 읽고 일부 그림·문단만 직접 확인. 7편 모두 arXiv 페이지에 학회명이 없어 **arXiv preprint**로 인용한다. 그림에만 있는 수치는 쓰지 않는다.

| 논문 | 열람 | 설정 | 확인한 결과 | 우리 적용성 |
|---|---|---|---|---|
| Allen-Zhu & Li, Physics of LMs 3.1 (arXiv 2309.14316 v3) | §2–7, 부록 A·C·D·H | 합성 전기 10만 명, GPT-2 124M~682M | 사람당 다양한 서술 5개(문장 순서 섞기 포함)로 QA 미세조정 시험 정확도 9.7% → 96.6%(§4.2, Fig. 3). 표현만 5가지로 바꾸고 문장 순서는 그대로 두면 41%(Fig. 3 multi5; 2026-12-28 정정, 이전에는 "같은 서술 5번"으로 잘못 적음). 증강 없이 사전학습 → QA 미세조정은 거의 0%(§4.1). BIO+QA 혼합 학습은 86.6%(§3). 부록 D: QA 미세조정에는 LoRA가 대체로 Full FT보다 낫다 | 사실 하나가 한 가지 표현으로만 나오면 외워도 꺼내 쓰지 못한다는 기계적 근거. 단 합성 개체-속성 사실·소형 모델·정확 일치 채점이라 개념 설명형 답에는 미검증 |
| Ovadia et al., Fine-Tuning or Retrieval? (arXiv 2312.05934 v3) | §3–8, 부록 A·B | Llama2/Mistral/Orca2 7B, 비지도 지속 사전학습, 객관식 | 시사 사건: Llama2 기본 0.353, 일반 FT 0.219(기본보다 낮음), paraphrase FT 0.392(Table 2). paraphrase 수가 늘수록 정확도가 단조 증가(§6, 수치는 그림) | 사실별 paraphrase 수가 중요하다는 직접 근거. 문서 지속 사전학습·객관식이라 효과 크기는 옮겨 오지 않는다 |
| Gekhman et al., Fine-Tuning on New Knowledge (arXiv 2405.05904 v3) | §1–7, §11, 부록 A·C(뒷부분 미열람) | PaLM 2-S, 폐쇄형 EntityQuestions | 모델이 모르는 예시는 훨씬 느리게 맞춰지고(§4.3), 수렴까지 학습하면 성능을 해친다(Table 2: Unknown만 학습 시 early stop 37.5, 수렴 25.8). MaybeKnown만 학습이 가장 좋다(43.6) | SFT로 새 사실을 넣기 어렵고 오래 학습하면 환각이 는다는 경고. checkpoint는 loss가 아니라 과제 점수로 고른다 |
| Jiang et al., Instruction-tuned LMs are Better Knowledge Learners (arXiv 2402.12847 v2) | §2–5, §8, Table 1–4, 부록 B | Llama-2 7B/70B, Wiki2023 | 7B EM: 문서 → QA 30.3, QA를 먼저 학습한 뒤 QA+문서(PIT) 45.4, PIT++ 48.1(Table 1·2). 문서 perplexity가 1에 가까워도 QA 정확도는 낮다("perplexity curse", §4.1). epoch 1/5/10: 33.3/45.8/46.5 | "지식 단계 → 형식 단계" 설계에 가장 가까운 근거. 우리 1단계는 우리 개념을 다루는 문서형 텍스트가 없어 이 효과를 쓰지 못한다 |
| Yang et al., Synthetic Continued Pretraining / EntiGraph (arXiv 2409.07431 v2) | §1–7, 부록 C 일부 | Llama 3 8B, 문서 265개(1.3M 토큰) → 합성 455M 토큰 | 폐쇄형 객관식 39.49% → 56.22%(Fig. 2). 개체 관계 기반 합성이 단순 재서술보다 잘 늘어나고, 합성 토큰 수에 로그 선형으로 오른다 | 다양성 있는 합성 확장의 근거. 규모(수억 토큰)·모델 크기 차이가 커서 방향성만 참고. 대량 합성은 사용자 승인 필요 |
| Mecklenburg et al., Injecting New Knowledge via SFT (arXiv 2404.00213 v2) | §3–7 | GPT-4 LoRA r16, 2023 스포츠 사건 | 원자적 사실별 QA 10개(fact-based)가 토큰 수 기준 생성보다 일관되게 낫다(§6.3). 토큰 기준은 10배에서도 사실의 약 20%가 질문으로 다뤄지지 않는다(§6.2). 같은 예산이면 epoch보다 데이터 다양성이 낫다(§7) | 우리 오답 패턴(학습 답에 있는 사실은 조금 맞히고 없는 사실은 기본 모델 수준)과 같다. 단 GPT-4 기준이라 1.5B에서는 미검증 |
| Zhou et al., LIMA (arXiv 2305.11206 v1) | §2–3, §5–6, 부록 B | LLaMa 65B, 1,000개 | 지식은 사전학습에서 오고 정렬은 형식을 가르친다는 가설(§2). 학습할수록 held-out perplexity가 올라도 생성 품질은 오른다(부록 B) | 2단계를 형식 학습으로 보는 근거. eval loss 상승만으로 과적합을 판정하지 않는다 |

**종합(근거 강도 순)**

1. 사실마다 **여러 표현**으로 노출해야 꺼내 쓸 수 있다(Allen-Zhu & Li, Ovadia, Mecklenburg가 같은 방향). 개념당 QA를 늘리는 것과 사실당 표현을 늘리는 것은 다르다.
2. 문서형 설명과 QA를 **함께**(QA 먼저 또는 섞어서) 학습하는 쪽이 문서 → QA보다 낫다(Jiang, Allen-Zhu & Li 혼합 학습).
3. checkpoint는 eval loss가 아니라 과제 점수로 고른다(Gekhman, LIMA 부록 B).
4. Full FT와 LoRA 중 어느 쪽이 나은지는 근거가 부족하다(직접 비교는 Allen-Zhu & Li 부록 D뿐, 소형 합성 설정).
5. 한계: 1.5B instruct 모델, 한국어, LLM Judge로 채점하는 단답 생성은 어느 논문도 다루지 않았다.

## 9. 참고 문서 (논문 외)

| 자료 | URL | 열람 | 내용 | 쓰임 |
|---|---|---|---|---|
| Hugging Face Datasets: Stream | https://huggingface.co/docs/datasets/en/stream | 원문 열람(v5.2.0 문서, 2026-11-26) | `streaming=True`, Parquet `columns`·`filters`, shuffle 버퍼, take/skip 주의 | `selection_validation.md` §1 |
| Hugging Face Datasets: Loading methods | https://huggingface.co/docs/datasets/en/package_reference/loading_methods | 부분 열람(`load_dataset`, `ParquetConfig`까지 원문, 나머지 요약) | `revision=` 고정, `ParquetConfig.columns`·`filters`(통계 기반 건너뛰기는 최선 노력) | 같은 곳 |

## 10. 선행 연구에서 확인한 사실과 우리의 가설

**확인된 사실(위 원문 근거)**

1. 전체 데이터보다 잘 고른 일부가 같거나 나은 경우가 반복 보고된다: LESS 5%(일부 칸), Superfiltering 5~15%, Small2Large 3~10%, KoQuality 1%. 단 모두 **일반 지시 데이터·영어 위주·7B 이상** 결과다.
2. 선별 신호는 다양하다: 기울기 유사도(LESS), 지시문 도움 정도 IFD(Superfiltering), 학습 백분율(Small2Large), 품질+다양성(QDIT), 지시문 임베딩 유사도(InsTa).
3. 다양성은 평균보다 **최악의 경우** 성능을 더 올린다(QDIT Table 1·2). 단 벤치마크 평균에서는 섞인 결과.
4. 무작위 선택은 생각보다 강한 기준선이다(Superfiltering Table 3: 무작위 5% 0.936, perplexity 기준 0.261; LESS Table 3에서도 일부 기준선이 무작위 이하).
5. 데이터가 늘수록 이득은 줄어든다(DistilQwen2.5 §4.8, 수치는 그림에만 있음).

**우리 연구에서 검증해야 할 가설(사실로 전제하지 않음)**

- H1: NLP 수업 개념과 관련된 공개 QA를 소량 더하면 도메인 280개만 쓸 때보다 dev 정확도가 오른다.
- H2: 같은 수량이면 개념 기준 선별이 무작위 선별보다 낫다.
- H3: 데이터 규모를 늘리면 정확도가 오르다가 포화한다(포화 지점은 미지).
- H4: 개념·질문 유형 다양성을 높이면 paraphrase 문항과 하위 문항(최악의 경우) 성능이 오른다.
- H5: 데이터 증가 효과는 업데이트 횟수 증가 효과와 구분된다(같은 토큰 예산 비교로 검증, `experiment_plan.md`).
- 데이터 규모 증가가 강건성(robustness)을 높이지 **않는다**는 것도, 높인다는 것도 전제하지 않는다. H3·H4로 측정한다.
