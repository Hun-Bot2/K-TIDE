# 후속 실험 후보 논문 목록

[기법 보고서](../TECHNIQUES_REPORT.md) §11에서 옮긴 당시의 후보 목록이다. 이번 검토에서 원문을 다시 확인한 범위와 우선순위는 [연구 방향](research_strategy.md)에 별도로 표시했다. 나머지 항목은 인용 전에 원문 확인이 필요하다.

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
