# 재현 안내 · Reproduction guide

## 공개 환경에서 확인할 수 있는 것 · Public checks

[공개 LoRA 예제 / Standalone LoRA example](public_demo.md)

합성 데이터로 CPU 채점과 Tokenizer 경계를 확인한다. CUDA 학습과 어댑터 재로딩 절차는 아직 GPU에서 검증하지 않았다. 이 예제로 Soup이나 Dev3 점수를 재현할 수는 없다.

The example checks scoring and token boundaries on synthetic data. CUDA training and reload await GPU verification. The example does not reproduce Soup or the Dev3 scores.

## 기존 실험 · Historical experiments

원래 생성·채점에는 평가 노트북과 해당 데이터가 필요하다. 아래는 해당 자료가 있는 환경에서 사용하는 기존 Gold QA 명령이다. Dev3 집계는 [최종 실험 기록](progress/v2_0_final.md)에 있다.

These historical Gold QA commands require the original notebook and evaluation data. They do not run the Dev3 comparison. See the [final results record](progress/v2_0_final.md).

```bash
uv sync
uv run pytest -q
uv run python -m ktide.generate --model-dir <dir> --condition <ID>
uv run python -m ktide.evalset.score <run_dir> --backend claude --split gold_qa --skip-rubric --repeats 1
```

## Figure credits

Claude and Codex icons from [LobeHub Icons](https://github.com/lobehub/lobe-icons) ([MIT license](assets/LICENSE-lobe-icons.txt)).
