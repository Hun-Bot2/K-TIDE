# RunPod A4·A5 실행

자체 학습·추론·평가의 답변 길이 기준은 **공백 기준 40어절 이하**다.

## 1. Pod 설정

48GB급 GPU와 Container Disk 100GB를 사용한다. RunPod Secrets에 `HF_TOKEN`과 `WANDB_API_KEY`를 설정한다.

```bash
apt-get update && apt-get install -y tmux
tmux new-session -A -s ktide
```

tmux 안에서 실행한다.

```bash
(
  set -e
  cd /root
  [ -d K-TIDE/.git ] || git clone https://github.com/Hun-Bot2/K-TIDE.git
  cd K-TIDE
  export UV_CACHE_DIR=/root/uv_cache UV_PROJECT_ENVIRONMENT=/root/K-TIDE/.venv
  export HF_HOME=/root/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0
  python3 -m pip install -q uv
  uv sync --group train
  nvidia-smi
  : "${HF_TOKEN:?HF_TOKEN missing}" "${WANDB_API_KEY:?WANDB_API_KEY missing}"

  python3 - <<'PY'
import ast
import json
import re
from pathlib import Path

path = Path("notebooks/gpu_train_lora.ipynb")
target = path.with_name("gpu_train_a4_a5.ipynb")
notebook = json.loads((target if target.exists() else path).read_text())
settings = notebook["cells"][1]["source"]
if not all(label in "".join(settings) for label in ('"A4"', '"A5"', "rwa-v1", "rwg-v1")):
    raise SystemExit("A4/A5 설정이 없는 노트북입니다. 확인된 A4/A5 노트북을 복사하거나 저장소를 업데이트하세요.")
for key, value in {
    "BUNDLE": "ktide_bundle_a4-a5_rw-v1.zip",
    "BUNDLE_SHA256": "66d23b313e282a7c69dfdbba3b3c9cfcd0c6103ab9500dbe981332f37fb15180",
}.items():
    matches = [i for i, line in enumerate(settings) if re.match(rf"^{key} = ", line)]
    (index,) = matches
    current = ast.literal_eval(ast.parse(settings[index]).body[0].value)
    if target.exists() and current != value:
        raise SystemExit(f"기존 A4/A5 노트북의 {key} 설정을 확인하세요.")
    settings[index] = f"{key} = {value!r}\n"
if not target.exists():
    target.write_text(json.dumps(notebook, indent=1) + "\n")
PY
)
```

## 2. tmux에서 학습

### 2-1. Smoke

```bash
(
  set -e
  cd /root/K-TIDE
  export UV_CACHE_DIR=/root/uv_cache UV_PROJECT_ENVIRONMENT=/root/K-TIDE/.venv
  export HF_HOME=/root/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0
  export KTIDE_RUNS_ROOT=/root/ktide_runs KTIDE_PUBLISH=0

  for condition in A4 A5; do
    KTIDE_CONDITION="$condition" KTIDE_RUN_MODE=smoke \
      uv run --group train --with ipykernel --with nbconvert \
      jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
      --output-dir /tmp --output "gpu_train_${condition}_smoke" \
      notebooks/gpu_train_a4_a5.ipynb
  done
)
```

### 2-2. Full

A4와 A5 smoke가 모두 성공한 뒤 tmux에서 실행한다.

```bash
(
  set -e
  cd /root/K-TIDE
  export UV_CACHE_DIR=/root/uv_cache UV_PROJECT_ENVIRONMENT=/root/K-TIDE/.venv
  export HF_HOME=/root/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0
  export KTIDE_RUNS_ROOT=/root/ktide_runs KTIDE_PUBLISH=0

  for condition in A4 A5; do
    KTIDE_CONDITION="$condition" KTIDE_RUN_MODE=full \
      uv run --group train --with ipykernel --with nbconvert \
      jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
      --output-dir /tmp --output "gpu_train_${condition}_full" \
      notebooks/gpu_train_a4_a5.ipynb
  done
)
```

분리는 `Ctrl-b`를 누른 뒤 `d`, 재접속은 아래 명령을 실행한다. 두 조건의 `uploaded:` 줄을 확인한 뒤 Pod를 종료한다.

```bash
tmux attach-session -t ktide
```

## 3. Mac에서 결과 가져오기·채점

```bash
(
  set -e
  for condition in A4 A5; do
    printf '%s uploaded: 줄의 results/…zip 경로: ' "$condition"
    IFS= read -r archive
    uv run python -m ktide.import_colab --hf "$archive"
    printf 'imported -> 줄의 runs/… 경로: '
    IFS= read -r run_dir
    uv run python -m ktide.evalset.score "$run_dir" --repeats 2 --split during_development --workers 4
    uv run python -m ktide.evalset.score "$run_dir" --repeats 1 --split gold_qa --workers 4
  done
)
```

### 이미 가져온 A4·A5 결과 채점

저장소 루트에서 실행한다.

```bash
(
  set -e
  for run_dir in \
    runs/main/A5/20261209-084810_nogit_gpu-rwg-v1+asg-v1.2-p5er3dcn
  do
    uv run python -m ktide.evalset.score "$run_dir" --repeats 2 --split during_development --workers 4
    uv run python -m ktide.evalset.score "$run_dir" --repeats 1 --split gold_qa --workers 4
  done
)
```
