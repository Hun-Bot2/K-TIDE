# RunPod 실행

자체 학습·추론·평가의 답변 길이 기준은 **공백 기준 40어절 이하**다.
명령은 위에서부터 순서대로 복사해 실행한다. 코드와 노트북은 GitHub에서 clone하고, 비공개 번들과 결과는
Hugging Face dataset repo `HunBot/K-TIDE-Dataset`을 거친다.

## v1.8 답 형식 실험 (arm F, R, K) — 2026-12-14

노트북 `notebooks/2026-12-14/format_v1_8.ipynb` (HF `bundles/format_v1_8.ipynb`에도 같은 파일, 코드는 번들에서 실행되므로 clone 불필요).
계산·판별 답을 "근거 → 따라서 결론" 순서로 바꾼 데이터. arm마다 Pod 하나(GPU 40GB 이상, Container Disk 100GB, Secrets `HF_TOKEN` 쓰기·`WANDB_API_KEY`).

- `KTIDE_ARM=F`: 원본 Qwen에서, A0 데이터 변환 + 계산 419 + 공개 QA 49 (A0 레시피)
- `KTIDE_ARM=R`: F + v1.7 사고 유형 변환 2,341 (A0 레시피)
- `KTIDE_ARM=K`: A0에서 이어 학습, F 데이터, lr 1e-5, 최대 4 epoch

각 Pod에서 tmux 안에 아래를 실행한다(`A=`만 바꿈). smoke가 성공해야 전체 실행이 시작된다.

```bash
A=F   # Pod마다 F / R / K
(
  set -eo pipefail
  source /root/env.sh 2>/dev/null || true
  cd /root
  export KTIDE_ROOT=/root HF_HOME=/root/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 KTIDE_ARM=$A
  pip install -q huggingface_hub==0.36.0 nbconvert ipykernel
  python -c "from huggingface_hub import hf_hub_download as d; import shutil; shutil.copy(d('HunBot/K-TIDE-Dataset','bundles/format_v1_8.ipynb',repo_type='dataset'),'/root/format_v1_8.ipynb')"
  KTIDE_SMOKE=1 jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output format_smoke_$A --output-dir /root /root/format_v1_8.ipynb 2>&1 | tee /root/format_smoke_$A.log
  tail -n 2 /root/ktide-format-smoke/run.log && rm -rf /root/ktide-format-smoke /root/ktide-adaptive-work
  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output format_v1_8_${A}_executed --output-dir /root /root/format_v1_8.ipynb 2>&1 | tee /root/format_v1_8_$A.log
)
```

진행 확인: `grep -hE "\[adaptive\]|uploaded|ALL DONE" /root/ktide-format_v1_8_*/run.log`. `ALL DONE`이 나오면 Pod를 종료해도 된다.
결과: HF `results/format_v1_8_{F,R,K}/`. Mac에서 `ktide.train.select import ... --experiment fmt18{F,R,K}`.

## 사고 유형 보강 v1.7 실험 (arm B, C)

노트북 `notebooks/2026-12-11/reason_v1_7.ipynb`. 학습 방법은 기존 최고 모델(A0 = adaptive_v1 `lr3e-5_cooldown_e6`)과 같다
(lr 3e-5 한 개, 2 epoch rung, Dev 대리 점수 early stopping, 1 epoch cooldown, seed 42). 데이터만 다르다.

- `KTIDE_ARM=B`: 기존 v1.4~v1.6 + v1.7 사고 유형 보강 데이터
- `KTIDE_ARM=C`: 기존 v1.4~v1.6 + 같은 행 수의 기존 문항 재표현(양 통제)

arm마다 후보 2개(최고 epoch, cooldown)를 패키징해 평가 문항 540개에 답한다. 결과는 `results/reason_v1_7_B/`, `results/reason_v1_7_C/`.
Pod 설정과 clone·점검은 아래 adaptive v1의 1단계와 같다. Container Disk 100GB면 충분하다(arm 하나씩 실행, 필요 약 36GB).

### Smoke (약 10분, 업로드 없음)

```bash
(
  set -eo pipefail
  source /root/env.sh 2>/dev/null || true
  cd /root/K-TIDE
  export KTIDE_ROOT=/root HF_HOME=/root/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 KTIDE_SMOKE=1 KTIDE_ARM=B
  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output reason_smoke --output-dir /root \
    notebooks/2026-12-11/reason_v1_7.ipynb 2>&1 | tee /root/reason_smoke.log
)
tail -n 3 /root/ktide-reason-smoke/run.log && rm -rf /root/ktide-reason-smoke
```

### 전체 실행: B 다음 C (arm당 약 1.5시간 예상, 미검증)

```bash
(
  set -o pipefail
  source /root/env.sh 2>/dev/null || true
  cd /root/K-TIDE
  export KTIDE_ROOT=/root HF_HOME=/root/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0
  for A in B C; do
    KTIDE_ARM=$A jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
      --output reason_v1_7_${A}_executed --output-dir /root \
      notebooks/2026-12-11/reason_v1_7.ipynb 2>&1 | tee /root/reason_v1_7_${A}.log
    echo "EXIT_$A=$?" >> /root/reason_v1_7_${A}.log
    rm -rf /root/ktide-reason_v1_7_${A}/train/*/trainer   # 다음 arm을 위한 디스크 확보
  done
)
```

진행 확인: `grep -hE "\[adaptive\]|uploaded|ALL DONE" /root/ktide-reason_v1_7_*/run.log`.
두 arm 모두 `uploaded:`와 `ALL DONE`이 나오면 Pod를 종료해도 된다.

### Mac에서 채점

```bash
for A in B C; do
  uv run python -m ktide.train.select import results/reason_v1_7_$A/<결과 ZIP> --hf --experiment reason17$A
done
for run in runs/reason17*/*/*/; do
  uv run python -m ktide.evalset.score "$run" --backend claude --split dev --skip-rubric --repeats 1 --workers 4
done
```

각 arm에서 Dev로 고른 후보 하나만 Basic·Challenge(비공개 진단셋, 번들에 없음)와 Gold·test_unseen을 채점해 A0과 paired bootstrap으로 비교한다.

## 적응형 Full FT (adaptive v1)

노트북 `notebooks/2026-12-11/adaptive_v1.ipynb`. 학습률 후보 3개(2e-5, 3e-5, 5e-5)를 2 epoch씩 학습하고(rung),
Dev 대리 점수와 paired bootstrap으로 최대 2개를 남긴 뒤, 대리 점수가 2 epoch 동안 오르지 않으면 1 epoch cooldown으로 끝낸다(최대 10 epoch).
상위 후보 3개를 제출 형식 ZIP으로 검증하고 평가 문항 540개에 답한다. 모델 ZIP은 `results/adaptive_v1/models/`, 결과 ZIP은 `results/adaptive_v1/`에 올린다.
노트북에는 Dev 참조 답변만 들어간다. Judge(Codex) 채점은 Mac에서 한다.

Pod 설정:

- GPU 40GB 이상(A40, A6000, L40S, A100). PyTorch 템플릿(Jupyter 포함).
- Container Disk 100GB. rung 체크포인트가 arm당 약 19GB라 시작 시 여유 공간 약 81GB를 확인한다. Volume은 쓰지 않는다.
- RunPod Secrets: `HF_TOKEN`(쓰기 권한, 없으면 전체 실행이 시작되지 않음), `WANDB_API_KEY`(없으면 W&B 기록만 건너뜀).

### 1. clone 또는 pull, 점검

```bash
cd /root
[ -d K-TIDE/.git ] || git clone https://github.com/Hun-Bot2/K-TIDE.git
cd /root/K-TIDE && git pull --ff-only && git log --oneline -1
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h /root
echo "HF_TOKEN ${HF_TOKEN:+set} WANDB_API_KEY ${WANDB_API_KEY:+set}"
which jupyter tmux || (apt-get update && apt-get install -y tmux)
tmux new-session -A -s ktide
```

### 2. Smoke (약 10~15분, 업로드 없음)

tmux 안에서 실행한다. 데이터 64행, Dev 8문항, arm 2개, 평가 문항 12개로 학습·체크포인트 재개·cooldown·패키징·답변 생성을 모두 거친다.

```bash
(
  set -eo pipefail
  cd /root/K-TIDE
  export KTIDE_ROOT=/root HF_HOME=/root/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0 KTIDE_SMOKE=1
  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output adaptive_v1_smoke --output-dir /root \
    notebooks/2026-12-11/adaptive_v1.ipynb 2>&1 | tee /root/adaptive_v1_smoke.log
)
tail -n 5 /root/ktide-adaptive-smoke/run.log   # 마지막 줄이 ALL DONE이면 성공
rm -rf /root/ktide-adaptive-smoke              # 디스크 확보
```

### 3. 전체 실행 (예상 1.5~2.5시간, 미검증)

```bash
(
  set -eo pipefail
  cd /root/K-TIDE
  export KTIDE_ROOT=/root HF_HOME=/root/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0
  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output adaptive_v1_executed --output-dir /root \
    notebooks/2026-12-11/adaptive_v1.ipynb 2>&1 | tee /root/adaptive_v1_run.log
)
```

- 분리 `Ctrl-b` 다음 `d`, 재접속 `tmux attach-session -t ktide`.
- 진행 확인(다른 터미널): `grep -E "\[adaptive\]|uploaded|ALL DONE" /root/ktide-adaptive-v1/run.log`
- 실패하면 `tail -n 80 /root/adaptive_v1_run.log`. 같은 명령으로 다시 실행하면 끊긴 학습 기록은 `train_failed_<시각>`으로 옮기고 처음부터 다시 학습한다. 학습이 끝난 뒤의 실패라면 학습은 건너뛰고 끝난 후보도 건너뛴다.
- `run.log` 끝에 `uploaded: results/adaptive_v1/…zip`과 `ALL DONE`이 나오면 Pod를 종료해도 된다.

### 4. Mac에서 선택과 최종 채점

```bash
uv run python -m ktide.train.select import results/adaptive_v1/<결과 ZIP 이름> --hf
for run in runs/adaptive1/*/*/; do
  uv run python -m ktide.evalset.score "$run" --split dev --skip-rubric --repeats 1 --workers 4
done
uv run python -m ktide.train.select pick runs/adaptive1/*/*/
```

`pick`이 고른 run 하나만 Gold와 test를 채점한다.

```bash
uv run python -m ktide.evalset.score <선택된 run> --split gold_qa --skip-rubric --repeats 1 --workers 4
uv run python -m ktide.evalset.score <선택된 run> --split test_unseen --skip-rubric --repeats 1 --workers 4
```

## 이전 실행: Full FT 확인 실험 (fullft v2)

노트북 `notebooks/2026-12-10/fullft_v2.ipynb`. diag v1에서 가장 좋았던 Full FT 2e-5 × 6 epoch(F2)을 다시 학습해 제출 후보로 만들고,
seed 재현성(7, 13)과 LR·epoch 비교(1e-5×6, 2e-5×3, 2e-5×10)를 같은 실행에서 돌린다. 분할 seed는 42로 고정한다.

설정마다 제출 형식 ZIP을 만들어 검증하고(교수님 `unpack_model`, greedy, 원본 파일 바이트 일치, 용량),
그 모델로 평가 문항 540개(Dev, test_seen, test_unseen, Gold)에 답한다.
모델 ZIP(약 3GB)은 `results/fullft_v2/models/`에, 결과 ZIP은 `results/fullft_v2/`에 올린다. Judge 호출은 없다.

Pod 설정은 diag v1과 같다(48GB급 GPU, PyTorch 템플릿, Container Disk 60GB 이상, Secrets의 `HF_TOKEN` 쓰기 권한).
`HF_TOKEN`이 없으면 모델 ZIP을 올리지 못하고 Container Disk에만 남는다(설정당 약 3GB).

### 1. Jupyter Lab 터미널에서 clone 또는 pull

```bash
cd /root
[ -d K-TIDE/.git ] || git clone https://github.com/Hun-Bot2/K-TIDE.git
cd /root/K-TIDE && git pull --ff-only
git log --oneline -1
nvidia-smi
echo "HF_TOKEN ${HF_TOKEN:+set}"
df -h /root
```

### 2. tmux 안에서 실행

```bash
apt-get update && apt-get install -y tmux
tmux new-session -A -s ktide
```

```bash
(
  set -eo pipefail
  cd /root/K-TIDE
  export KTIDE_ROOT=/root HF_HOME=/root/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0
  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output fullft_v2_executed --output-dir /root \
    notebooks/2026-12-10/fullft_v3_aug.ipynb \
    2>&1 | tee -a /root/fullft_v2_run.log
)
```

- 첫 설정 F2_s42가 끝나면 로그에 `uploaded model: results/fullft_v2/models/F2_s42_<sha>.zip`이 나온다. 여기까지 확인하면 제출 후보가 확보된 것이다.
- 실패하면 `tail -n 80 /root/fullft_v2_run.log` 결과를 확인한다. 다시 실행해도 같은 명령을 쓰며, 끝난 설정은 건너뛴다.

진행 상황 확인(다른 터미널):

```bash
ls /root/ktide-fullft-v2/*/done.json
grep -E "uploaded|완료" /root/fullft_v2_run.log
```

예상 시간은 A40에서 약 1.5시간이다(diag v1 실측에서 추정, 미검증).
로그 끝에 `uploaded: results/fullft_v2/ktide_fullft_v2_<시각>.zip`이 나오면 끝난 것이다. 이 줄을 확인한 뒤 Pod를 종료한다.

### 3. Mac으로 결과 가져오기

```bash
(
  set -e
  cd /Users/jeonghun/K-TIDE
  printf 'uploaded: 줄의 results/fullft_v2/…zip 경로: '
  IFS= read -r archive
  zip=$(uv run python -c "import sys; from huggingface_hub import hf_hub_download; print(hf_hub_download('HunBot/K-TIDE-Dataset', sys.argv[1], repo_type='dataset'))" "$archive")
  dest=data_private/research/fullft_v2/$(basename "$archive" .zip)
  mkdir -p "$dest"
  unzip -q -o "$zip" -d "$dest"
  cat "$dest"/report.md
  echo "$dest"
)
```

## 이전 실행: 지식 주입 진단 (diag v1)

노트북 `notebooks/2026-12-10/diag_knowledge.ipynb` 하나로 세 단계를 실행한다. Judge 호출은 없다.

1. M0과 L1(EXP906 레시피)을 비교해 학습이 지식을 옮겼는지 확인한다.
2. LoRA LR·epoch·rank와 Full FT로 학습 강도를 바꿔 본다.
3. 2단계에서 Dev NLL이 가장 낮은 설정으로 데이터 구성(comparison·relation 3배)을 바꿔 본다.

설정마다 정답 NLL(학습·검증·Dev·Gold)과 Dev·Gold 276문항 greedy 답변을 저장한다.
노트북은 번들 `ktide_bundle_diag_v1.zip`을 `HunBot/K-TIDE-Dataset`의 `bundles/`에서 받아 SHA-256을 확인하고,
끝나면 결과 ZIP을 `results/diag_v1/`에 올린다.
끊긴 뒤 다시 실행하면 `done.json`이 있는 설정은 건너뛴다.

모든 작업은 Container Disk의 `/root`에서 한다. `/workspace` 네트워크 볼륨은 `chmod`를 허용하지 않아 `git clone`이 실패한다.
Container Disk는 Pod를 종료하면 지워지므로, `uploaded:` 줄로 HF 업로드를 확인한 뒤 종료한다.

### 1. Pod 설정

- GPU: 48GB급(A6000, L40S, A100 등). 메모리가 40GB 미만이면 Full FT 두 설정(F1, F2)은 건너뛴다.
- 템플릿: RunPod PyTorch(torch 2.x, Jupyter Lab 포함).
- Container Disk 60GB 이상(기본 모델·임시 병합 모델·Full FT 가중치). Volume은 쓰지 않는다.
- RunPod Secrets의 `HF_TOKEN`(쓰기 권한)을 환경변수로 연결한다. 없으면 결과 업로드만 건너뛴다.

### 2. Jupyter Lab 터미널에서 clone

Jupyter Lab을 열고 File → New → Terminal에서 실행한다.

```bash
cd /root
[ -d K-TIDE/.git ] || git clone https://github.com/Hun-Bot2/K-TIDE.git
cd /root/K-TIDE && git pull --ff-only
git log --oneline -1
nvidia-smi
echo "HF_TOKEN ${HF_TOKEN:+set}"
```

### 3. 실행

긴 실행이라 tmux 안에서 실행한다. 브라우저를 닫아도 계속 돌고, 출력은 실행된 노트북 파일에 남는다.

```bash
apt-get update && apt-get install -y tmux
tmux new-session -A -s ktide
```

tmux 안에서:

```bash
(
  set -eo pipefail
  cd /root/K-TIDE
  export KTIDE_ROOT=/root HF_HOME=/root/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0
  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output diag_knowledge_executed --output-dir /root \
    notebooks/2026-12-10/diag_knowledge.ipynb \
    2>&1 | tee -a /root/diag_run.log
)
```

- 분리는 `Ctrl-b`를 누른 뒤 `d`, 재접속은 `tmux attach-session -t ktide`.
- 처음 M0이 끝날 때까지 지켜본다. 실패하면 `tail -n 80 /root/diag_run.log` 결과를 확인한다.
- 다시 실행할 때도 같은 명령을 쓴다. 결과 폴더 `/root/ktide-diag-v1`은 Pod를 종료하기 전까지 유지된다.
- tmux 없이 Jupyter Lab에서 노트북을 열고 Run All로 실행해도 된다. 이때 탭을 닫으면 셀 출력은 보이지 않지만 커널과 결과 파일은 유지된다.

진행 상황 확인(다른 터미널):

```bash
ls /root/ktide-diag-v1/*/done.json
tail -n 20 /root/diag_run.log
cat /root/ktide-diag-v1/report.md
```

예상 시간은 48GB급 GPU에서 1–1.5시간이다(T4 실측에서 추정, 미검증).
로그 끝에 `uploaded: results/diag_v1/ktide_diag_v1_<시각>.zip` 줄이 나오면 끝난 것이다. 이 줄을 확인한 뒤 Pod를 종료한다.

### 4. Mac으로 결과 가져오기

결과는 비공개 범위다. `data_private/` 아래에만 둔다. 저장소 루트에서 실행하고, 물으면 `uploaded:` 줄의 경로를 붙여 넣는다.

```bash
(
  set -e
  cd /Users/jeonghun/K-TIDE
  printf 'uploaded: 줄의 results/diag_v1/…zip 경로: '
  IFS= read -r archive
  zip=$(uv run python -c "import sys; from huggingface_hub import hf_hub_download; print(hf_hub_download('HunBot/K-TIDE-Dataset', sys.argv[1], repo_type='dataset'))" "$archive")
  dest=data_private/research/diag_v1/$(basename "$archive" .zip)
  mkdir -p "$dest"
  unzip -q -o "$zip" -d "$dest"
  cat "$dest"/report.md
  echo "$dest"
)
```

Judge 채점은 결과표를 보고 상위 설정만 고른 다음 진행한다.

## 이전 실행: A4·A5

자체 학습·추론·평가의 답변 길이 기준은 **공백 기준 40어절 이하**다.

### 1. Pod 설정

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

### 2. tmux에서 학습

#### 2-1. Smoke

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

#### 2-2. Full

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

### 3. Mac에서 결과 가져오기·채점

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

#### 이미 가져온 A4·A5 결과 채점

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
