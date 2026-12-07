# RunPod GPU 실험 절차

워크스테이션 GPU를 쓸 수 없을 때(드라이버 불일치, 재부팅 불가) 같은 노트북(`notebooks/gpu_train_lora.ipynb`)을 RunPod에서 실행한다.
번들은 공개 HF dataset repo에서 받고, 결과 zip도 같은 repo의 `results/`에 올라가므로 Mac에서 가져오는 절차는 Colab과 같다.

## 1. Pod 고르기

| 조건 | 필요한 GPU 메모리 | 권장 GPU |
|---|---|---|
| A2 (1단계 Full fine-tuning) | 약 24 GB(가중치·gradient·Adam) + 활성값 → 30 GB 이상 | **48 GB급**(L40S, RTX A6000, A40) 또는 A100 80GB |
| A3 (1단계 LoRA r=256), A1, M1~M4 | 12 GB 안팎(A3는 batch 2 × accum 16) | 24 GB급도 가능 |

- 24 GB 카드(RTX 4090 등)는 A2 Full fine-tuning에 부족하다. 노트북의 GPU 사전 점검이 30 GB 미만이면 멈춘다.
- 48 GB Pod 하나에서 A2 → A3를 차례로 돌리거나, 시간을 줄이려면 Pod 두 개(A2용 48 GB, A3용 24 GB)를 동시에 띄운다.
  A3는 플랫폼과 상관없이 같은 레시피(batch 2 × accum 16, effective 32)로 돈다.
- 템플릿: PyTorch 템플릿 아무거나. torch는 `uv sync`가 PyPI에서 설치하므로(CUDA 13 빌드) 템플릿의 torch 버전은 상관없다.
  대신 호스트 드라이버가 CUDA 13 이상이어야 한다: `nvidia-smi` 오른쪽 위 `CUDA Version` ≥ 13.0.
- 디스크: **Container Disk 100 GB**, 모든 작업은 `/root`에서 한다. Global(네트워크) 볼륨 `/workspace`는 chmod를 허용하지 않아
  `git clone`(core.filemode), `uv sync`, 결과 복사가 실패한다. venv·uv 캐시 약 15 GB, HF 캐시 약 3.5 GB, 조건별 결과 10~15 GB.
  container disk는 Pod를 Stop/Terminate하면 지워진다. 결과는 노트북이 HF에 올리므로 학습 도중에만 멈추지 않으면 된다.
- 가격은 시간 단위로 과금된다. 결과가 HF에 올라간 것을 확인하면 Pod를 **Stop/Terminate**한다.
- 비밀값은 Pod 환경변수(RunPod Secrets)로 넣는다: `WANDB_API_KEY`, `HF_TOKEN`(이 dataset repo에 쓰기 권한만 있는 fine-grained 토큰 권장). 파일에 저장하지 않는다.

## 2. Pod 안에서 준비 (웹 터미널 또는 SSH)

```bash
cd /root
git clone https://github.com/Hun-Bot2/K-TIDE.git   # main
cd K-TIDE
pip install -q uv
export HF_HOME=/root/hf_cache UV_CACHE_DIR=/root/uv_cache
uv sync --group train
export KTIDE_RUNS_ROOT=/root/ktide_runs
export HF_HUB_ENABLE_HF_TRANSFER=0   # 템플릿이 1로 켜 두지만 hf_transfer는 설치되어 있지 않다
echo ${WANDB_API_KEY:+WANDB set} ${HF_TOKEN:+HF set}   # 둘 다 set이어야 함
nvidia-smi
```

연결이 끊겨도 계속되도록 `tmux` 안에서 실행한다(`apt-get install -y tmux`가 필요할 수 있다). tmux 안에서 위 `export`(`KTIDE_RUNS_ROOT`, `HF_HOME`, `UV_CACHE_DIR`, `HF_HUB_ENABLE_HF_TRANSFER`)를 다시 한다.
smoke 출력의 step당 시간으로 full 실행 시간을 가늠한다(1단계 약 1,780 optimizer step).

## 3. 실행

명령은 `WORKSTATION.md` 1번과 같다. 먼저 A2 smoke(가장 긴 배치부터 8 step씩, 메모리 점검)를 돌린다.

```bash
KTIDE_CONDITION=A2 uv run --group train --with ipykernel --with nbconvert jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=-1 --output-dir /tmp --output gpu_train_a2_smoke notebooks/gpu_train_lora.ipynb
KTIDE_CONDITION=A2 KTIDE_RUN_MODE=full uv run --group train --with ipykernel --with nbconvert jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=-1 --output-dir /tmp --output gpu_train_a2_full notebooks/gpu_train_lora.ipynb
KTIDE_CONDITION=A3 KTIDE_RUN_MODE=full uv run --group train --with ipykernel --with nbconvert jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=-1 --output-dir /tmp --output gpu_train_a3_full notebooks/gpu_train_lora.ipynb
```

full 실행이 끝나면 노트북이 결과 zip을 `results/<조건>/pool-v1+asg-v1.2/<run id>.zip`에 올리고 경로를 출력한다.
모델도 함께 올린다(각 약 3 GB): 최종 패키지 `models/<조건>/<데이터>/<run id>.zip`, 2단계 조건(A2/A3)은 1단계 모델
`models/<조건>/<데이터>/<run id>_stage1.zip`(2단계만 다시 돌릴 때 재사용). 업로드가 하나라도 실패하면 노트북이 오류로 끝난다.
**출력에 `uploaded:` 줄이 모두 나온 것을 확인한 뒤에** Pod를 멈춘다(container disk는 지워진다).
환경(GPU 이름, 패키지 버전)은 `train_config.json`과 `environment.json`에 남는다. 워크스테이션 결과와 GPU가 다르다는 점을 비교할 때 함께 적는다.

## 4. Mac에서 가져오기·채점

```bash
uv run python -m ktide.import_colab --hf results/A2/pool-v1+asg-v1.2/<run id>.zip
uv run python -m ktide.evalset.score runs/main/A2/<run 폴더> --repeats 2 --split during_development --workers 4
uv run python -m ktide.evalset.score runs/main/A2/<run 폴더> --repeats 2 --split gold_qa --workers 4
```

## 5. 제출 모델 갱신 (채점으로 고른 모델만)

제출 모델은 공개 model repo `HunBot/K-TIDE-Qwen2.5-1.5B`의 `qwen25_sft_model.zip`이다(파일 이름 고정, `MODEL_ZIP_URL` 불변, 이전 버전은 repo 커밋 기록에 남는다).
채점 전에 덮어쓰지 않도록 기본은 꺼져 있다.

```bash
uv run python -m ktide.publish_model --hf models/A2/pool-v1+asg-v1.2/<run id>.zip         # 점검만(dry run)
uv run python -m ktide.publish_model --hf models/A2/pool-v1+asg-v1.2/<run id>.zip --yes   # 업로드
```

교수님 `unpack_model`과 greedy 디코딩을 점검한 뒤에만 올린다. 이미 고른 레시피를 다시 돌릴 때는 실행 시 `KTIDE_PUBLISH=1`을 주면 노트북이 바로 갱신한다.
