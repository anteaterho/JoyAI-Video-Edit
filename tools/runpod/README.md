# RunPod (RTX 5090 / RTX PRO 6000) 배포

RTX 5090 또는 RTX PRO 6000 Pod 한 대에 스트리밍 서버를 띄우는 스크립트입니다.

| 파일 | 역할 |
|---|---|
| `setup_pod.sh` | 셋업: Miniforge, conda 환경, 의존성, nvcc 12.8, `joyomni_ops`(sm_120a) 빌드, 가중치 다운로드. 5090이면 SageAttention(+패치), PE=qwen이면 GPTQModel과 Qwen 가중치도 설치합니다. 다시 실행하면 끝난 단계는 건너뜁니다 |
| `run_pod.sh` | 서버 실행. 기본은 480p 24fps입니다 |
| `gpu_profile.sh` | GPU 이름으로 프로필(`rtx5090` / `pro6000`)을 고릅니다. 직접 지정하려면 `JOYAI_GPU=...`를 씁니다 |

| 프로필 | 설정 | PE 기본값 |
|---|---|---|
| `rtx5090` | SageAttention, `FP8_FAST_ACCUM=1`, `LOW_VRAM=1` (로컬 WSL 5090과 같은 설정) | `none` (32GB라 Qwen을 올릴 수 없음) |
| `pro6000` | cuDNN SDPA, `LOW_VRAM=0` | `qwen` |

## 저장 위치
RunPod **Global volume은 `chmod`와 심볼릭 링크를 지원하지 않습니다**. 그래서 git 저장소나 conda 환경을 그 위에 둘 수 없습니다.

| 위치 | 내용 | 수명 |
|---|---|---|
| Container disk: `/root/joyai`, `/root/miniforge3` | 코드, conda 환경, 빌드, 컴파일 캐시, 로그, 녹화 | Pod를 Stop/Terminate하면 지워짐 |
| Volume: `/workspace` | `checkpoints/` (가중치), `snapshots/miniforge3-<프로필>.tar` (빌드가 끝난 conda 환경) | 영구 |

- 첫 셋업은 전체를 빌드한 뒤 conda 환경을 tar 파일로 볼륨에 저장합니다 (30분 이상 걸림).
- 새 Pod에서는 이 tar 파일을 풀기만 하면 되어서 몇 분이면 준비됩니다.

## 1. RunPod 준비
1. **볼륨**: Global volume을 권장합니다. 어느 데이터센터에서든 연결할 수 있고, 처음 100GB는 무료입니다. 가중치와 스냅샷을 합쳐 5090 기준 약 70GB로 예상합니다.
2. **Pod 생성**
   - GPU: RTX 5090 × 1 또는 RTX PRO 6000 × 1 (MIG 조각 말고 전체 카드). 한국에서 시연한다면 가까운 데이터센터를 고릅니다.
   - 템플릿: Ubuntu 기반이면 아무거나 됩니다 (예: RunPod PyTorch). Python과 CUDA는 스크립트가 conda로 따로 설치합니다.
   - 볼륨을 `/workspace`에 연결합니다.
   - **Container Disk: 70GB 이상** (conda 환경, 빌드, 스냅샷 임시 파일)
   - **Expose HTTP Ports: `8080`** (나중에 ⋮ → Edit Pod에서 추가해도 됩니다. 저장하면 Pod가 재시작됩니다)

## 2. 셋업 (Pod를 새로 만들 때마다)
```bash
git clone -b local/wsl-rtx5090 https://github.com/anteaterho/JoyAI-Video-Edit.git /root/joyai/JoyAI-Video-Edit
cd /root/joyai/JoyAI-Video-Edit
mkdir -p /root/joyai/logs
# 웹 터미널이 끊겨도 계속 돌도록 백그라운드로 실행
nohup bash tools/runpod/setup_pod.sh > /root/joyai/logs/setup.log 2>&1 &
tail -f /root/joyai/logs/setup.log
```
- 첫 Pod: 전체 빌드와 가중치 다운로드를 하고, 끝에 스냅샷을 저장합니다.
- 이후 Pod: 스냅샷을 복원하고, 가중치는 이미 있으면 건너뜁니다.
- 옵션: `PE=none|api|qwen`, `WITH_YOLO=1` (사람 감지 게이트), `MAX_JOBS=N`, `NO_SNAPSHOT=1`

## 3. 실행
```bash
nohup bash tools/runpod/run_pod.sh > /root/joyai/logs/server.log 2>&1 &
tail -f /root/joyai/logs/server.log
```
- 브라우저 주소: `https://<pod-id>-8080.proxy.runpod.net/`. 카메라 입력은 HTTPS에서만 되므로 반드시 프록시 주소로 접속합니다.
- 첫 실행은 가중치 읽기(Global volume에서 DiT 약 6.5분, MiMo-VL 약 5분)와 torch.compile, CUDA graph 캡처 때문에 약 25분 걸립니다.
- 컴파일 캐시(`/root/joyai/cache_<프로필>`)는 Container disk에 있어서 Pod를 새로 만들면 사라집니다. 서버가 `Application startup complete`까지 뜬 뒤 아래 명령으로 볼륨에 저장해 두면, 다음 Pod에서 `run_pod.sh`가 자동으로 복원합니다:
  ```bash
  bash tools/runpod/save_cache.sh      # -> /workspace/snapshots/cache_<프로필>.tar
  ```
- 포트 8080을 열지 않은 Pod에서는 Jupyter를 끄고 8888 포트로 띄우면 됩니다: `pkill -f jupyter; JOYOMNI_PORT=8888 nohup bash tools/runpod/run_pod.sh > /root/joyai/logs/server.log 2>&1 &`
- 접속 주소의 Pod ID는 Pod 안에서 `echo $RUNPOD_POD_ID`로 확인합니다 (`l`과 `1`처럼 헷갈리는 글자가 있습니다).
- 시연 장소(한국)와 가까운 데이터센터를 고르세요. 아이슬란드(EUR-IS-2)에서는 Network 약 275ms, Display lag 약 1초였습니다. 처리 속도는 지역과 관계없이 로컬과 같았습니다 (DiT 211ms/청크, 24 FPS).
- RunPod의 "High memory usage" 경고는 파일 캐시까지 포함한 값입니다. 실제 사용량은 `grep -E "^(anon|file) " /sys/fs/cgroup/memory.stat`의 `anon`으로 확인합니다 (5090 기준 약 11GB).
- 720p (PRO 6000 전용): `JOYOMNI_WIDTH=1248 JOYOMNI_HEIGHT=720 JOYOMNI_FPS=16 bash tools/runpod/run_pod.sh`

## 4. 벤치마크
서버는 세션을 하나만 받습니다. 브라우저 탭을 먼저 닫고 실행합니다.
```bash
JOYOMNI_CONDA_SH=/root/miniforge3/etc/profile.d/conda.sh \
JOYAI_SERVER_LOG=/root/joyai/logs/server.log \
bash tools/wsl_rtx5090/run_bench.sh file camera
```

## 5. 시연 체크리스트
- 시연 30분 전에 서버를 띄우고 한 번 돌려서 컴파일과 워밍업을 끝내 둡니다.
- 노트북에서 지연 확인: `curl -o /dev/null -s -w "%{time_total}\n" https://<pod-id>-8080.proxy.runpod.net/health`
- 현장 Wi-Fi 대신 쓸 테더링이나 유선을 준비합니다. 일부 망은 WebSocket을 막습니다.
- 잘 나온 결과는 미리 녹화해 두고 백업으로 씁니다. 녹화 파일은 `/root/joyai/recordings`에 생기며 Container disk라 Pod를 내리면 사라지므로, 필요하면 `/workspace`로 복사해 둡니다.
- 테스트하지 않을 때는 Pod를 Terminate합니다. 볼륨의 가중치와 스냅샷은 남습니다.
