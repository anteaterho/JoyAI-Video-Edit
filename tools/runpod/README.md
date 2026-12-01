# RunPod (RTX 5090 / RTX PRO 6000) 배포

RTX 5090 또는 RTX PRO 6000 Pod 한 대에 스트리밍 서버를 띄우는 스크립트입니다. conda 환경, 빌드한 커널, 가중치, 컴파일 캐시는
모두 Network Volume(`/workspace`)에 둡니다. 그래서 셋업은 한 번만 하면 되고, 이후 Pod는 `run_pod.sh`만 실행하면 됩니다.

| 파일 | 역할 |
|---|---|
| `setup_pod.sh` | 최초 1회 실행: Miniforge, conda 환경, 의존성, nvcc 12.8, `joyomni_ops`(sm_120a) 빌드, 가중치 다운로드. 5090이면 SageAttention(+패치), PE=qwen이면 GPTQModel과 Qwen 가중치도 설치합니다. 다시 실행하면 끝난 단계는 건너뜁니다 |
| `run_pod.sh` | 서버 실행. 기본은 480p 24fps입니다 |
| `gpu_profile.sh` | GPU 이름으로 프로필(`rtx5090` / `pro6000`)을 고릅니다. 직접 지정하려면 `JOYAI_GPU=...`를 씁니다 |

| 프로필 | 설정 | PE 기본값 |
|---|---|---|
| `rtx5090` | SageAttention, `FP8_FAST_ACCUM=1`, `LOW_VRAM=1` (로컬 WSL 5090과 같은 설정) | `none` (32GB라 Qwen을 올릴 수 없음) |
| `pro6000` | cuDNN SDPA, `LOW_VRAM=0` | `qwen` |

## 1. RunPod 준비
1. **데이터센터 고르기**: GPU 목록에서 지역 필터로 원하는 GPU의 재고가 있는 DC를 확인합니다. 한국에서 시연한다면 아시아(일본·싱가포르 등) DC가 있으면 우선 고르고, 없으면 미국 서부가 지연이 가장 적은 편입니다.
2. **Network Volume 생성**: 위에서 고른 DC에 만듭니다 (볼륨은 그 DC에 묶입니다). 권장 크기는 5090(PE 없음) 100GB 이상, PRO 6000(Qwen PE) 150GB 이상입니다. 가중치(DiT·VAE, MiMo-VL 7B, Qwen 27B INT4 약 20GB), conda 환경, 캐시가 들어갑니다.
3. **Pod 생성**
   - GPU: RTX 5090 × 1 또는 RTX PRO 6000 × 1 (MIG 조각 말고 전체 카드)
   - 템플릿: Ubuntu 기반이면 아무거나 됩니다 (예: `runpod/pytorch`). Python과 CUDA는 스크립트가 conda로 따로 설치합니다
   - Network Volume을 `/workspace`에 연결합니다
   - **Expose HTTP Ports: `8080`**
   - Container Disk: 30GB 정도

## 2. 코드 올리기
upstream에는 `tools/`가 없습니다. 이 스크립트가 들어 있는 fork 브랜치를 clone합니다 (공개 저장소라 토큰이 필요 없습니다).

```bash
# Pod 터미널에서
git clone -b local/wsl-rtx5090 https://github.com/anteaterho/JoyAI-Video-Edit.git /workspace/JoyAI-Video-Edit
# 이미 clone했다면 업데이트:  git -C /workspace/JoyAI-Video-Edit pull
```

## 3. 셋업 (최초 1회, 수십 분)
```bash
cd /workspace/JoyAI-Video-Edit
# 웹 터미널이 끊겨도 계속 돌도록 백그라운드로 실행
nohup bash tools/runpod/setup_pod.sh > /workspace/setup.log 2>&1 &
tail -f /workspace/setup.log
# PE 없이:    PE=none bash tools/runpod/setup_pod.sh
# 사람 감지 게이트까지:  WITH_YOLO=1 bash tools/runpod/setup_pod.sh
```

## 4. 실행
```bash
mkdir -p /workspace/logs
nohup bash tools/runpod/run_pod.sh > /workspace/logs/server.log 2>&1 &
tail -f /workspace/logs/server.log
```
- 브라우저 주소: `https://<pod-id>-8080.proxy.runpod.net/`. 카메라 입력은 HTTPS에서만 되므로 반드시 프록시 주소로 접속합니다.
- 첫 실행은 torch.compile과 CUDA graph 캡처 때문에 오래 걸립니다. 이후에는 `/workspace/cache_<프로필>` 캐시를 재사용합니다.
- 720p (PRO 6000 전용): `JOYOMNI_WIDTH=1248 JOYOMNI_HEIGHT=720 JOYOMNI_FPS=16 bash tools/runpod/run_pod.sh`

## 5. 벤치마크
서버는 세션을 하나만 받습니다. 브라우저 탭을 먼저 닫고 실행합니다.
```bash
JOYOMNI_CONDA_SH=/workspace/miniforge3/etc/profile.d/conda.sh \
JOYAI_SERVER_LOG=/workspace/logs/server.log \
bash tools/wsl_rtx5090/run_bench.sh file camera
```

## 6. 시연 체크리스트
- 시연 30분 전에 서버를 띄우고 한 번 돌려서 컴파일과 워밍업을 끝내 둡니다.
- 노트북에서 지연 확인: `curl -o /dev/null -s -w "%{time_total}
" https://<pod-id>-8080.proxy.runpod.net/health`
- 현장 Wi-Fi 대신 쓸 테더링이나 유선을 준비합니다. 일부 망은 WebSocket을 막습니다.
- 잘 나온 결과를 `/workspace/recordings`에 미리 녹화해 두고 백업으로 씁니다.
- 시연이 끝나면 Pod를 Stop 또는 Terminate합니다 (볼륨은 남습니다).
