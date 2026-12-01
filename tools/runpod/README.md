# RunPod (RTX PRO 6000) 배포

RTX PRO 6000 Pod 한 대에 스트리밍 서버를 띄우는 스크립트입니다. conda 환경, 빌드한 커널, 가중치, 컴파일 캐시는
모두 Network Volume(`/workspace`)에 둡니다. 그래서 셋업은 한 번만 하면 되고, 이후 Pod는 `run_pod.sh`만 실행하면 됩니다.

| 파일 | 역할 |
|---|---|
| `setup_pod.sh` | 최초 1회 실행: Miniforge, conda 환경, 의존성, nvcc 12.8, GPTQModel, `joyomni_ops`(sm_120a) 빌드, 가중치 다운로드. 다시 실행하면 끝난 단계는 건너뜁니다 |
| `run_pod.sh` | 서버 실행. PRO 6000 설정(FA4/Sage 끔, LOW_VRAM 끔, 로컬 Qwen PE)이 들어 있고, 기본은 480p 24fps입니다 |

## 1. RunPod 준비
1. **Network Volume 생성**: 150GB 이상을 권장합니다. 가중치(DiT·VAE, MiMo-VL 7B, Qwen 27B INT4 약 20GB), conda 환경, 캐시가 들어갑니다.
   RTX PRO 6000 재고가 있는 데이터센터에 만들어야 합니다. 볼륨은 그 DC에 묶입니다.
2. **Pod 생성**
   - GPU: RTX PRO 6000 × 1
   - 템플릿: Ubuntu 기반이면 아무거나 됩니다 (예: `runpod/pytorch`). Python과 CUDA는 스크립트가 conda로 따로 설치합니다
   - Network Volume을 `/workspace`에 연결합니다
   - **Expose HTTP Ports: `8080`**
   - Container Disk: 30GB 정도

## 2. 코드 올리기
upstream 저장소에는 `tools/`가 없습니다. 그래서 upstream을 clone한 뒤 이 폴더를 따로 복사해야 합니다.

```bash
# Pod 터미널에서
git clone https://github.com/jd-opensource/JoyAI-Video-Edit.git /workspace/JoyAI-Video-Edit
```
로컬의 `tools/` 폴더를 `/workspace/JoyAI-Video-Edit/tools/`로 복사합니다. 방법은 둘 중 하나입니다.
- `runpodctl send tools` → Pod에서 `runpodctl receive <code>`
- 또는 이 브랜치를 개인 fork에 push하고, 위의 clone 대상을 그 fork로 바꿉니다

## 3. 셋업 (최초 1회, 수십 분)
```bash
cd /workspace/JoyAI-Video-Edit
bash tools/runpod/setup_pod.sh 2>&1 | tee /workspace/setup.log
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
- 첫 실행은 torch.compile과 CUDA graph 캡처 때문에 오래 걸립니다. 이후에는 `/workspace/cache_pro6000` 캐시를 재사용합니다.
- 720p: `JOYOMNI_WIDTH=1248 JOYOMNI_HEIGHT=720 JOYOMNI_FPS=16 bash tools/runpod/run_pod.sh`

## 5. 벤치마크
서버는 세션을 하나만 받습니다. 브라우저 탭을 먼저 닫고 실행합니다.
```bash
JOYOMNI_CONDA_SH=/workspace/miniforge3/etc/profile.d/conda.sh \
JOYAI_SERVER_LOG=/workspace/logs/server.log \
bash tools/wsl_rtx5090/run_bench.sh file camera
```
