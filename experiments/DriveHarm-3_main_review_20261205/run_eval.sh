#!/usr/bin/env bash
set -euo pipefail
EVAL_ROOT=/mnt/ojc/workplace2/DriveHarm-3_main_review_20261205
EVAL_RUN="$EVAL_ROOT/runs/tau_512x288_20261205"
EVAL_IMAGE=sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624
EVAL_GPU=${DH_EVAL_GPU:-0}
EVAL_PYTHON=python
if [[ "${1:-}" == --score ]]; then
  EVAL_PYTHON="$EVAL_ROOT/.venv-score/bin/python"
  shift
fi
mkdir -p "$EVAL_RUN/cache" "$EVAL_RUN/tmp"
exec docker run --rm --network none --read-only --security-opt=no-new-privileges --cap-drop ALL \
  --gpus "device=$EVAL_GPU" --user "$(id -u):$(id -g)" --shm-size=2g \
  --mount type=bind,src=/mnt,dst=/mnt,readonly \
  --mount type=bind,src="$EVAL_ROOT",dst="$EVAL_ROOT" \
  --tmpfs /tmp:rw,nosuid,nodev,size=1073741824,mode=1777 \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONNOUSERSITE=1 -e PYTHONPATH="$EVAL_ROOT" \
  -e TORCH_HOME="$EVAL_RUN/cache/torch" -e XDG_CACHE_HOME="$EVAL_RUN/cache/xdg" \
  -e CUDA_CACHE_PATH="$EVAL_RUN/cache/cuda" -e HF_HUB_OFFLINE=1 \
  -e TORCHINDUCTOR_CACHE_DIR="$EVAL_RUN/cache/inductor" -e TRITON_CACHE_DIR="$EVAL_RUN/cache/triton" \
  -e TMPDIR="$EVAL_RUN/tmp" -e MPLCONFIGDIR="$EVAL_RUN/cache/mpl" \
  -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 \
  -e CUBLAS_WORKSPACE_CONFIG=:4096:8 -e NCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo \
  -w "$EVAL_ROOT" --entrypoint "$EVAL_PYTHON" "$EVAL_IMAGE" -u -B "$@"
