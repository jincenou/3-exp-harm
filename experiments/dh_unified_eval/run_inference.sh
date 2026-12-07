#!/usr/bin/env bash
set -euo pipefail
EVAL_ROOT=/mnt/ojc/workplace2/dh_unified_eval
EVAL_ENV=/mnt/ojc/miniconda3/envs/dh_moe
EVAL_GPU=${DH_UNIFIED_GPU:-7}
[[ "$EVAL_GPU" =~ ^[0-7]$ ]] || exit 2
mkdir -p "$EVAL_ROOT/cache/tmp"
exec docker run --rm --network none --read-only --security-opt=no-new-privileges --cap-drop ALL \
  --gpus "device=$EVAL_GPU" --user "$(id -u):$(id -g)" --shm-size=2g \
  --mount type=bind,src=/mnt/ojc/workplace2,dst=/mnt/ojc/workplace2,readonly \
  --mount type=bind,src="$EVAL_ROOT",dst="$EVAL_ROOT" \
  --mount type=bind,src="$EVAL_ENV",dst="$EVAL_ENV",readonly \
  --mount type=bind,src=/mnt/hlk/workspace/harmonizer_official_recipe_20261012/weights,dst=/mnt/hlk/workspace/harmonizer_official_recipe_20261012/weights,readonly \
  -e TMPDIR="$EVAL_ROOT/cache/tmp" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONNOUSERSITE=1 \
  -e PYTHONPATH="$EVAL_ROOT/code:/mnt/ojc/workplace2/dh_history_rollout/scripts:/mnt/ojc/workplace2/diffusion_harmonizer/official/src:/mnt/ojc/workplace2/dh_scene/vendor" \
  -e TORCH_HOME=/mnt/ojc/workplace2/dh_history_rollout/cache/torch -e HF_HUB_OFFLINE=1 \
  -e HF_HOME=/mnt/ojc/workplace2/dh_history_rollout/cache/huggingface \
  -e XDG_CACHE_HOME="$EVAL_ROOT/cache" -e CUDA_CACHE_PATH="$EVAL_ROOT/cache/cuda" \
  -e TRITON_CACHE_DIR="$EVAL_ROOT/cache/triton" -e TORCHINDUCTOR_CACHE_DIR="$EVAL_ROOT/cache/inductor" \
  -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
  -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  -w "$EVAL_ROOT" --entrypoint "$EVAL_ENV/bin/python" \
  sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624 -u -B "$@"
