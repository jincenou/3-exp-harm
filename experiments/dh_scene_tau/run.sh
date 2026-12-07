#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/mnt/ojc/workplace2/dh_scene_tau
TASK_ENV=/mnt/ojc/miniconda3/envs/dh_moe
TASK_NAME_ARGS=()
if [[ -n "${SCENE_TAU_JOB_NAME:-}" ]]; then
  [[ "$SCENE_TAU_JOB_NAME" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
  TASK_NAME_ARGS=(--name "$SCENE_TAU_JOB_NAME" --label "dh_scene_tau.root=$TASK_ROOT")
fi
mkdir -p "$TASK_ROOT/cache/tmp" "$TASK_ROOT/cache/huggingface" "$TASK_ROOT/cache/mpl"
exec docker run --rm "${TASK_NAME_ARGS[@]}" --network none --read-only --security-opt=no-new-privileges --cap-drop ALL \
  --gpus "${DH_GPUS:-device=0}" --user "$(id -u):$(id -g)" --shm-size=2g \
  --mount type=bind,src=/mnt/ojc/workplace2,dst=/mnt/ojc/workplace2,readonly \
  --mount type=bind,src="$TASK_ROOT",dst="$TASK_ROOT" \
  --mount type=bind,src="$TASK_ENV",dst="$TASK_ENV",readonly \
  --mount type=bind,src=/mnt/hlk/workspace/harmonizer_official_recipe_20261012/weights,dst=/mnt/hlk/workspace/harmonizer_official_recipe_20261012/weights,readonly \
  -e TMPDIR="$TASK_ROOT/cache/tmp" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONNOUSERSITE=1 \
  -e PYTHONPATH="$TASK_ROOT/code:/mnt/ojc/workplace2/dh_quality_shift/code:/mnt/ojc/workplace2/dh_tau/code" \
  -e TORCH_HOME=/mnt/ojc/workplace2/dh_tau/cache/torch -e HF_HOME="$TASK_ROOT/cache/huggingface" -e HF_HUB_OFFLINE=1 \
  -e XDG_CACHE_HOME="$TASK_ROOT/cache" -e CUDA_CACHE_PATH="$TASK_ROOT/cache/cuda" \
  -e TRITON_CACHE_DIR="$TASK_ROOT/cache/triton" -e TORCHINDUCTOR_CACHE_DIR="$TASK_ROOT/cache/inductor" \
  -e NCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo -e OMP_NUM_THREADS=2 -e MPLCONFIGDIR="$TASK_ROOT/cache/mpl" \
  -w "$TASK_ROOT" --entrypoint "$TASK_ENV/bin/python" \
  sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624 -u -B "$@"

