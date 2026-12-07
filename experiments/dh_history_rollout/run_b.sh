#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_ENV=/mnt/ojc/miniconda3/envs/dh_moe
GPU_LIST=${DH_B_GPUS:-7}
[[ "$GPU_LIST" =~ ^[0-7](,[0-7])*$ ]] || { echo 'DH_B_GPUS must contain comma-separated GPU indices 0–7' >&2; exit 2; }
IFS=',' read -r -a gpu_array <<< "$GPU_LIST"
NPROC=${#gpu_array[@]}
mkdir -p "$PROJECT_ROOT/cache/tmp"
exec docker run --rm --network none --read-only --security-opt=no-new-privileges --cap-drop ALL \
  --gpus "\"device=$GPU_LIST\"" --user "$(id -u):$(id -g)" --shm-size=4g \
  --mount type=bind,src=/mnt/ojc/workplace2,dst=/mnt/ojc/workplace2,readonly \
  --mount type=bind,src="$PROJECT_ROOT",dst="$PROJECT_ROOT" \
  --mount type=bind,src="$RUNTIME_ENV",dst="$RUNTIME_ENV",readonly \
  --mount type=bind,src=/mnt/hlk/workspace/harmonizer_official_recipe_20261012/weights,dst=/mnt/hlk/workspace/harmonizer_official_recipe_20261012/weights,readonly \
  --mount type=bind,src=/mnt/ojc/models/torch_cache/hub/checkpoints,dst=/mnt/ojc/models/torch_cache/hub/checkpoints,readonly \
  --mount type=bind,src=/mnt/ojc/.cache/torch/hub/checkpoints,dst=/mnt/ojc/.cache/torch/hub/checkpoints,readonly \
  -e TMPDIR="$PROJECT_ROOT/cache/tmp" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONNOUSERSITE=1 \
  -e PYTHONPATH="$PROJECT_ROOT/b_experiment/code:/mnt/ojc/workplace2/diffusion_harmonizer/official/src" \
  -e TORCH_HOME="$PROJECT_ROOT/cache/torch" -e HF_HUB_OFFLINE=1 -e HF_HOME="$PROJECT_ROOT/cache/huggingface" \
  -e XDG_CACHE_HOME="$PROJECT_ROOT/cache" -e CUDA_CACHE_PATH="$PROJECT_ROOT/cache/cuda" \
  -e TRITON_CACHE_DIR="$PROJECT_ROOT/cache/triton" -e TORCHINDUCTOR_CACHE_DIR="$PROJECT_ROOT/cache/inductor" \
  -e OMP_NUM_THREADS=4 -e MPLCONFIGDIR="$PROJECT_ROOT/cache/mpl" -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  -e NCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo -e TORCHINDUCTOR_COMPILE_THREADS=2 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -w "$PROJECT_ROOT" --entrypoint "$RUNTIME_ENV/bin/python" \
  sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624 \
  -u -B -m torch.distributed.run --nnodes=1 --master_addr=127.0.0.1 --master_port=29579 --nproc_per_node="$NPROC" -- "$@"
