#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_ENV=/mnt/ojc/miniconda3/envs/dh_moe
GPU_INDEX=${DH_HISTORY_GPU:-7}
[[ "$GPU_INDEX" =~ ^[0-7]$ ]] || { echo 'DH_HISTORY_GPU must be 0–7' >&2; exit 2; }
mkdir -p "$PROJECT_ROOT/cache/tmp"
if [[ "${1:-}" == "scripts/evaluate.py" ]]; then
  set -- scripts/scope_evaluation.py "$@"
fi
exec docker run --rm --network none --read-only --security-opt=no-new-privileges --cap-drop ALL \
  --gpus "device=$GPU_INDEX" --user "$(id -u):$(id -g)" --shm-size=2g \
  --mount type=bind,src=/mnt/ojc/workplace2,dst=/mnt/ojc/workplace2,readonly \
  --mount type=bind,src="$PROJECT_ROOT",dst="$PROJECT_ROOT" \
  --mount type=bind,src="$RUNTIME_ENV",dst="$RUNTIME_ENV",readonly \
  --mount type=bind,src=/mnt/hlk/workspace/harmonizer_official_recipe_20261012/weights,dst=/mnt/hlk/workspace/harmonizer_official_recipe_20261012/weights,readonly \
  --mount type=bind,src=/mnt/hlk/runs/harmonizer_storm_splatad_paper_512x288_20261202/train,dst=/mnt/hlk/runs/harmonizer_storm_splatad_paper_512x288_20261202/train,readonly \
  --mount type=bind,src=/mnt/ojc/models/torch_cache/hub/checkpoints,dst=/mnt/ojc/models/torch_cache/hub/checkpoints,readonly \
  --mount type=bind,src=/mnt/ojc/.cache/torch/hub/checkpoints,dst=/mnt/ojc/.cache/torch/hub/checkpoints,readonly \
  -e TMPDIR="$PROJECT_ROOT/cache/tmp" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONNOUSERSITE=1 \
  -e PYTHONPATH="$PROJECT_ROOT/scripts:/mnt/ojc/workplace2/diffusion_harmonizer/official/src" \
  -e TORCH_HOME="$PROJECT_ROOT/cache/torch" -e HF_HUB_OFFLINE=1 -e HF_HOME="$PROJECT_ROOT/cache/huggingface" \
  -e XDG_CACHE_HOME="$PROJECT_ROOT/cache" -e CUDA_CACHE_PATH="$PROJECT_ROOT/cache/cuda" \
  -e TRITON_CACHE_DIR="$PROJECT_ROOT/cache/triton" -e TORCHINDUCTOR_CACHE_DIR="$PROJECT_ROOT/cache/inductor" \
  -e OMP_NUM_THREADS=4 -e MPLCONFIGDIR="$PROJECT_ROOT/cache/mpl" -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  -e NCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo \
  -w "$PROJECT_ROOT" --entrypoint "$RUNTIME_ENV/bin/python" \
  sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624 -u -B "$@"
