#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/ojc/workplace2/dh_moe
ENV=/mnt/ojc/miniconda3/envs/dh_moe
mkdir -p "$ROOT/cache/tmp" "$ROOT/cache/torch/hub/checkpoints"
exec docker run --rm --network none --read-only --security-opt=no-new-privileges --cap-drop ALL \
  --gpus "${DH_GPUS:-device=1}" --user "$(id -u):$(id -g)" --shm-size=8g \
  --mount type=bind,src=/mnt/ojc/workplace2,dst=/mnt/ojc/workplace2,readonly \
  --mount type=bind,src="$ROOT",dst="$ROOT" \
  --mount type=bind,src="$ENV",dst="$ENV",readonly \
  --mount type=bind,src=/mnt/hlk/workspace/harmonizer_official_recipe_20261012/weights,dst=/mnt/hlk/workspace/harmonizer_official_recipe_20261012/weights,readonly \
  -e HOME="$ROOT/cache" -e TMPDIR="$ROOT/cache/tmp" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONNOUSERSITE=1 \
  -e PYTHONPATH="$ROOT/code" -e TORCH_HOME="$ROOT/cache/torch" -e HF_HUB_OFFLINE=1 \
  -e CUDA_CACHE_PATH="$ROOT/cache/cuda" -e TRITON_CACHE_DIR="$ROOT/cache/triton" \
  -e TORCHINDUCTOR_CACHE_DIR="$ROOT/cache/inductor" -e USER=ojc \
  -e NCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo \
  -e OMP_NUM_THREADS=4 -e MPLCONFIGDIR="$ROOT/cache/mpl" \
  -w "$ROOT" --entrypoint "$ENV/bin/python" \
  sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624 -u -B "$@"
