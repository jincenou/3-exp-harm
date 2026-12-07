#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/ojc/workplace2/dh_moe_research
ENV=/mnt/ojc/miniconda3/envs/dh_moe
RESEARCH_NAME_ARGS=()
if [[ -n "${RESEARCH_JOB_NAME:-}" ]]; then
  [[ "$RESEARCH_JOB_NAME" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
  RESEARCH_NAME_ARGS=(--name "$RESEARCH_JOB_NAME" --label "dh_moe_research.root=$ROOT" \
                   --label "dh_moe_research.job=${RESEARCH_JOB_KEY:?}" --label "dh_moe_research.token=${RESEARCH_JOB_TOKEN:?}")
fi
mkdir -p "$ROOT/cache/tmp" "$ROOT/cache/torch/hub/checkpoints" "$ROOT/cache/huggingface"
exec docker run --rm "${RESEARCH_NAME_ARGS[@]}" --network none --read-only --security-opt=no-new-privileges --cap-drop ALL \
  --gpus all --user "$(id -u):$(id -g)" --shm-size=16g \
  --mount type=bind,src=/mnt/ojc/workplace2,dst=/mnt/ojc/workplace2,readonly \
  --mount type=bind,src="$ROOT",dst="$ROOT" \
  --mount type=bind,src="$ENV",dst="$ENV",readonly \
  --mount type=bind,src=/mnt/hlk/workspace/harmonizer_official_recipe_20261012/weights,dst=/mnt/hlk/workspace/harmonizer_official_recipe_20261012/weights,readonly \
  -e TMPDIR="$ROOT/cache/tmp" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONNOUSERSITE=1 \
  -e PYTHONPATH="$ROOT/code:/mnt/ojc/workplace2/dh_scene/vendor" -e TORCH_HOME="/mnt/ojc/workplace2/dh_scene/cache/torch" \
  -e HF_HOME="/mnt/ojc/workplace2/dh_scene/cache/huggingface" -e HF_HUB_OFFLINE=1 \
  -e XDG_CACHE_HOME="$ROOT/cache" -e CUDA_CACHE_PATH="$ROOT/cache/cuda" \
  -e TRITON_CACHE_DIR="$ROOT/cache/triton" -e TORCHINDUCTOR_CACHE_DIR="$ROOT/cache/inductor" \
  -e CUDA_VISIBLE_DEVICES="${RESEARCH_GPUS:-0,1,2,3,4,5,6,7}" \
  -e NCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo \
  -e OMP_NUM_THREADS=4 -e MPLCONFIGDIR="$ROOT/cache/mpl" \
  -w "$ROOT" --entrypoint "$ENV/bin/python" \
  sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624 -u -B "$@"
