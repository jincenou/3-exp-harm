#!/usr/bin/env bash
set -euo pipefail
source /mnt/ojc/workplace2/diffusion_harmonizer/cache-env.sh
GPU=${DH_GPU:-1}
[[ "$GPU" =~ ^[0-7]$ ]] || { echo "DH_GPU must be a physical GPU index (0–7)" >&2; exit 2; }
cache_vars=(HF_HOME HF_HUB_CACHE HUGGINGFACE_HUB_CACHE HF_XET_CACHE TORCH_HOME PIP_CACHE_DIR XDG_CACHE_HOME TMPDIR CUDA_CACHE_PATH TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR MPLCONFIGDIR PYTHONDONTWRITEBYTECODE PYTHONNOUSERSITE)
args=()
for var in "${cache_vars[@]}"; do args+=(-e "$var"); done
shared=/mnt/hlk/workspace/harmonizer_official_recipe_20261012/weights
for file in diffusion_harmonizer.pkl cosmos/model.pt cosmos/tokenizer/tokenizer.pth; do
    args+=(--mount "type=bind,src=$shared/$file,dst=$shared/$file,readonly")
done
exec docker run --rm --network none --read-only --security-opt=no-new-privileges --cap-drop ALL \
    --gpus "device=$GPU" --user "$(id -u):$(id -g)" --shm-size=1g \
    --mount "type=bind,src=$ROOT,dst=$ROOT,readonly" \
    --mount "type=bind,src=$ROOT/cache,dst=$ROOT/cache" \
    --mount "type=bind,src=$ROOT/outputs,dst=$ROOT/outputs" \
    --mount "type=bind,src=$ROOT/logs,dst=$ROOT/logs" \
    -e HOME="$ROOT/cache" -e HF_HUB_OFFLINE=1 -e PYTHONPATH="$ROOT/official/src" \
    "${args[@]}" -w "$ROOT/official/src" --entrypoint /usr/bin/python \
    sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624 -B "$@"
