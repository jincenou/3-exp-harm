#!/usr/bin/env bash
set -euo pipefail
RANK_ROOT=/mnt/ojc/workplace2/DriveHarm-3_main_review_20261205
RANK_ENV=/mnt/ojc/miniconda3/envs/dh_moe
RANK_RUN="$RANK_ROOT/runs/rank_20261205"
RANK_NAME_ARGS=()
if [[ -n "${DH_RANK_JOB_NAME:-}" ]]; then
  [[ "$DH_RANK_JOB_NAME" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
  RANK_NAME_ARGS=(--name "$DH_RANK_JOB_NAME" --label "harmonizer_rank.root=$RANK_ROOT")
fi
mkdir -p "$RANK_RUN/cache/tmp" "$RANK_RUN/cache/cuda"
exec docker run --rm "${RANK_NAME_ARGS[@]}" --network none --read-only \
  --security-opt=no-new-privileges --cap-drop ALL --gpus all \
  --user "$(id -u):$(id -g)" --shm-size=16g \
  --mount type=bind,src=/mnt,dst=/mnt,readonly \
  --mount type=bind,src="$RANK_ROOT",dst="$RANK_ROOT" \
  --tmpfs /tmp:rw,nosuid,nodev,size=1073741824,mode=1777 \
  -e TMPDIR=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONNOUSERSITE=1 \
  -e PYTHONPATH="$RANK_ROOT:/mnt/ojc/workplace2/dh_scene/vendor" \
  -e TORCH_HOME=/mnt/ojc/workplace2/dh_scene/cache/torch \
  -e HF_HOME=/mnt/ojc/workplace2/dh_scene/cache/huggingface -e HF_HUB_OFFLINE=1 \
  -e XDG_CACHE_HOME="$RANK_RUN/cache" -e CUDA_CACHE_PATH="$RANK_RUN/cache/cuda" \
  -e TRITON_CACHE_DIR="$RANK_RUN/cache/triton" -e TORCHINDUCTOR_CACHE_DIR="$RANK_RUN/cache/inductor" \
  -e CUDA_VISIBLE_DEVICES="${DH_RANK_GPUS:-0,1,2,3,4,5,6,7}" \
  -e NCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo -e OMP_NUM_THREADS=4 \
  -e MPLCONFIGDIR="$RANK_RUN/cache/mpl" \
  -w "$RANK_ROOT" --entrypoint "$RANK_ENV/bin/python" \
  sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624 -u -B "$@"
