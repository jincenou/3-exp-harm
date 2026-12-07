#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/mnt/ojc/workplace2/dh_scene_tau
TASK_ENV=/mnt/ojc/miniconda3/envs/dh_moe
exec docker run --rm --network none --read-only --security-opt=no-new-privileges --cap-drop ALL \
  --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,nosuid,nodev,size=1073741824,mode=1777 \
  --mount type=bind,src=/mnt/ojc/workplace2,dst=/mnt/ojc/workplace2,readonly \
  --mount type=bind,src="$TASK_ROOT/fid",dst="$TASK_ROOT/fid" \
  --mount type=bind,src="$TASK_ENV",dst="$TASK_ENV",readonly \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONNOUSERSITE=1 \
  -e PYTHONPATH="$TASK_ROOT/fid/code" -e MPLCONFIGDIR="$TASK_ROOT/fid/cache/mpl" \
  -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 \
  -w "$TASK_ROOT" --entrypoint "$TASK_ENV/bin/python" \
  sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624 -u -B "$@"
