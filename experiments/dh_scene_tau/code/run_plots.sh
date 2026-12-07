#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=/mnt/ojc/workplace2/dh_scene_tau
TASK_ENV=/mnt/ojc/miniconda3/envs/dh_moe
exec docker run --rm --network none --read-only --security-opt=no-new-privileges --cap-drop ALL \
  --user "$(id -u):$(id -g)" \
  --mount type=bind,src="$TASK_ROOT",dst="$TASK_ROOT" \
  --mount type=bind,src="$TASK_ENV",dst="$TASK_ENV",readonly \
  --mount type=bind,src=/mnt/public_data/nuScenes/v1.0-trainval/scene.json,dst=/mnt/public_data/nuScenes/v1.0-trainval/scene.json,readonly \
  -e TMPDIR="$TASK_ROOT/cache/tmp" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONNOUSERSITE=1 \
  -e MPLCONFIGDIR="$TASK_ROOT/cache/mpl" -e MPLBACKEND=Agg -e OMP_NUM_THREADS=2 \
  -w "$TASK_ROOT" --entrypoint "$TASK_ENV/bin/python" \
  sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624 -u -B code/plot_results.py "$@"
