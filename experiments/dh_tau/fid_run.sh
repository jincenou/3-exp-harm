#!/usr/bin/env bash
set -euo pipefail
FID_ROOT=/mnt/ojc/workplace2/dh_tau
FID_ENV=/mnt/ojc/miniconda3/envs/dh_moe
FID_IMAGE=sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624
FID_MODE=cuda
FID_GPU_SPEC=${DH_GPUS:-device=1}
if [[ "$FID_GPU_SPEC" == none ]]; then FID_MODE=cpu; fi
if [[ "${1:-}" == --cpu ]]; then FID_MODE=cpu; shift; fi
if [[ "${1:-}" == --gpu ]]; then
  [[ "${2:-}" =~ ^[0-7]$ ]] || { echo 'Expected --gpu 0..7' >&2; exit 2; }
  FID_GPU_SPEC="device=$2"; FID_MODE=cuda; shift 2
fi
FID_SCRIPT=code/fid_extract.py
if [[ "${1:-}" == code/*.py ]]; then FID_SCRIPT=$1; shift; fi
[[ "$FID_SCRIPT" == code/fid_extract.py || "$FID_SCRIPT" == code/fid_analyze.py ]] || { echo 'Unsupported FID script' >&2; exit 2; }
mkdir -p "$FID_ROOT/runs/fid" "$FID_ROOT/audit/fid" "$FID_ROOT/reports/fid"
FID_GPU_ARGS=()
if [[ "$FID_MODE" == cuda ]]; then FID_GPU_ARGS=(--gpus "$FID_GPU_SPEC"); fi
FID_SCRIPT_ARGS=("$@")
if [[ "$FID_SCRIPT" == code/fid_extract.py ]]; then FID_SCRIPT_ARGS+=(--device "$FID_MODE"); fi
exec docker run --rm --network none --read-only --security-opt=no-new-privileges --cap-drop ALL \
  "${FID_GPU_ARGS[@]}" --user "$(id -u):$(id -g)" --shm-size=1g \
  --tmpfs /tmp:rw,nosuid,nodev,size=536870912,mode=1777 \
  --mount type=bind,src=/mnt/ojc/workplace2,dst=/mnt/ojc/workplace2,readonly \
  --mount type=bind,src="$FID_ROOT/runs/fid",dst="$FID_ROOT/runs/fid" \
  --mount type=bind,src="$FID_ROOT/audit/fid",dst="$FID_ROOT/audit/fid" \
  --mount type=bind,src="$FID_ROOT/reports/fid",dst="$FID_ROOT/reports/fid" \
  --mount type=bind,src="$FID_ENV",dst="$FID_ENV",readonly \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONNOUSERSITE=1 -e PYTHONPATH="$FID_ROOT/code" \
  -e TORCH_HOME="$FID_ROOT/cache/torch" -e HF_HUB_OFFLINE=1 -e MPLCONFIGDIR=/tmp/matplotlib \
  -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 \
  -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  -w "$FID_ROOT" --entrypoint "$FID_ENV/bin/python" "$FID_IMAGE" -u -B "$FID_SCRIPT" "${FID_SCRIPT_ARGS[@]}"
