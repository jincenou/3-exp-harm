#!/usr/bin/env bash
set -euo pipefail
FID_ROOT=/mnt/ojc/workplace2/dh_tau
FID_ENV=/mnt/ojc/miniconda3/envs/dh_moe
FID_IMAGE=sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624
# CPU only: no GPU request, no network, upstream mounts read-only. The sole
# persistent writable mount contains the verifier's audit results.
exec docker run --rm --network none --read-only --security-opt=no-new-privileges --cap-drop ALL \
  --user "$(id -u):$(id -g)" --shm-size=512m \
  --tmpfs /tmp:rw,nosuid,nodev,size=536870912,mode=1777 \
  --mount type=bind,src=/mnt/ojc/workplace2,dst=/mnt/ojc/workplace2,readonly \
  --mount type=bind,src="$FID_ROOT/audit/fid",dst="$FID_ROOT/audit/fid" \
  --mount type=bind,src="$FID_ENV",dst="$FID_ENV",readonly \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONNOUSERSITE=1 \
  -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 \
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
  -w "$FID_ROOT" --entrypoint "$FID_ENV/bin/python" "$FID_IMAGE" -u -B code/fid_integrity.py "$@"
