#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/ojc/workplace2/dh_tau
ENV=/mnt/ojc/miniconda3/envs/dh_moe
mkdir -p "$ROOT/cache/tmp"
if [[ "${1:-}" == code/scan.py || "${1:-}" == code/temporal.py ]]; then
  mkdir -p "$ROOT/runs/locks"
  JOB_LOCK_KEY="$(python3 -c 'import hashlib,json,sys; print(hashlib.sha256(json.dumps(sys.argv[1:]).encode()).hexdigest())' "$@")"
  exec 9>"$ROOT/runs/locks/$JOB_LOCK_KEY.lock"
  flock 9
fi
python3 "$ROOT/code/preflight.py" "$@"
if [[ -n "${DH_TIMESTEP_AUDIT_LOG:-}" && ( "${1:-}" == code/scan.py || "${1:-}" == code/temporal.py ) ]]; then
  set -- code/instrumented_entry.py "$@"
fi
exec docker run --rm --network none --read-only --security-opt=no-new-privileges --cap-drop ALL \
  --gpus "${DH_GPUS:-device=4}" --user "$(id -u):$(id -g)" --shm-size=8g \
  --mount type=bind,src=/mnt/ojc/workplace2,dst=/mnt/ojc/workplace2,readonly \
  --mount type=bind,src="$ROOT",dst="$ROOT" \
  --mount type=bind,src="$ENV",dst="$ENV",readonly \
  --mount type=bind,src=/mnt/hlk/workspace/harmonizer_official_recipe_20261012/weights,dst=/mnt/hlk/workspace/harmonizer_official_recipe_20261012/weights,readonly \
  -e HOME="$ROOT/cache" -e TMPDIR="$ROOT/cache/tmp" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONNOUSERSITE=1 \
  -e PYTHONPATH="$ROOT/code" -e TORCH_HOME="$ROOT/cache/torch" -e HF_HUB_OFFLINE=1 \
  -e CUDA_CACHE_PATH="$ROOT/cache/cuda" -e TRITON_CACHE_DIR="$ROOT/cache/triton" \
  -e TORCHINDUCTOR_CACHE_DIR="$ROOT/cache/inductor" -e USER=ojc \
  -e NCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo -e OMP_NUM_THREADS=4 -e MPLCONFIGDIR="$ROOT/cache/mpl" \
  -e DH_TIMESTEP_AUDIT_LOG="${DH_TIMESTEP_AUDIT_LOG:-}" \
  -w "$ROOT" --entrypoint "$ENV/bin/python" \
  sha256:42825c44f15e6b2b425b09a0e1053e5c7d02b2a3952356b8b07b44ddc3245624 -u -B "$@"
