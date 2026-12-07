#!/usr/bin/env bash
set -euo pipefail
root=/mnt/ojc/workplace2/diffusion_harmonizer
if [[ $# -lt 1 || $# -gt 2 || ( "$1" != temporal && "$1" != nontemporal ) ]]; then
    echo "Usage: run.sh {temporal|nontemporal} [input_image_directory]" >&2
    exit 2
fi
mode=$1
src=${2:-$root/inputs/private}
[[ -d "$src" ]] || { echo "Missing input directory: $src" >&2; exit 2; }
run=$(mktemp -d "$root/outputs/${mode}_XXXXXXXX")
log="$root/logs/$(basename "$run").log"
exec > >(tee "$log") 2>&1
echo "Run directory: $run"
echo "Source directory: $src"
/usr/bin/python3 - "$src" "$run/input" <<'PY'
from pathlib import Path
import shutil, sys
source, dest = map(Path, sys.argv[1:])
files = sorted(source.iterdir())
if not files:
    raise ValueError(f"Empty input directory: {source}")
dest.mkdir()
for path in files:
    if not path.is_file() or path.suffix not in {".jpg", ".jpeg", ".png"}:
        raise ValueError(f"Expected only official input image formats: {path}")
    shutil.copyfile(path, dest / path.name)
PY
args=(--input_image "$run/input" --model_path "$root/official/models/diffusion_harmonizer.pkl"
      --model_identifier enhanced --timestep 250 --resolution 1024 --use_sched)
if [[ "$mode" == nontemporal ]]; then args+=(--nontemporal); fi
printf '%q ' /usr/bin/python inference_pix2pix_turbo_harmonizer.py "${args[@]}"
printf '\n'
"$root/container.sh" "$root/infer.py" "${args[@]}"
