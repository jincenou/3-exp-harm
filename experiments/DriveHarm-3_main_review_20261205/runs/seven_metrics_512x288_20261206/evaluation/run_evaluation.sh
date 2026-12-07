#!/usr/bin/env bash
set -euo pipefail
EVALUATION_DIRECTORY=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec python "$EVALUATION_DIRECTORY/evaluate.py" "$@"
