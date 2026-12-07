#!/usr/bin/env bash
set -euo pipefail
TASK_REVIEW_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="$TASK_REVIEW_ROOT/runtime/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export FONTCONFIG_FILE="$TASK_REVIEW_ROOT/runtime/fonts.conf"
export PLAYWRIGHT_BROWSERS_PATH="$TASK_REVIEW_ROOT/runtime/browsers"
exec /home/ojc/.vscode-server/cli/servers/Stable-a717861c07586a53d83b80d742cd3f59b20a6273/server/node "$@"
