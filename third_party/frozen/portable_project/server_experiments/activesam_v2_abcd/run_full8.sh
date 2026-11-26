#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON_EXECUTABLE:-python}"
PATHS="${SERVER_PATHS_CONFIG:-configs/server_paths.yaml}"
MODE=()
[[ "${1:-}" == "--smoke" ]] && MODE=(--smoke)
cd "$ROOT"
"$PY" scripts/eval_abcd_full8.py --paths "$PATHS" "${MODE[@]}"
