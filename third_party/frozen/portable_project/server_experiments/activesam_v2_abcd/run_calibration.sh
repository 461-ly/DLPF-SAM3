#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON_EXECUTABLE:-python}"
PATHS="${SERVER_PATHS_CONFIG:-configs/server_paths.yaml}"
MODE=()
[[ "${1:-}" == "--smoke" ]] && MODE=(--smoke)
cd "$ROOT"
"$PY" scripts/build_calibration_manifest.py --paths "$PATHS"
"$PY" scripts/calibrate_abcd.py --paths "$PATHS" "${MODE[@]}"
