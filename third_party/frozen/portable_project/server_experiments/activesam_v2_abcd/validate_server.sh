#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON_EXECUTABLE:-python}"
PATHS="${SERVER_PATHS_CONFIG:-configs/server_paths.yaml}"
echo "hostname: $(hostname)"
uname -a
command -v nvidia-smi >/dev/null && nvidia-smi || true
"$PY" --version
cd "$ROOT"
"$PY" scripts/validate_server.py --paths "$PATHS"
