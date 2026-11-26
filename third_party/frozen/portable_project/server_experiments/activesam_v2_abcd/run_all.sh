#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON_EXECUTABLE:-python}"
PATHS="${SERVER_PATHS_CONFIG:-configs/server_paths.yaml}"
MODE="formal"
for arg in "$@"; do
  case "$arg" in
    --dry-run) MODE="dry" ;;
    --smoke) MODE="smoke" ;;
    --fresh) "$PY" "$ROOT/scripts/fresh_output.py" --paths "$PATHS" ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done
cd "$ROOT"
if [[ "$MODE" == "dry" ]]; then
  "$PY" scripts/dry_run.py --paths "$PATHS"
  exit 0
fi
echo "STEP 0 validate_server"
bash validate_server.sh
echo "STEP 1 verify official v2 signature"
"$PY" scripts/verify_official_signatures.py
echo "STEP 2 verify/build calibration 2k manifest"
"$PY" scripts/build_calibration_manifest.py --paths "$PATHS"
if [[ "$MODE" == "smoke" ]]; then
  echo "SMOKE calibration fixture (1 image; isolated output)"
  bash run_calibration.sh --smoke
  echo "SMOKE evaluation (1 image per dataset; isolated output)"
  bash run_full8.sh --smoke
  exit 0
fi
echo "STEP 3 run B/C/D 2k calibration"
bash run_calibration.sh
echo "STEP 4 validate generated signatures"
"$PY" scripts/validate_signatures.py --paths "$PATHS"
echo "STEP 5 smoke evaluation"
bash run_calibration.sh --smoke
bash run_full8.sh --smoke
echo "STEP 6 full8 A/B/C/D evaluation"
bash run_full8.sh
echo "STEP 7 aggregate tables"
"$PY" scripts/make_main_table.py --paths "$PATHS"
echo "STEP 8 generate report"
"$PY" scripts/generate_run_report.py --paths "$PATHS"
"$PY" scripts/build_run_provenance.py --paths "$PATHS"
