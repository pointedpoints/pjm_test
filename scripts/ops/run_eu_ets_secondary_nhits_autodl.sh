#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-/root/autodl-tmp/pjm_remaster_eu_ets_clean}
PYTHON_BIN=${PYTHON_BIN:-/root/miniconda3/bin/python}
OUTPUT_DIR=${OUTPUT_DIR:-$PROJECT_DIR/artifacts_experiments/eu_ets_secondary_nhits}
LOG_PATH=${LOG_PATH:-$OUTPUT_DIR/run.log}
SHUTDOWN_ON_EXIT=${SHUTDOWN_ON_EXIT:-1}

mkdir -p "$OUTPUT_DIR"

cleanup() {
  exit_code=$?
  if [[ "$SHUTDOWN_ON_EXIT" == "1" ]]; then
    poweroff || true
  fi
  exit "$exit_code"
}
trap cleanup EXIT

cd "$PROJECT_DIR"

export PYTHONPATH="$PROJECT_DIR/src:${PYTHONPATH:-}"

"$PYTHON_BIN" scripts/experiments/train_eu_ets_secondary_nhits.py "$@" 2>&1 | tee "$LOG_PATH"
