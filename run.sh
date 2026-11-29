#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT_DIR="$(dirname "$SCRIPT_DIR")"

# Create venv if missing
if [ ! -d "$SCRIPT_DIR/.venv" ]; then
    echo "[setup] Creating virtual environment..."
    uv sync --project "$SCRIPT_DIR"
fi

# Check XML model
if [ ! -f "$SCRIPT_DIR/model/scene.xml" ]; then
    echo "[error] model/scene.xml not found" >&2
    exit 1
fi

export DELTA_X_TARGET="${DELTA_X_TARGET:-0.20}"
export DELTA_Y_TARGET="${DELTA_Y_TARGET:--0.05}"

echo "[run] DELTA_X_TARGET=$DELTA_X_TARGET  DELTA_Y_TARGET=$DELTA_Y_TARGET"

cd "$PARENT_DIR"
uv run --project "$SCRIPT_DIR" python -m hybrid_push_control_panda.main
