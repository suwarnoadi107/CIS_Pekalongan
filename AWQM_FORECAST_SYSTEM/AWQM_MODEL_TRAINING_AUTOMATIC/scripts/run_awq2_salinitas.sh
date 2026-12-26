#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

echo "[ORCHESTRATOR BRIDGE] Mengalihkan ke master_orchestrator.py (AWQ2 - Salinitas (ppt))..."
python3 "$ROOT_DIR/master_orchestrator.py" --stage 2,3 --station AWQ2 --var "Salinitas (ppt)" "$@"
