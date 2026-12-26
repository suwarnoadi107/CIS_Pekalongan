#!/bin/bash
# ==============================================================================
# Script: run_model_selection.sh (Bridge to Master Orchestrator)
# Proyek: AWQM System
#
# Seluruh pipeline model selection kini dialihkan ke Master Orchestrator Python.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "[ORCHESTRATOR BRIDGE] Mengalihkan ke master_orchestrator.py (Stage 4: Best Model Selection)..."
python3 "$ROOT_DIR/master_orchestrator.py" --stage 4 "$@"
