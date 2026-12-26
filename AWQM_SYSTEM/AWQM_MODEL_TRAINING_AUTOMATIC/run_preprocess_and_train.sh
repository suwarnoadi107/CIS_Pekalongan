#!/bin/bash
# ==============================================================================
# Script: run_preprocess_and_train.sh (Bridge to Master Orchestrator)
# Proyek: AWQM System
#
# Seluruh pipeline shell script kini dialihkan ke Master Orchestrator Python
# terpadu (master_orchestrator.py) demi kestabilan, audit log, dan kontrol tahap.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "[ORCHESTRATOR BRIDGE] Mengalihkan eksekusi ke master_orchestrator.py (Stages 2, 3, 4)..."
python3 "$ROOT_DIR/master_orchestrator.py" --stage 2,3,4 "$@"
