#!/usr/bin/env bash
# Script untuk menjalankan seleksi model otomatis pada AWQM_FORECAST_SYSTEM
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================================"
echo "  AWQM FORECAST SYSTEM - MODEL SELECTION RUNNER"
echo "============================================================"

python3 main.py "$@"
