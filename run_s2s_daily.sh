#!/usr/bin/env bash
set -uo pipefail

CIS_ROOT="${CIS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
S2S_OPS="$CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational"
LOGS_DIR="$S2S_OPS/logs"

mkdir -p "$LOGS_DIR"

export TZ=Asia/Jakarta
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR

# 1. Pulling GCM S2S terbaru dari ECMWF CDS API (gagal parsial tetap lanjut downscaling)
"$PYTHON_BIN" -c "
import sys
from datetime import datetime
sys.path.insert(0, '$S2S_OPS')
from Pulling.run_pulling import run_pulling
run_pulling(datetime.now())
" >> "$LOGS_DIR/s2s_pulling.log" 2>&1 || true

# 2. Downscaling SRDRN 1 km (8 variabel) + Dual Master Zarr + CSV stasiun
"$PYTHON_BIN" "$S2S_OPS/main_operational.py" --vars all >> "$LOGS_DIR/s2s_operational.log" 2>&1
