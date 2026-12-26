#!/bin/bash
set -e

# Harden multi-threading and prevent C-library crashes (NetCDF/HDF5/OpenMP/GDAL)
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR

# Detect active or exported climate_pekal conda python binary (portable for HPC)
if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python" ]; then
        PYTHON_BIN="${CONDA_PREFIX}/bin/python"
    elif command -v python &> /dev/null; then
        PYTHON_BIN="$(command -v python)"
    else
        PYTHON_BIN="python3"
    fi
fi

WORKERS="${WORKERS:-2}"
SUBSYSTEMS=("S2S_Precip" "S2S_Tavg" "S2S_Tmin" "S2S_Tmax" "S2S_SSRD" "S2S_Wind")

# Parse command line flags and arguments
CUSTOM_DATES=()
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -w|--workers)
            WORKERS="$2"
            shift 2
            ;;
        --workers=*)
            WORKERS="${1#*=}"
            shift
            ;;
        [0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9])
            CUSTOM_DATES+=("$1")
            shift
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

# Function to process a single date range
process_period() {
    local s_date=$1
    local e_date=$2

    echo "===================================================================="
    echo "📅 MENJALANKAN PIPELINE RETRIEVAL: $s_date s.d. $e_date (Workers: $WORKERS)"
    echo "===================================================================="

    # 1. Jalankan Stage 1 & 3 sekali di S2S_Precip untuk memperbarui Observasi AWS bersama
    #echo "📡 [1/2] Sinkronisasi Data Observasi AWS (Pusat)..."
    #$PYTHON_BIN S2S_ModelTraining/S2S_Precip/master_orchestrator.py --stage 1,3 --start-date "$s_date" --end-date "$e_date" --workers "$WORKERS" "${EXTRA_ARGS[@]}"

    # 2. Proses Reanalisis & Prep untuk masing-masing subsystem
    for sub in "${SUBSYSTEMS[@]}"; do
        echo "--------------------------------------------------------------------"
        echo "🚀 Memproses Data Prep & Reanalisis untuk: $sub ($s_date s.d. $e_date)"
        echo "--------------------------------------------------------------------"
        $PYTHON_BIN S2S_ModelTraining/$sub/master_orchestrator.py --stage 2,4,5,6 --start-date "$s_date" --end-date "$e_date" --workers "$WORKERS" "${EXTRA_ARGS[@]}"
    done
}

# Jika user memberikan sepasang tanggal (misal: ./s2s_retrieval.sh 2025-10-01 2025-10-31 -w 2)
if [ ${#CUSTOM_DATES[@]} -ge 2 ]; then
    process_period "${CUSTOM_DATES[0]}" "${CUSTOM_DATES[1]}"
elif [ ${#CUSTOM_DATES[@]} -eq 1 ]; then
    echo "❌ Error: Harap berikan start-date dan end-date berpasangan (format YYYY-MM-DD YYYY-MM-DD)."
    exit 1
else
    # Periode default
    process_period "2025-10-01" "2025-10-31"
    process_period "2025-11-01" "2025-11-30"
    process_period "2025-12-01" "2025-12-31"
    process_period "2026-01-01" "2026-01-31"
    process_period "2026-02-01" "2026-02-28"
    process_period "2026-03-01" "2026-03-31" 
    process_period "2026-04-01" "2026-04-30"
    #process_period "2026-05-01" "2026-05-31"
    #process_period "2026-06-01" "2026-06-30"
    #process_period "2026-07-01" "2026-07-31"
    #process_period "2026-08-01" "2026-08-31"
    process_period "2026-09-01" "2026-09-30"
fi 

