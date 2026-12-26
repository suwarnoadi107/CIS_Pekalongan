#!/bin/bash
#SBATCH --job-name=cis_s2s_retrain
#SBATCH --partition=gpu             # Sesuaikan partisi GPU durasi panjang (cek: sinfo -o "%P %G")
#SBATCH --gres=gpu:1                # Pada klaster MIG spesifik bisa --gres=gpu:1g.10gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm_retrain_%j.log

set -euo pipefail
export TZ=Asia/Jakarta
export CIS_ROOT="${CIS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR
export PYTHONUNBUFFERED=1

mkdir -p "$CIS_ROOT/S2S-PKLG/S2S_System/logs"
cd "$CIS_ROOT/S2S-PKLG/S2S_System"
# Mendukung auto-resume otomatis apabila melewati batas --time (kirim ulang sbatch untuk melanjutkan)
"$PYTHON_BIN" train_pipeline_master_s2s.py --overwrite
