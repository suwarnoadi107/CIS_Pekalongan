#!/bin/bash
#SBATCH --job-name=cis_s2s_ops
#SBATCH --partition=gpu             # Sesuaikan nama partisi GPU di klaster (cek: sinfo -o "%P %G")
#SBATCH --gres=gpu:1                # Pada klaster MIG spesifik bisa --gres=gpu:1g.10gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=S2S_Operational/logs/slurm_ops_%j.log

set -euo pipefail
export TZ=Asia/Jakarta
export CIS_ROOT="${CIS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"

# Hormati alokasi GPU dari Slurm (fallback ke GPU 0 bila tidak disetel scheduler)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR

mkdir -p "$CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/logs"
"$PYTHON_BIN" "$CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/main_operational.py" --vars all
