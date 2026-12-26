"""
CLI Utility: Apply Best RH Correction Model to Generate/Update pekal_rh_raw.csv & pklg_rh_corrected.csv

Skrip ini memuat model terbaik aktif (`best_model_rh/best_model_rh.pkl`),
melakukan inferensi kelembapan relatif terkoreksi pada dataset `pekal_rh_raw.csv` dan grid `pklg_input_rh.csv`,
menambahkan kolom baru `mswx_rh_corrected`, dan menyimpannya secara otomatis ke:
1. `pekal_rh_raw.csv` (di folder _ML_DATA)
2. `pklg_rh_corrected.csv` (di folder _PKLG_DATA)

Contoh Penggunaan:
    # 1. Menjalankan secara default
    python apply_best_rh_model.py

    # 2. Menjalankan dengan path kustom
    python apply_best_rh_model.py --input-csv ../_DATASET_NEW/_ML_DATA/pekal_rh_raw.csv
"""

import os
import sys
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.append(SCRIPT_DIR)

try:
    from .model_config import (
        DEFAULT_DATA_PATH,
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_RH_CORRECTED_PATH
    )
    from .model_comparator import RHModelVersionComparator
except (ImportError, ValueError):
    from model_config import (
        DEFAULT_DATA_PATH,
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_RH_CORRECTED_PATH
    )
    from model_comparator import RHModelVersionComparator


def main():
    parser = argparse.ArgumentParser(
        description="Apply Best RH Model & Generate/Update pekal_rh_raw.csv and pklg_rh_corrected.csv"
    )
    parser.add_argument(
        "--input-csv",
        type=str,
        default=DEFAULT_DATA_PATH,
        help="Path ke berkas pekal_rh_raw.csv (default: pekal_rh_raw.csv)"
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=DEFAULT_DATA_PATH,
        help="Path tujuan pekal_rh_raw.csv (default: pekal_rh_raw.csv)"
    )
    parser.add_argument(
        "--pklg-grid-csv",
        type=str,
        default=DEFAULT_PKLG_GRID_PATH,
        help="Path ke berkas pklg_input_rh.csv (default: pklg_input_rh.csv)"
    )
    parser.add_argument(
        "--pklg-output-csv",
        type=str,
        default=DEFAULT_PKLG_RH_CORRECTED_PATH,
        help="Path tujuan pklg_rh_corrected.csv"
    )
    parser.add_argument(
        "--model-pkl",
        type=str,
        default=None,
        help="Path ke berkas pickle model (default: best_model_rh/best_model_rh.pkl)"
    )

    args = parser.parse_args()

    comparator = RHModelVersionComparator(
        base_models_dir=SCRIPT_DIR,
        data_path=args.input_csv
    )
    # 1. Generate pekal_precip_raw.csv
    comparator.generate_pekal_precip_raw(
        model_pkl_path=args.model_pkl,
        output_csv_path=args.output_csv
    )

    # 2. Generate pklg_rh_corrected.csv
    if args.pklg_grid_csv and os.path.exists(args.pklg_grid_csv):
        comparator.generate_pklg_rh_corrected(
            model_pkl_path=args.model_pkl,
            input_csv_path=args.pklg_grid_csv,
            output_csv_path=args.pklg_output_csv
        )


if __name__ == "__main__":
    main()

