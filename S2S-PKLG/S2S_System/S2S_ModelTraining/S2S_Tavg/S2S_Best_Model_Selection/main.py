"""
================================================================================
🚀 S2S BEST MODEL SELECTION - CLI ENTRY POINT
================================================================================
Script eksekusi utama untuk subsistem S2S_Best_Model_Selection.
Mendukung opsi pencadangan pra-training, benchmarking komparasi metrik model,
dan eksekusi promosi model operasional terbaik.

Contoh Penggunaan:
1. Menjalankan seleksi model terbaik dan promosi:
   python S2S_Best_Model_Selection/main.py

2. Menjalankan simulasi tanpa modifikasi file (Dry Run):
   python S2S_Best_Model_Selection/main.py --dry-run

3. Melakukan pencadangan ruang kerja MODEL/ sebelum S2S_DL_Training dimulai:
   python S2S_Best_Model_Selection/main.py --backup-pre-training

4. Menjalankan untuk model GCM dan Step tertentu:
   python S2S_Best_Model_Selection/main.py --gcms ECMWF JMA --step-start 1 --step-end 10
"""

import sys
import argparse
from pathlib import Path
from typing import List

# Setup root path resolution
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

try:
    from config import DEFAULT_GCMS, DEFAULT_STEP_START, DEFAULT_STEP_END
    from backup_manager import backup_training_workspace
    from model_selector import S2SBestModelSelector
except ImportError:
    from S2S_Best_Model_Selection.config import DEFAULT_GCMS, DEFAULT_STEP_START, DEFAULT_STEP_END
    from S2S_Best_Model_Selection.backup_manager import backup_training_workspace
    from S2S_Best_Model_Selection.model_selector import S2SBestModelSelector


def main():
    parser = argparse.ArgumentParser(
        description="S2S Best Model Selection & Promotion Engine for Operational Downscaling",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--gcms",
        nargs="+",
        default=DEFAULT_GCMS,
        help="Daftar model GCM yang akan dievaluasi dan dibandingkan (e.g. ECMWF JMA KMA).",
    )
    parser.add_argument(
        "--step-start",
        type=int,
        default=DEFAULT_STEP_START,
        help="Langkah hari prakiraan awal (step start, 1 s.d. 34).",
    )
    parser.add_argument(
        "--step-end",
        type=int,
        default=DEFAULT_STEP_END,
        help="Langkah hari prakiraan akhir (step end, 1 s.d. 34).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Jalankan simulasi evaluasi dan komparasi tanpa memindahkan/mengganti file.",
    )
    parser.add_argument(
        "--force-promote",
        action="store_true",
        help="Paksa promosi model kandidat ke operasional S2S_Ops terlepas dari skor komparasi.",
    )
    parser.add_argument(
        "--backup-pre-training",
        action="store_true",
        help="Cadangkan seluruh file lama di MODEL/ (Model, MeanStd, Visualization) ke MODEL/Last_Version/ sebelum memulai S2S_DL_Training.",
    )
    parser.add_argument(
        "--include-loaders",
        action="store_true",
        help="Ikutkan pencadangan file DataLoader (.pt) saat menjalankan --backup-pre-training.",
    )

    args = parser.parse_args()

    # 1. Jika pengguna meminta pencadangan pra-training
    if args.backup_pre_training:
        print("[*] Menjalankan pencadangan pra-training untuk seluruh data MODEL/ ...")
        backup_training_workspace(include_loaders=args.include_loaders, verbose=True)
        print("[✓] Pencadangan pra-training selesai. Folder MODEL/ bersih dan siap untuk S2S_DL_Training.")
        return

    # 2. Jalankan pipeline seleksi model terbaik
    selector = S2SBestModelSelector(
        gcms=args.gcms,
        step_range=(args.step_start, args.step_end),
        dry_run=args.dry_run,
        force_promote=args.force_promote,
    )

    summary = selector.run_selection_pipeline()
    return summary


if __name__ == "__main__":
    main()
