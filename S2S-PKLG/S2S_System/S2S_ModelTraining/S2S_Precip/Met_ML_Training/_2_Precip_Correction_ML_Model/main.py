"""
Main CLI Runner: Precipitation Correction Machine Learning Training, Evaluation & Version Comparator.

Contoh Penggunaan:
    # 1. Menjalankan seleksi model dan pelatihan versi terbaru
    python main.py

    # 2. Menjalankan pelatihan lalu membandingkan dengan previous models & auto-rename best_model_precip
    python main.py --compare

    # 3. Menjalankan dengan hyperparameter tuning GridSearchCV
    python main.py --tune --compare

    # 4. Menjalankan hanya komparasi antar model yang sudah ada
    python model_comparator.py
"""

import os
import sys
import time
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.append(SCRIPT_DIR)

try:
    from .model_config import (
        MODEL_RESULT_FOLDER,
        DEFAULT_DATA_PATH,
        PREDICTORS,
        PREDICTAND
    )
    from .base_model_selection import PrecipModelSelector
    from .best_model_training import PrecipModelFullTrain
    from .model_comparator import PrecipModelVersionComparator
except (ImportError, ValueError):
    from model_config import (
        MODEL_RESULT_FOLDER,
        DEFAULT_DATA_PATH,
        PREDICTORS,
        PREDICTAND
    )
    from base_model_selection import PrecipModelSelector
    from best_model_training import PrecipModelFullTrain
    from model_comparator import PrecipModelVersionComparator


def run_pipeline(
    data_path: str = DEFAULT_DATA_PATH,
    output_dir: str = MODEL_RESULT_FOLDER,
    tune_hyperparameters: bool = False,
    skip_selection: bool = False,
    compare_versions: bool = False
):
    """
    Eksekusi alur penuh Machine Learning Precipitation Correction:
    1. Base Model Selection & Stacking (MLP) Backward Elimination.
    2. Best Model Evaluation, Metrics Export (Polars), dan Visualisasi Plot Diagnostik.
    3. (Opsional) Version Comparison & Auto-Renaming ke `best_model_precip`.
    """
    start_time = time.time()
    print("================================================================================")
    print("      S2S PEKALONGAN - PRECIPITATION (CH) BIAS CORRECTION ML PIPELINE           ")
    print("================================================================================")
    print(f"  Dataset Path     : {data_path}")
    print(f"  Output Directory : {output_dir}")
    print(f"  Predictors ({len(PREDICTORS)})   : {', '.join(PREDICTORS)}")
    print(f"  Predictand       : {PREDICTAND}")
    print(f"  Tuning Grid      : {'AKTIF' if tune_hyperparameters else 'NONAKTIF (Default Params)'}")
    print(f"  Compare Versions : {'AKTIF (Auto-Rename best_model_precip)' if compare_versions else 'NONAKTIF'}")
    print("================================================================================\n")

    # Tahap 1: Seleksi Model Dasar & Backward Elimination Stacking MLP
    if not skip_selection:
        print("\n>>> [TAHAP 1/3] SELEKSI MODEL DASAR & STACKING MLP BACKWARD ELIMINATION <<<")
        selector = PrecipModelSelector(
            data_path=data_path,
            model_result_path=output_dir,
            predictors=PREDICTORS,
            target_col=PREDICTAND,
            tune_hyperparameters=tune_hyperparameters
        )
        selector.run_model_selection()
    else:
        print("\n>>> [TAHAP 1/3] Melewati seleksi model (menggunakan model yang telah tersedia) <<<")

    # Tahap 2: Evaluasi Komprehensif & Plotting
    print("\n>>> [TAHAP 2/3] EVALUASI MODEL FINAL & GENERASI PLOT DIAGNOSTIK <<<")
    trainer = PrecipModelFullTrain(
        data_path=data_path,
        model_result_path=output_dir,
        predictors=PREDICTORS,
        target_col=PREDICTAND
    )
    df_eval = trainer.evaluate_and_plot()

    # Tahap 3: Pembandingan versi model (jika diminta)
    if compare_versions:
        print("\n>>> [TAHAP 3/3] MEMBANDINGKAN DENGAN PREVIOUS MODELS & AUTO-RENAME BEST_MODEL_PRECIP <<<")
        comparator = PrecipModelVersionComparator(
            base_models_dir=SCRIPT_DIR,
            data_path=data_path
        )
        comparator.compare_and_promote_best_model()

    elapsed = time.time() - start_time
    print("\n================================================================================")
    print(f"  [✓] PIPELINE PRECIPITATION ML SELESAI DENGAN SUKSES DALAM {elapsed:.2f} DETIK!")
    print(f"  Direktori Hasil : {output_dir}")
    print("================================================================================")
    return df_eval


def main():
    parser = argparse.ArgumentParser(
        description="S2S Pekalongan Precipitation Bias Correction Machine Learning Pipeline"
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=DEFAULT_DATA_PATH,
        help="Path ke berkas dataset CSV (pekal_precip_raw.csv)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=MODEL_RESULT_FOLDER,
        help="Direktori penyimpanan hasil model dan plot"
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Jalankan hyperparameter tuning GridSearchCV sebelum seleksi model"
    )
    parser.add_argument(
        "--skip-selection",
        action="store_true",
        help="Lewati tahap seleksi jika file model pickle sudah ada"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Bandingkan model terbaru dengan previous models dan auto-rename model terbaik sebagai best_model_precip"
    )

    args = parser.parse_args()

    run_pipeline(
        data_path=args.data_path,
        output_dir=args.output_dir,
        tune_hyperparameters=args.tune,
        skip_selection=args.skip_selection,
        compare_versions=args.compare
    )


if __name__ == "__main__":
    main()
