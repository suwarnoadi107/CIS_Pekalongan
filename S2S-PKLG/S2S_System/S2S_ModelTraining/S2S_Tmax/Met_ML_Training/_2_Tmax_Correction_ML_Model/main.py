"""
Main CLI Runner: Maximum Temperature (Tmax) Bias Correction ML Training, Evaluation & Version Comparator.

Contoh Penggunaan:
    # 1. Menjalankan seleksi model dan pelatihan versi terbaru
    python main.py

    # 2. Menjalankan pelatihan lalu membandingkan dengan previous models & auto-promote best_model_tmax
    python main.py --compare

    # 3. Menjalankan dengan hyperparameter tuning GridSearchCV
    python main.py --tune --compare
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
    from .base_model_selection import TmaxModelSelector
    from .best_model_training import TmaxModelFullTrain
    from .model_comparator import TmaxModelVersionComparator
except (ImportError, ValueError):
    from model_config import (
        MODEL_RESULT_FOLDER,
        DEFAULT_DATA_PATH,
        PREDICTORS,
        PREDICTAND
    )
    from base_model_selection import TmaxModelSelector
    from best_model_training import TmaxModelFullTrain
    from model_comparator import TmaxModelVersionComparator


def run_pipeline(
    data_path: str = DEFAULT_DATA_PATH,
    output_dir: str = MODEL_RESULT_FOLDER,
    tune_hyperparameters: bool = False,
    skip_selection: bool = False,
    compare_versions: bool = True
):
    """
    Eksekusi alur penuh Machine Learning Temperature Maximum (Tmax) Bias Correction:
    1. Base Model Selection & Stacking (MLP) Backward Elimination.
    2. Best Model Evaluation, Metrics Export (Polars), dan Visualisasi Plot Diagnostik.
    3. (Opsional) Version Comparison & Auto-Promotion ke `best_model_tmax`.
    """
    start_time = time.time()
    print("================================================================================")
    print("  S2S PEKALONGAN - TEMPERATURE MAXIMUM (TMAX) BIAS CORRECTION ML PIPELINE       ")
    print("================================================================================")
    print(f"  Dataset Path     : {data_path}")
    preds_str = ", ".join(PREDICTORS)
    tune_str = "AKTIF" if tune_hyperparameters else "NONAKTIF (Default Params)"
    comp_str = "AKTIF (Auto-Promote best_model_tmax)" if compare_versions else "NONAKTIF"
    print(f"  Predictors ({len(PREDICTORS)})   : {preds_str}")
    print(f"  Predictand       : {PREDICTAND}")
    print(f"  Tuning Grid      : {tune_str}")
    print(f"  Compare Versions : {comp_str}")
    print("================================================================================\n")

    # Tahap 1: Seleksi Model Dasar & Backward Elimination Stacking MLP
    if not skip_selection:
        print("\n>>> [TAHAP 1/3] SELEKSI MODEL DASAR & STACKING MLP BACKWARD ELIMINATION <<<")
        selector = TmaxModelSelector(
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
    trainer = TmaxModelFullTrain(
        data_path=data_path,
        model_result_path=output_dir,
        predictors=PREDICTORS,
        target_col=PREDICTAND
    )
    df_eval = trainer.evaluate_and_plot()

    # Tahap 3: Pembandingan versi model
    if compare_versions:
        print("\n>>> [TAHAP 3/3] MEMBANDINGKAN DENGAN PREVIOUS MODELS & AUTO-PROMOTE BEST_MODEL_TMAX <<<")
        comparator = TmaxModelVersionComparator(
            base_models_dir=SCRIPT_DIR,
            data_path=data_path
        )
        comparator.compare_and_promote_best_model()

    elapsed = time.time() - start_time
    print("\n================================================================================")
    print(f"  [✓] PIPELINE TMAX ML SELESAI DENGAN SUKSES DALAM {elapsed:.2f} DETIK!")
    print(f"  Direktori Hasil : {output_dir}")
    print("================================================================================")
    return df_eval


def main():
    parser = argparse.ArgumentParser(
        description="S2S Pekalongan Maximum Temperature Bias Correction Machine Learning Pipeline"
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=DEFAULT_DATA_PATH,
        help="Path ke berkas dataset (pekal_tmax_raw.parquet)"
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
        default=True,
        help="Bandingkan model terbaru dan promosikan sebagai best_model_tmax"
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
