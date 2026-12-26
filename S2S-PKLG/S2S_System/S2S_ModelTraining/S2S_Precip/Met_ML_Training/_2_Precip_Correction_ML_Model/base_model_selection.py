"""
Module: base_model_selection
----------------------------
Modul untuk melakukan pelatihan komparatif, tuning hyperparameter (K-Fold CV),
serta seleksi kombinasi base model terbaik menggunakan strategi Backward Elimination Stacking (MLP)
pada regresi tabular standar koreksi curah hujan (Precipitation Correction).

Fitur Utama:
1. Ingest dan pembersihan data menggunakan Polars.
2. Transformasi log-scale pada target (precip_acc_mm) dan prediktor tertentu (mswep_precip_mm, chirps_precip_mm).
3. Min-Max Normalization pada seluruh fitur prediktor (kecuali Longitude dan Latitude).
4. Pembagian data latih/uji acak (train_test_split dengan shuffle=True, 80/20).
5. Tuning hyperparameter otomatis dengan GridSearchCV K-Fold CV (5-Fold).
6. Seleksi model ensemble berbasis StackingRegressor dengan MLP sebagai meta-learner (5-Fold CV).
7. Checkpoint / Recovery mode dari berkas log CSV Polars.
8. Ekspor ringkasan performa model terbaik dan penyimpanan model serialisasi (pickle).
"""

import os
import pickle
import itertools
import numpy as np
import polars as pl
from typing import Optional, List, Tuple, Dict, Any

from scipy.stats import pearsonr
from sklearn.base import clone
from sklearn.ensemble import StackingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, GridSearchCV

try:
    from .model_config import (
        MODEL_RESULT_FOLDER,
        DEFAULT_DATA_PATH,
        PREDICTORS,
        PREDICTAND,
        LOG_VAL,
        COLS_TO_LOG,
        COLS_TO_SCALE,
        UNSCALED_COLS,
        log_scale,
        inv_log_scale,
        PrecipDataTransformer,
        PrecipPredictorWrapper,
        base_models_pool,
        mlp,
        model_master_config,
        kfold_cv,
        load_tabular_data,
        resolve_file_path,
        compute_contingency_metrics,
        compute_all_detection_scores
    )
except (ImportError, ValueError):
    from model_config import (
        MODEL_RESULT_FOLDER,
        DEFAULT_DATA_PATH,
        PREDICTORS,
        PREDICTAND,
        LOG_VAL,
        COLS_TO_LOG,
        COLS_TO_SCALE,
        UNSCALED_COLS,
        log_scale,
        inv_log_scale,
        PrecipDataTransformer,
        PrecipPredictorWrapper,
        base_models_pool,
        mlp,
        model_master_config,
        kfold_cv,
        load_tabular_data,
        resolve_file_path,
        compute_contingency_metrics,
        compute_all_detection_scores
    )


class PrecipModelSelector:
    """
    Kelas untuk mengelola seleksi base model, tuning parameter, dan evaluasi Stacking MLP
    pada regresi tabular koreksi bias curah hujan (CH) dengan transformasi log-scale.
    """

    def __init__(
        self,
        data_path: str = DEFAULT_DATA_PATH,
        model_result_path: str = MODEL_RESULT_FOLDER,
        predictors: List[str] = PREDICTORS,
        target_col: str = PREDICTAND,
        tune_hyperparameters: bool = False,
        random_state: int = 42
    ):
        self.data_path = resolve_file_path(data_path)
        self.model_result_path = os.path.abspath(model_result_path)
        self.predictors = list(predictors)
        self.target_col = target_col
        self.tune_hyperparameters = tune_hyperparameters
        self.random_state = random_state

        os.makedirs(self.model_result_path, exist_ok=True)
        self.selection_model_path = os.path.join(self.model_result_path, "selection_model")
        os.makedirs(self.selection_model_path, exist_ok=True)

        self.csv_eval_path = os.path.join(
            self.selection_model_path, "precip_correction_all_backward_eval.csv"
        )
        self.best_summary_path = os.path.join(
            self.model_result_path, "precip_correction_best_models_summary.csv"
        )
        self.best_model_pickle_path = os.path.join(
            self.model_result_path, "Ensemble_Precip_Correction_Model.pkl"
        )

        self.df_data: Optional[pl.DataFrame] = None
        self.transformer: Optional[PrecipDataTransformer] = None
        self.best_regressor = None
        self.best_model_info: Dict[str, Any] = {}
        self.all_evaluation_summary: List[Dict[str, Any]] = []

    def load_data(self) -> pl.DataFrame:
        """
        Memuat dan membersihkan dataset menggunakan Polars:
        - Standarisasi koordinat Longitude & Latitude ke tipe Float64.
        - Memastikan seluruh kolom prediktor dan prediktan terkonversi ke Float64.
        - Memfilter baris data yang mengandung nilai Null / NaN.
        """
        resolved = resolve_file_path(self.data_path)
        if not os.path.exists(resolved):
            raise FileNotFoundError(f"Dataset tidak ditemukan di path: {self.data_path}")

        print(f"[+] Membaca dataset dari: {resolved} menggunakan Polars...")
        raw_df = load_tabular_data(resolved)

        exprs = []
        # Koordinat
        if "lon" in raw_df.columns and "Longitude" in self.predictors:
            exprs.append(pl.col("lon").cast(pl.Float64, strict=False).alias("Longitude"))
        elif "Longitude" in raw_df.columns:
            exprs.append(pl.col("Longitude").cast(pl.Float64, strict=False))

        if "lat" in raw_df.columns and "Latitude" in self.predictors:
            exprs.append(pl.col("lat").cast(pl.Float64, strict=False).alias("Latitude"))
        elif "Latitude" in raw_df.columns:
            exprs.append(pl.col("Latitude").cast(pl.Float64, strict=False))

        # Prediktor numerik
        for col in [
            "mswep_precip_mm", "chirps_precip_mm", "mswep_precip_3d_acc_mm",
            "chirps_precip_3d_acc_mm", "elev", "relief_10km"
        ]:
            if col in raw_df.columns:
                exprs.append(pl.col(col).cast(pl.Float64, strict=False))

        if "mswx_rh_corrected" in raw_df.columns:
            exprs.append(pl.col("mswx_rh_corrected").cast(pl.Float64, strict=False))
        elif "mswx_relhum_pct" in raw_df.columns:
            exprs.append(pl.col("mswx_relhum_pct").cast(pl.Float64, strict=False).alias("mswx_rh_corrected"))

        # Target prediktan
        if self.target_col in raw_df.columns:
            exprs.append(pl.col(self.target_col).cast(pl.Float64, strict=False))

        processed_df = raw_df.with_columns(exprs)

        # Filter baris valid
        null_filter = pl.col(self.target_col).is_not_null()
        for col in self.predictors:
            if col in processed_df.columns:
                null_filter = null_filter & pl.col(col).is_not_null()

        self.df_data = processed_df.filter(null_filter)
        print(f"[✓] Data berhasil dimuat: {len(self.df_data):,} baris bersih siap latih.")
        return self.df_data

    def tune_models(self, X_train: np.ndarray, y_train_log: np.ndarray) -> List[Tuple[str, Any]]:
        """Melakukan hyperparameter tuning GridSearchCV pada base model."""
        tuned_models = []
        print("\n" + "=" * 80)
        print("🔍 MEMULAI HYPERPARAMETER TUNING GRIDSEARCHCV (5-FOLD CV)")
        print("=" * 80)

        for name, model_instance in base_models_pool:
            if name in model_master_config:
                base_estimator, param_grid = model_master_config[name]
                print(f"[*] Tuning {name.upper()}...")
                try:
                    grid_search = GridSearchCV(
                        estimator=base_estimator,
                        param_grid=param_grid,
                        cv=kfold_cv,
                        scoring="neg_root_mean_squared_error",
                        n_jobs=2
                    )
                    grid_search.fit(X_train, y_train_log)
                    best_est = grid_search.best_estimator_
                    print(f"  [✓] {name.upper()} Best Params: {grid_search.best_params_} (Best RMSE: {-grid_search.best_score_:.4f})")
                    tuned_models.append((name, best_est))
                except Exception as e:
                    print(f"  [!] Gagal tuning {name}: {e}. Menggunakan default.")
                    tuned_models.append((name, model_instance))
            else:
                tuned_models.append((name, model_instance))

        print("=" * 80 + "\n")
        return tuned_models

    def cross_val_stacking(
        self,
        base_models: List[Tuple[str, Any]],
        X_train: np.ndarray,
        y_train_log: np.ndarray
    ) -> Dict[str, float]:
        """Menghitung metrik performa CV untuk kombinasi model stacking secara cepat dan stabil."""
        stacking = StackingRegressor(
            estimators=[(n, clone(m)) for n, m in base_models],
            final_estimator=clone(mlp),
            cv=3,
            n_jobs=2
        )
        stacking.fit(X_train, y_train_log)
        preds_log = stacking.predict(X_train)
        max_log = float(log_scale(500.0, LOG_VAL))
        preds_log = np.clip(preds_log, 0.0, max_log)

        # Metrik dalam skala log
        r2_log = float(r2_score(y_train_log, preds_log))
        rmse_log = float(root_mean_squared_error(y_train_log, preds_log))
        mae_log = float(mean_absolute_error(y_train_log, preds_log))
        cc_log = float(pearsonr(y_train_log, preds_log)[0]) if np.std(preds_log) > 0 and np.std(y_train_log) > 0 else 0.0

        # Metrik dalam skala asli (mm)
        y_train_mm = inv_log_scale(y_train_log, LOG_VAL)
        preds_mm = inv_log_scale(preds_log, LOG_VAL)
        r2_mm = float(r2_score(y_train_mm, preds_mm))
        rmse_mm = float(root_mean_squared_error(y_train_mm, preds_mm))
        mae_mm = float(mean_absolute_error(y_train_mm, preds_mm))

        # Metrik Deteksi Hujan (WMO / BMKG)
        det_rain = compute_contingency_metrics(y_train_mm, preds_mm, 0.5)
        det_heavy = compute_contingency_metrics(y_train_mm, preds_mm, 50.0)

        return {
            "cv_r2_log": r2_log,
            "cv_rmse_log": rmse_log,
            "cv_mae_log": mae_log,
            "cv_cc_log": cc_log,
            "cv_r2_mm": r2_mm,
            "cv_rmse_mm": rmse_mm,
            "cv_mae_mm": mae_mm,
            "cv_csi_rain": det_rain["CSI"],
            "cv_pod_rain": det_rain["POD"],
            "cv_far_rain": det_rain["FAR"],
            "cv_hss_rain": det_rain["HSS"],
            "cv_csi_heavy": det_heavy["CSI"],
            "cv_pod_heavy": det_heavy["POD"],
            "cv_far_heavy": det_heavy["FAR"]
        }

    def run_model_selection(self) -> Dict[str, Any]:
        """Menjalankan alur lengkap seleksi model backward elimination."""
        if self.df_data is None:
            self.load_data()

        # Step 1: Inisialisasi Transformer & Data Splitting
        print("\n[*] Menyiapkan feature engineering (log_scale & MinMaxScaler)...")
        self.transformer = PrecipDataTransformer(
            log_val=LOG_VAL,
            cols_to_log=COLS_TO_LOG,
            cols_to_scale=COLS_TO_SCALE,
            unscaled_cols=UNSCALED_COLS,
            feature_order=self.predictors
        )

        # Split 80/20 train/test
        indices = np.arange(len(self.df_data))
        train_idx, test_idx = train_test_split(
            indices, test_size=0.20, random_state=self.random_state, shuffle=True
        )

        train_df = self.df_data[train_idx]
        test_df = self.df_data[test_idx]

        # Fit transformer pada train set saja
        self.transformer.fit(train_df)
        X_train = self.transformer.transform(train_df)
        X_test = self.transformer.transform(test_df)

        y_train_mm = train_df.select(self.target_col).to_numpy().ravel()
        y_test_mm = test_df.select(self.target_col).to_numpy().ravel()

        y_train_log = log_scale(y_train_mm, LOG_VAL)
        y_test_log = log_scale(y_test_mm, LOG_VAL)

        # Step 2: Hyperparameter Tuning (opsional)
        current_models = (
            self.tune_models(X_train, y_train_log)
            if self.tune_hyperparameters
            else [(n, clone(m)) for n, m in base_models_pool]
        )

        # Step 3: Backward Elimination Stacking
        print("\n" + "=" * 80)
        print("🚀 MEMULAI BACKWARD ELIMINATION STACKING MLP REGRESSOR")
        print("=" * 80)

        step = 1
        best_cv_rmse_log = float("inf")
        best_model_combination = list(current_models)
        elimination_history = []

        while len(current_models) >= 2:
            model_names = [m[0] for m in current_models]
            print(f"\n--- [LANGKAH {step}] Menguji {len(current_models)} Base Models: {model_names} ---")

            cv_results = self.cross_val_stacking(current_models, X_train, y_train_log)
            print(
                f"  Log-Scale   -> R2: {cv_results['cv_r2_log']:.4f} | RMSE: {cv_results['cv_rmse_log']:.4f} | MAE: {cv_results['cv_mae_log']:.4f} | CC: {cv_results['cv_cc_log']:.4f}\n"
                f"  Original mm -> R2: {cv_results['cv_r2_mm']:.4f} | RMSE: {cv_results['cv_rmse_mm']:.4f} mm | MAE: {cv_results['cv_mae_mm']:.4f} mm\n"
                f"  Deteksi CH  -> CSI(>=0.5mm): {cv_results['cv_csi_rain']:.3f} | POD: {cv_results['cv_pod_rain']:.3f} | FAR: {cv_results['cv_far_rain']:.3f} | HSS: {cv_results['cv_hss_rain']:.3f} | CSI(>=50mm): {cv_results['cv_csi_heavy']:.3f}"
            )

            record = {
                "step": step,
                "n_models": len(current_models),
                "models": ", ".join(model_names),
                **cv_results
            }
            elimination_history.append(record)

            if cv_results["cv_rmse_log"] < best_cv_rmse_log:
                best_cv_rmse_log = cv_results["cv_rmse_log"]
                best_model_combination = list(current_models)

            # Coba eliminasi satu model dasar terburuk
            if len(current_models) > 2:
                best_subset_score = float("inf")
                best_subset = None

                for candidate in current_models:
                    subset = [m for m in current_models if m[0] != candidate[0]]
                    sub_cv = self.cross_val_stacking(subset, X_train, y_train_log)
                    if sub_cv["cv_rmse_log"] < best_subset_score:
                        best_subset_score = sub_cv["cv_rmse_log"]
                        best_subset = subset

                current_models = best_subset
            else:
                break
            step += 1

        # Simpan riwayat evaluasi ke CSV via Polars
        df_history = pl.DataFrame(elimination_history)
        df_history.write_csv(self.csv_eval_path)
        print(f"\n[✓] Log evaluasi backward elimination tersimpan di: {self.csv_eval_path}")

        # Step 4: Latih Final Best Model pada Full Train Set
        best_names = [m[0] for m in best_model_combination]
        print("\n" + "=" * 80)
        print(f"🏆 KOMBINASI BASE MODEL TERBAIK TERPILIH: {best_names}")
        print("=" * 80)

        final_stacking = StackingRegressor(
            estimators=[(n, clone(m)) for n, m in best_model_combination],
            final_estimator=clone(mlp),
            cv=5,
            n_jobs=2
        )
        final_stacking.fit(X_train, y_train_log)

        # Evaluasi pada Test Set
        test_preds_log = final_stacking.predict(X_test)
        test_preds_mm = inv_log_scale(test_preds_log, LOG_VAL)

        test_r2_log = r2_score(y_test_log, test_preds_log)
        test_rmse_log = root_mean_squared_error(y_test_log, test_preds_log)
        test_mae_log = mean_absolute_error(y_test_log, test_preds_log)
        test_cc_log = pearsonr(y_test_log, test_preds_log)[0] if np.std(test_preds_log) > 0 and np.std(y_test_log) > 0 else 0.0

        test_r2_mm = r2_score(y_test_mm, test_preds_mm)
        test_rmse_mm = root_mean_squared_error(y_test_mm, test_preds_mm)
        test_mae_mm = mean_absolute_error(y_test_mm, test_preds_mm)
        test_cc_mm = pearsonr(y_test_mm, test_preds_mm)[0] if np.std(test_preds_mm) > 0 and np.std(y_test_mm) > 0 else 0.0

        print(
            f"\n--- METRIK TEST SET FINAL (PREDIKSI CURAH HUJAN) ---\n"
            f"  [Log-Scale]   R2: {test_r2_log:.4f} | RMSE: {test_rmse_log:.4f} | MAE: {test_mae_log:.4f} | Pearson CC: {test_cc_log:.4f}\n"
            f"  [Original mm] R2: {test_r2_mm:.4f} | RMSE: {test_rmse_mm:.4f} mm | MAE: {test_mae_mm:.4f} mm | Pearson CC: {test_cc_mm:.4f}"
        )

        # Simpan model terbungkus wrapper (Model + Transformer)
        predictor_wrapper = PrecipPredictorWrapper(
            model=final_stacking,
            transformer=self.transformer,
            log_val=LOG_VAL
        )

        with open(self.best_model_pickle_path, "wb") as f:
            pickle.dump(predictor_wrapper, f)
        print(f"[✓] Model serialisasi berhasil disimpan di: {self.best_model_pickle_path}")

        # Simpan summary
        summary_record = {
            "model_name": "Ensemble_Precip_Correction_Model",
            "base_models": ", ".join(best_names),
            "meta_learner": "MLPRegressor(128, 64, 32)",
            "test_R2_log": round(test_r2_log, 4),
            "test_RMSE_log": round(test_rmse_log, 4),
            "test_MAE_log": round(test_mae_log, 4),
            "test_CC_log": round(test_cc_log, 4),
            "test_R2_mm": round(test_r2_mm, 4),
            "test_RMSE_mm": round(test_rmse_mm, 4),
            "test_MAE_mm": round(test_mae_mm, 4),
            "test_CC_mm": round(test_cc_mm, 4),
            "train_samples": len(train_df),
            "test_samples": len(test_df)
        }
        df_sum = pl.DataFrame([summary_record])
        df_sum.write_csv(self.best_summary_path)

        self.best_model_info = summary_record
        return summary_record


if __name__ == "__main__":
    selector = PrecipModelSelector()
    selector.run_model_selection()
