"""
Module: base_model_selection
----------------------------
Modul untuk melakukan pelatihan komparatif, tuning hyperparameter (K-Fold CV),
serta seleksi kombinasi base model terbaik menggunakan strategi Backward Elimination Stacking (MLP)
pada regresi tabular standar (tanpa time series/lag/lead).

Fitur Utama:
1. Ingest dan pembersihan data menggunakan Polars (tanpa normalisasi/scaling).
2. Pembagian data latih/uji acak standar (train_test_split dengan shuffle=True, 80/20).
3. Tuning hyperparameter otomatis dengan GridSearchCV K-Fold CV (5-Fold).
4. Seleksi model ensemble berbasis StackingRegressor dengan MLP sebagai meta-learner (KFold CV).
5. Checkpoint / Recovery mode dari berkas log CSV Polars.
6. Ekspor ringkasan performa model terbaik dan penyimpanan model serialisasi (pickle).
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
        base_models_pool,
        mlp,
        model_master_config,
        kfold_cv,
        load_tabular_data,
        resolve_file_path
    )
except (ImportError, ValueError):
    from model_config import (
        MODEL_RESULT_FOLDER,
        DEFAULT_DATA_PATH,
        PREDICTORS,
        PREDICTAND,
        base_models_pool,
        mlp,
        model_master_config,
        kfold_cv,
        load_tabular_data,
        resolve_file_path
    )



class RHModelSelector:
    """
    Kelas untuk mengelola seleksi base model, tuning parameter, dan evaluasi Stacking MLP
    pada regresi tabular standar koreksi bias kelembapan relatif (RH).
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
        """
        Inisialisasi modul seleksi model dasar.
        """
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
            self.selection_model_path, "rh_correction_all_backward_eval.csv"
        )
        self.best_summary_path = os.path.join(
            self.model_result_path, "rh_correction_best_models_summary.csv"
        )
        self.best_model_pickle_path = os.path.join(
            self.model_result_path, "Ensemble_RH_Correction_Model.pkl"
        )

        self.df_data: Optional[pl.DataFrame] = None
        self.best_regressor = None
        self.best_model_info: Dict[str, Any] = {}
        self.all_evaluation_summary: List[Dict[str, Any]] = []

    def load_data(self) -> pl.DataFrame:
        """
        Memuat dan membersihkan dataset menggunakan Polars:
        - Standarisasi koordinat Longitude & Latitude ke tipe Float64.
        - Memastikan kolom prediktor dan prediktan terkonversi ke Float64.
        - Memfilter baris data yang mengandung nilai Null / NaN pada fitur dan target.

        Returns:
            pl.DataFrame: DataFrame Polars yang telah bersih dan tervalidasi.
        """
        resolved_path = resolve_file_path(self.data_path)
        if not os.path.exists(resolved_path):
            raise FileNotFoundError(f"Dataset tidak ditemukan di path: {self.data_path}")

        print(f"[+] Membaca dataset dari: {resolved_path} menggunakan Polars...")
        raw_df = load_tabular_data(resolved_path)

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

        # Prediktor numerik lainnya
        for col in ["mswx_relhum_pct", "elev", "dist_coast_km", "hillshade"]:
            if col in raw_df.columns:
                exprs.append(pl.col(col).cast(pl.Float64, strict=False))

        # Target
        if self.target_col in raw_df.columns:
            exprs.append(pl.col(self.target_col).cast(pl.Float64, strict=False))

        processed_df = raw_df.with_columns(exprs)

        # Filter baris valid (bebas null pada prediktor dan target)
        null_filter = pl.col(self.target_col).is_not_null()
        for col in self.predictors:
            if col in processed_df.columns:
                null_filter = null_filter & pl.col(col).is_not_null()

        self.df_data = processed_df.filter(null_filter)
        print(f"[✓] Data berhasil dimuat: {len(self.df_data)} baris observasi valid siap latih.")
        return self.df_data

    def tune_models(self, X_train: np.ndarray, y_train: np.ndarray) -> List[Tuple[str, Any]]:
        """
        Menjalankan GridSearchCV dengan 5-Fold KFold Cross Validation untuk mencari hyperparameter
        terbaik pada masing-masing kandidat base model.

        Args:
            X_train (np.ndarray): Matriks fitur data latih.
            y_train (np.ndarray): Vektor target data latih.

        Returns:
            list of tuple: Pool base models dengan parameter optimal.
        """
        print("\n============================================================")
        print("  MEMULAI HYPERPARAMETER TUNING (5-FOLD KFOLD GRID SEARCH)...")
        print("============================================================")

        tuned_pool = []
        for name, (estimator, param_grid) in model_master_config.items():
            print(f"[+] Tuning model: {name.upper()}...")
            try:
                grid = GridSearchCV(
                    estimator=estimator,
                    param_grid=param_grid,
                    cv=kfold_cv,
                    scoring="neg_root_mean_squared_error",
                    n_jobs=2
                )
                grid.fit(X_train, y_train)
                best_est = grid.best_estimator_
                tuned_pool.append((name, best_est))
                print(f"    -> Best Params: {grid.best_params_}")
            except Exception as e:
                print(f"    [!] Gagal tuning {name}: {e}. Menggunakan konfigurasi default.")
                default_mdl = [m for n, m in base_models_pool if n == name]
                if default_mdl:
                    tuned_pool.append((name, default_mdl[0]))

        return tuned_pool

    def run_model_selection(self) -> pl.DataFrame:
        """
        Menjalankan alur seleksi base model lengkap menggunakan strategi Backward Elimination Stacking (MLP):
        1. Memisahkan data latih (80%) dan data uji (20%) secara acak (shuffle=True).
        2. Melakukan evaluasi kombinasi model dasar menggunakan StackingRegressor (MLP, cv=5 KFold).
        3. Memilih kombinasi terbaik berdasarkan Test R2 tertinggi dan Test RMSE terendah.
        4. Menyimpan log evaluasi dan model final (.pkl).

        Returns:
            pl.DataFrame: Ringkasan hasil evaluasi seleksi model terbaik.
        """
        if self.df_data is None:
            self.load_data()

        # Ekstraksi fitur dan target ke NumPy array via Polars
        X_all = self.df_data.select(self.predictors).to_numpy()
        y_all = self.df_data.select(self.target_col).to_numpy().ravel()

        # Pembagian data latih (80%) dan uji (20%) standar dengan pengacakan (shuffle)
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=0.20, random_state=self.random_state, shuffle=True
        )

        print(f"\n[+] Distribusi Data: Train = {len(X_train)} baris | Test = {len(X_test)} baris (80/20 Random Split)")

        # =====================================================================
        # CHECKPOINT / RECOVERY MODE
        # =====================================================================
        if os.path.exists(self.csv_eval_path):
            print(f"\n--> [CHECKPOINT DITEMUKAN] Memulihkan log seleksi dari: {self.csv_eval_path}")
            df_past = pl.read_csv(self.csv_eval_path)
            best_row = (
                df_past.sort(["test_R2", "train_R2"], descending=[True, True])
                .head(1)
                .to_dicts()[0]
            )
            self.best_model_info = best_row

            best_base_names = best_row["base_models"].split("+")
            best_ensemble = best_row["metode_ensemble"]

            current_pool_recovered = [
                (name, clone(mdl))
                for name, mdl in base_models_pool
                if name in best_base_names
            ]

            if best_ensemble == "Stacking":
                self.best_regressor = StackingRegressor(
                    estimators=current_pool_recovered,
                    final_estimator=clone(mlp),
                    cv=kfold_cv,
                    n_jobs=2
                )
            else:
                self.best_regressor = clone(
                    [mdl for name, mdl in base_models_pool if name == best_base_names[0]][0]
                )

            print("[+] Melatih ulang model terbaik pada data latih...")
            self.best_regressor.fit(X_train, y_train)

        else:
            # Tuning hyperparameter jika diaktifkan
            if self.tune_hyperparameters:
                active_pool = self.tune_models(X_train, y_train)
            else:
                active_pool = list(base_models_pool)

            self.all_evaluation_summary = []
            best_r2 = -float("inf")
            best_rmse = float("inf")
            current_pool = list(active_pool)

            print("\n============================================================")
            print("  MEMULAI SELEKSI BACKWARD ELIMINATION (STACKING MLP)...")
            print("============================================================")

            # 1. Evaluasi All Models (Stacking MLP)
            combo_names = "+".join([name for name, _ in current_pool])
            skema_label = f"Ensemble {len(current_pool)} (All Models)"

            stacking_all = StackingRegressor(
                estimators=[(name, clone(mdl)) for name, mdl in current_pool],
                final_estimator=clone(mlp),
                cv=kfold_cv,
                n_jobs=2
            )
            stacking_all.fit(X_train, y_train)

            train_preds = stacking_all.predict(X_train)
            test_preds = stacking_all.predict(X_test)

            train_mae = float(mean_absolute_error(y_train, train_preds))
            train_rmse = float(root_mean_squared_error(y_train, train_preds))
            train_r2 = float(r2_score(y_train, train_preds))
            train_cc = float(pearsonr(y_train, train_preds)[0]) if np.std(train_preds) > 0 and np.std(y_train) > 0 else 0.0

            test_mae = float(mean_absolute_error(y_test, test_preds))
            test_rmse = float(root_mean_squared_error(y_test, test_preds))
            test_r2 = float(r2_score(y_test, test_preds))
            test_cc = float(pearsonr(y_test, test_preds)[0]) if np.std(test_preds) > 0 and np.std(y_test) > 0 else 0.0

            row_result = {
                "skema": skema_label,
                "base_models": combo_names,
                "metode_ensemble": "Stacking",
                "features_selected": ", ".join(self.predictors),
                "train_MAE": train_mae,
                "train_RMSE": train_rmse,
                "train_R2": train_r2,
                "train_CC": train_cc,
                "test_MAE": test_mae,
                "test_RMSE": test_rmse,
                "test_R2": test_r2,
                "test_CC": test_cc,
            }
            self.all_evaluation_summary.append(row_result)
            print(f"  [{skema_label}] {combo_names} | Train R2: {train_r2:.4f} | Test R2: {test_r2:.4f} | Test RMSE: {test_rmse:.4f}")

            if test_r2 > best_r2:
                best_r2 = test_r2
                best_rmse = test_rmse
                self.best_regressor = stacking_all
                self.best_model_info = row_result

            # 2. Iterasi Backward Elimination (r-1 s.d 1)
            while len(current_pool) > 1:
                target_size = len(current_pool) - 1
                skema_label = f"Ensemble {target_size}" if target_size > 1 else "Model Satuan"
                sub_combos = [list(c) for c in itertools.combinations(current_pool, target_size)]
                level_candidates = []

                for combo in sub_combos:
                    combo_names = "+".join([name for name, _ in combo])

                    if target_size == 1:
                        # Model Tunggal (Single Base Model)
                        regressor = clone(combo[0][1])
                        metode_ensemble = "SingleModel"
                    else:
                        # Stacking Regressor dengan MLP
                        regressor = StackingRegressor(
                            estimators=[(name, clone(mdl)) for name, mdl in combo],
                            final_estimator=clone(mlp),
                            cv=kfold_cv,
                            n_jobs=2
                        )
                        metode_ensemble = "Stacking"

                    regressor.fit(X_train, y_train)
                    train_preds = regressor.predict(X_train)
                    test_preds = regressor.predict(X_test)

                    train_mae = float(mean_absolute_error(y_train, train_preds))
                    train_rmse = float(root_mean_squared_error(y_train, train_preds))
                    train_r2 = float(r2_score(y_train, train_preds))
                    train_cc = float(pearsonr(y_train, train_preds)[0]) if np.std(train_preds) > 0 and np.std(y_train) > 0 else 0.0

                    test_mae = float(mean_absolute_error(y_test, test_preds))
                    test_rmse = float(root_mean_squared_error(y_test, test_preds))
                    test_r2 = float(r2_score(y_test, test_preds))
                    test_cc = float(pearsonr(y_test, test_preds)[0]) if np.std(test_preds) > 0 and np.std(y_test) > 0 else 0.0

                    row_eval = {
                        "skema": skema_label,
                        "base_models": combo_names,
                        "metode_ensemble": metode_ensemble,
                        "features_selected": ", ".join(self.predictors),
                        "train_MAE": train_mae,
                        "train_RMSE": train_rmse,
                        "train_R2": train_r2,
                        "train_CC": train_cc,
                        "test_MAE": test_mae,
                        "test_RMSE": test_rmse,
                        "test_R2": test_r2,
                        "test_CC": test_cc,
                    }
                    self.all_evaluation_summary.append(row_eval)

                    level_candidates.append({
                        "pool": combo,
                        "combo_names": combo_names,
                        "test_R2": test_r2,
                        "train_R2": train_r2,
                        "test_RMSE": test_rmse
                    })

                    if test_r2 > best_r2:
                        best_r2 = test_r2
                        best_rmse = test_rmse
                        self.best_regressor = regressor
                        self.best_model_info = row_eval

                # Pilih kandidat terbaik pada level ini untuk iterasi selanjutnya
                best_level = sorted(
                    level_candidates,
                    key=lambda x: (x["test_R2"], x["train_R2"]),
                    reverse=True
                )[0]
                current_pool = best_level["pool"]
                print(f"--> [Level Winner {target_size}]: {best_level['combo_names']} | Test R2: {best_level['test_R2']:.4f} | Test RMSE: {best_level['test_RMSE']:.4f}")
                # Simpan checkpoint sementara setiap level selesai
                pl.DataFrame(self.all_evaluation_summary).write_csv(self.csv_eval_path)

            # Simpan seluruh riwayat evaluasi ke CSV via Polars
            df_all_eval = pl.DataFrame(self.all_evaluation_summary)
            df_all_eval.write_csv(self.csv_eval_path)
            print(f"\n[✓] Seluruh riwayat evaluasi disimpan di: {self.csv_eval_path}")

        # Simpan ringkasan model terbaik ke CSV via Polars
        df_best_summary = pl.DataFrame([self.best_model_info])
        df_best_summary.write_csv(self.best_summary_path)

        # Simpan objek model serialisasi pickle
        with open(self.best_model_pickle_path, "wb") as f:
            pickle.dump(self.best_regressor, f)

        print("\n============================================================")
        print(f"  [BEST MODEL TERPILIH]: {self.best_model_info.get('base_models')} ({self.best_model_info.get('metode_ensemble')})")
        print(f"  Test R2: {float(self.best_model_info.get('test_R2', 0)):.4f} | Test RMSE: {float(self.best_model_info.get('test_RMSE', 0)):.4f} | Test MAE: {float(self.best_model_info.get('test_MAE', 0)):.4f}")
        print(f"  Model Pickle: {self.best_model_pickle_path}")
        print(f"  Summary CSV : {self.best_summary_path}")
        print("============================================================")

        return df_best_summary
