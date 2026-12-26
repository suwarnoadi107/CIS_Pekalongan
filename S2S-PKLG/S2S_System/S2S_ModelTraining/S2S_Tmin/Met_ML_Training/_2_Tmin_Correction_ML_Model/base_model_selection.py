"""
Module: base_model_selection
----------------------------
Modul untuk melakukan pelatihan komparatif, tuning hyperparameter (5-Fold CV),
serta seleksi kombinasi base model terbaik menggunakan strategi Backward Elimination Stacking (MLP)
pada regresi tabular koreksi bias suhu rata-rata (Tavg Bias Correction).

Fitur Utama:
1. Ingest dan pembersihan data menggunakan Polars.
2. Penanganan fitur kontinu tanpa log-scale.
3. Min-Max Normalization pada fitur prediktor (kecuali Longitude dan Latitude).
4. Pembagian data latih/uji acak (train_test_split dengan shuffle=True, 80/20).
5. Tuning hyperparameter otomatis dengan GridSearchCV 5-Fold CV.
6. Seleksi model ensemble berbasis StackingRegressor dengan MLP/Ridge sebagai meta-learner.
7. Ekspor ringkasan performa model terbaik dan penyimpanan model serialisasi (pickle).
"""

import os
import json
import pickle
import itertools
from datetime import datetime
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
        COLS_TO_SCALE,
        UNSCALED_COLS,
        TavgDataTransformer,
        TavgPredictorWrapper,
        base_models_pool,
        mlp,
        model_master_config,
        kfold_cv,
        load_tabular_data,
        resolve_file_path,
        calculate_tavg_metrics,
        MIN_TEMP_C,
        MAX_TEMP_C
    )
except (ImportError, ValueError):
    from model_config import (
        MODEL_RESULT_FOLDER,
        DEFAULT_DATA_PATH,
        PREDICTORS,
        PREDICTAND,
        COLS_TO_SCALE,
        UNSCALED_COLS,
        TavgDataTransformer,
        TavgPredictorWrapper,
        base_models_pool,
        mlp,
        model_master_config,
        kfold_cv,
        load_tabular_data,
        resolve_file_path,
        calculate_tavg_metrics,
        MIN_TEMP_C,
        MAX_TEMP_C
    )


class TavgModelSelector:
    """
    Kelas untuk mengelola seleksi base model, tuning parameter, dan evaluasi Stacking MLP
    pada regresi tabular koreksi bias suhu rata-rata (Tavg).
    """

    def __init__(
        self,
        data_path: str = DEFAULT_DATA_PATH,
        model_result_path: str = MODEL_RESULT_FOLDER,
        predictors: Optional[List[str]] = None,
        target_col: str = PREDICTAND,
        tune_hyperparameters: bool = False,
        random_state: int = 42
    ):
        self.data_path = resolve_file_path(data_path)
        self.model_result_path = os.path.abspath(model_result_path)
        self.predictors = list(predictors or PREDICTORS)
        self.target_col = target_col
        self.tune_hyperparameters = tune_hyperparameters
        self.random_state = random_state

        os.makedirs(self.model_result_path, exist_ok=True)

        self.summary_json_path = os.path.join(
            self.model_result_path, "tmin_selected_ensemble_summary.json"
        )
        self.comparison_csv_path = os.path.join(
            self.model_result_path, "tmin_base_model_comparison.csv"
        )
        self.model_pickle_path = os.path.join(
            self.model_result_path, "Ensemble_Tmin_Correction_Model.pkl"
        )

        self.df_data: Optional[pl.DataFrame] = None
        self.X_train_df: Optional[pl.DataFrame] = None
        self.X_test_df: Optional[pl.DataFrame] = None
        self.y_train: Optional[np.ndarray] = None
        self.y_test: Optional[np.ndarray] = None

        self.transformer = TavgDataTransformer(
            predictors=self.predictors,
            cols_to_scale=COLS_TO_SCALE,
            unscaled_cols=UNSCALED_COLS
        )
        self.X_train_scaled: Optional[np.ndarray] = None
        self.X_test_scaled: Optional[np.ndarray] = None

        self.base_models_dict: Dict[str, Any] = {}
        self.tuned_models: Dict[str, Any] = {}
        self.best_ensemble_model: Optional[Any] = None
        self.best_model_names: List[str] = []

    def load_data(self) -> pl.DataFrame:
        """Memuat data latih dengan Polars dan memetakan nama kolom standar."""
        resolved = resolve_file_path(self.data_path)
        print(f"[*] Memuat dataset Tavg dari: {resolved}")
        raw_df = load_tabular_data(resolved)

        # Standarisasi kolom target
        t_col = None
        for cand in ["temp_c_min", "AWS Tmin", "temp_min_c", self.target_col, "AWS Tavg", "temp_c", "AWS_Tavg", "temp"]:
            if cand in raw_df.columns:
                t_col = cand
                break
        if t_col is None:
            raise KeyError(f"Kolom target {self.target_col} tidak ditemukan dalam {raw_df.columns}")

        # Standarisasi prediktor
        exprs = []
        for p in self.predictors:
            if p in raw_df.columns:
                exprs.append(pl.col(p).cast(pl.Float64, strict=False))
            elif p == "mswx_tmin" and "MSWX Tmin" in raw_df.columns:
                exprs.append(pl.col("MSWX Tmin").cast(pl.Float64, strict=False).alias("mswx_tmin"))
            elif p == "mswx_tmin" and "mswx_tavg" in raw_df.columns:
                exprs.append(pl.col("mswx_tavg").cast(pl.Float64, strict=False).alias("mswx_tmin"))
            elif p == "mswx_tavg" and "MSWX Tavg" in raw_df.columns:
                exprs.append(pl.col("MSWX Tavg").cast(pl.Float64, strict=False).alias("mswx_tavg"))
            elif p == "mswx_relhum_pct" and "mswx_rh_corrected" in raw_df.columns:
                exprs.append(pl.col("mswx_rh_corrected").cast(pl.Float64, strict=False).alias("mswx_relhum_pct"))
            elif p == "mswx_relhum_pct" and "MSWX RH" in raw_df.columns:
                exprs.append(pl.col("MSWX RH").cast(pl.Float64, strict=False).alias("mswx_relhum_pct"))
            elif p in ["Longitude", "lon"]:
                if "lon" in raw_df.columns:
                    exprs.append(pl.col("lon").cast(pl.Float64, strict=False).alias("Longitude"))
                else:
                    exprs.append(pl.col("Longitude").cast(pl.Float64, strict=False))
            elif p in ["Latitude", "lat"]:
                if "lat" in raw_df.columns:
                    exprs.append(pl.col("lat").cast(pl.Float64, strict=False).alias("Latitude"))
                else:
                    exprs.append(pl.col("Latitude").cast(pl.Float64, strict=False))
            else:
                exprs.append(pl.lit(0.0, dtype=pl.Float64).alias(p))

        exprs.append(pl.col(t_col).cast(pl.Float64, strict=False).alias(self.target_col))

        # ID dan Date jika ada
        if "ID" in raw_df.columns:
            exprs.append(pl.col("ID").cast(pl.Utf8))
        if "date" in raw_df.columns:
            exprs.append(pl.col("date").cast(pl.Utf8))
        elif "Date" in raw_df.columns:
            exprs.append(pl.col("Date").cast(pl.Utf8).alias("date"))

        primary_covar = "era5_tmin" if "era5_tmin" in raw_df.columns else ("mswx_tmin" if "mswx_tmin" in raw_df.columns else self.predictors[0])
        clean_df = raw_df.select(exprs).filter(
            pl.col(self.target_col).is_not_null() &
            pl.col(primary_covar).is_not_null() &
            (pl.col(self.target_col) >= MIN_TEMP_C) &
            (pl.col(self.target_col) <= MAX_TEMP_C)
        )

        print(f"[✓] Berhasil memuat {len(clean_df)} baris valid untuk pemodelan Tmin.")
        self.df_data = clean_df
        return clean_df

    def split_and_scale(self):
        """Bagi dataset 80/20 train/test lalu terapkan TavgDataTransformer."""
        if self.df_data is None:
            self.load_data()

        X_df = self.df_data.select(self.predictors)
        y_arr = self.df_data[self.target_col].to_numpy()

        indices = np.arange(len(self.df_data))
        train_idx, test_idx = train_test_split(
            indices, test_size=0.20, random_state=self.random_state, shuffle=True
        )

        self.X_train_df = X_df[train_idx]
        self.X_test_df = X_df[test_idx]
        self.y_train = y_arr[train_idx]
        self.y_test = y_arr[test_idx]

        print(f"[*] Train set: {len(self.X_train_df)} baris | Test set: {len(self.X_test_df)} baris (80/20 split)")

        self.transformer.fit(self.X_train_df)
        self.X_train_scaled = self.transformer.transform(self.X_train_df)
        self.X_test_scaled = self.transformer.transform(self.X_test_df)
        print(f"[✓] Normalisasi MinMaxScaler selesai pada fitur numerik: {COLS_TO_SCALE}")

    def tune_base_models(self):
        """Tuning hyperparameter model dasar jika diaktifkan, atau gunakan parameter default."""
        self.base_models_dict = dict(base_models_pool)

        if not self.tune_hyperparameters:
            print("[*] Menggunakan hyperparameter default untuk semua model dasar (Tuning: NONAKTIF).")
            self.tuned_models = {name: clone(model) for name, model in self.base_models_dict.items()}
            return

        print("[*] Menjalankan GridSearchCV 5-Fold CV hyperparameter tuning...")
        for name, (base_est, param_grid) in model_master_config.items():
            if not param_grid:
                self.tuned_models[name] = clone(base_est)
                continue

            print(f"  [-] Tuning model {name} dengan grid {param_grid}...")
            grid_search = GridSearchCV(
                estimator=base_est,
                param_grid=param_grid,
                cv=kfold_cv,
                scoring="neg_root_mean_squared_error",
                n_jobs=2
            )
            grid_search.fit(self.X_train_scaled, self.y_train)
            best_est = grid_search.best_estimator_
            self.tuned_models[name] = best_est
            print(f"    [✓] Best {name} params: {grid_search.best_params_} (Best RMSE: {-grid_search.best_score_:.4f}°C)")

    def evaluate_base_models(self) -> pl.DataFrame:
        """Latih dan evaluasi seluruh model dasar pada test set."""
        print("\n" + "=" * 75)
        print("📊 EVALUASI MODEL REGRESI DASAR PADA TEST SET (TAVG °C)")
        print("=" * 75)

        records = []
        for name, model in self.tuned_models.items():
            m = clone(model)
            m.fit(self.X_train_scaled, self.y_train)
            pred = np.clip(m.predict(self.X_test_scaled), MIN_TEMP_C, MAX_TEMP_C)
            metrics = calculate_tavg_metrics(self.y_test, pred)

            records.append({
                "model_name": name,
                "algorithm": model.__class__.__name__,
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
                "pearson_r": metrics["pearson_r"],
                "mbe": metrics["mbe"]
            })
            print(f"  [✓] Model {name:6s} ({model.__class__.__name__:25s}) | MAE: {metrics["mae"]:6.4f}°C | RMSE: {metrics["rmse"]:6.4f}°C | R2: {metrics["r2"]:6.4f} | CC: {metrics["pearson_r"]:6.4f}")

        # Baseline Raw Reanalysis Tmin evaluasi
        primary_col = "era5_tmin" if "era5_tmin" in self.X_test_df.columns else ("mswx_tmin" if "mswx_tmin" in self.X_test_df.columns else ("mswx_tavg" if "mswx_tavg" in self.X_test_df.columns else self.predictors[0]))
        mswx_test = self.X_test_df[primary_col].to_numpy()
        base_metrics = calculate_tavg_metrics(self.y_test, mswx_test)
        records.append({
            "model_name": f"BASELINE_{primary_col.upper()}",
            "algorithm": f"Reanalysis Raw {primary_col}",
            "mae": base_metrics["mae"],
            "rmse": base_metrics["rmse"],
            "r2": base_metrics["r2"],
            "pearson_r": base_metrics["pearson_r"],
            "mbe": base_metrics["mbe"]
        })
        print(f"  [*] BASELINE   (Reanalysis Raw {primary_col}) | MAE: {base_metrics['mae']:6.4f}°C | RMSE: {base_metrics['rmse']:6.4f}°C | R2: {base_metrics['r2']:6.4f} | CC: {base_metrics['pearson_r']:6.4f}")

        df_comp = pl.DataFrame(records).sort("rmse")
        df_comp.write_csv(self.comparison_csv_path)
        print(f"[✓] Laporan evaluasi model dasar tersimpan di: {self.comparison_csv_path}")
        return df_comp

    def select_best_stacking_ensemble(self):
        """
        Seleksi subset model dasar terbaik menggunakan Backward Elimination Stacking
        dengan MLPRegressor sebagai meta-learner (5-Fold CV).
        """
        print("\n" + "=" * 75)
        print("🔗 BACKWARD ELIMINATION STACKING REGRESSOR (META-LEARNER: MLP)")
        print("=" * 75)

        # Urutkan model kandidat dari performa terbaik
        current_models = [k for k in self.tuned_models.keys() if k in ["rf", "gb", "xgb", "lgb", "lgbm", "cat", "bag", "ridge"]]
        # deduplicate
        seen = set()
        current_models = [x for x in current_models if not (x in seen or seen.add(x))]

        # Buat validation holdout subset (20% dari train) khusus untuk evaluasi backward elimination yang cepat
        X_sub_tr, X_sub_val, y_sub_tr, y_sub_val = train_test_split(
            self.X_train_scaled, self.y_train, test_size=0.20, random_state=self.random_state
        )

        def _evaluate_ensemble(model_keys: List[str]) -> float:
            estimators = [(k, clone(self.tuned_models[k])) for k in model_keys]
            ensemble = StackingRegressor(
                estimators=estimators,
                final_estimator=clone(mlp),
                cv=3,
                n_jobs=2
            )
            ensemble.fit(X_sub_tr, y_sub_tr)
            p_val = np.clip(ensemble.predict(X_sub_val), MIN_TEMP_C, MAX_TEMP_C)
            return float(root_mean_squared_error(y_sub_val, p_val))

        best_score = _evaluate_ensemble(current_models)
        print(f"[*] Initial Ensemble ({len(current_models)} models: {current_models}) -> Validation RMSE: {best_score:.4f}°C")

        # Backward elimination loop
        improved = True
        while improved and len(current_models) > 2:
            improved = False
            best_candidate = None
            best_candidate_score = best_score

            for k in current_models:
                candidate = [m for m in current_models if m != k]
                cand_score = _evaluate_ensemble(candidate)
                if cand_score < best_candidate_score:
                    best_candidate_score = cand_score
                    best_candidate = candidate

            if best_candidate is not None and best_candidate_score < (best_score - 1e-4):
                best_score = best_candidate_score
                current_models = best_candidate
                improved = True
                print(f"  [+] Removed 1 model -> Remaining ({len(current_models)}: {current_models}) -> CV RMSE: {best_score:.4f}°C")
            else:
                print(f"  [✓] Tidak ada eliminasi lebih lanjut yang meningkatkan CV RMSE. Konvergensi tercapai.")

        self.best_model_names = current_models
        print(f"\n[🏆] Model Ensemble Terpilih ({len(self.best_model_names)} models): {self.best_model_names} (CV RMSE: {best_score:.4f}°C)")

        # Latih model ensemble final pada seluruh training set
        estimators = [(k, clone(self.tuned_models[k])) for k in self.best_model_names]
        final_ensemble = StackingRegressor(
            estimators=estimators,
            final_estimator=clone(mlp),
            cv=5,
            n_jobs=2
        )
        final_ensemble.fit(self.X_train_scaled, self.y_train)

        # Evaluasi akhir pada test set
        pred_test = np.clip(final_ensemble.predict(self.X_test_scaled), MIN_TEMP_C, MAX_TEMP_C)
        final_metrics = calculate_tavg_metrics(self.y_test, pred_test)
        print(f"[✓] Test Evaluation Final Ensemble: MAE: {final_metrics["mae"]}°C | RMSE: {final_metrics["rmse"]}°C | R2: {final_metrics["r2"]} | CC: {final_metrics["pearson_r"]}")

        # Bungkus ke TavgPredictorWrapper
        wrapper = TavgPredictorWrapper(
            model=final_ensemble,
            transformer=self.transformer,
            predictors=self.predictors,
            min_temp=MIN_TEMP_C,
            max_temp=MAX_TEMP_C
        )
        self.best_ensemble_model = wrapper

        # Simpan serialisasi model pickle
        with open(self.model_pickle_path, "wb") as f:
            pickle.dump(wrapper, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[✓] Model Wrapper pickle tersimpan di: {self.model_pickle_path}")

        # Simpan ringkasan ke JSON
        summary = {
            "model_type": "StackingRegressor",
            "meta_learner": "MLPRegressor",
            "selected_base_models": self.best_model_names,
            "predictors": self.predictors,
            "target": self.target_col,
            "test_metrics": final_metrics,
            "cv_rmse": round(best_score, 4),
            "date_created": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        with open(self.summary_json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[✓] Ringkasan konfigurasi model tersimpan di: {self.summary_json_path}")

        return wrapper

    def run_model_selection(self) -> TavgPredictorWrapper:
        """Eksekusi keseluruhan alur seleksi model dasar dan ensemble."""
        self.load_data()
        self.split_and_scale()
        self.tune_base_models()
        self.evaluate_base_models()
        wrapper = self.select_best_stacking_ensemble()
        return wrapper


# Aliases
TminModelSelector = TavgModelSelector

if __name__ == "__main__":
    selector = TminModelSelector()
    selector.run_model_selection()
