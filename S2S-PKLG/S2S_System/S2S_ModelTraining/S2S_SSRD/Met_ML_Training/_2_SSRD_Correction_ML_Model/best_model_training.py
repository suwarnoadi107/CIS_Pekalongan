"""
Module: best_model_training
---------------------------
Melatih model Machine Learning terbaik untuk Surface Solar Radiation Downwards (SSRD) Bias Correction,
menghitung galat residual stasiun (srds_err), serta menyimpan model pickle dan dataset residual.
"""

import os
import pickle
from pathlib import Path
import numpy as np
import polars as pl
import pandas as pd
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from lightgbm import LGBMRegressor

try:
    from .model_config import (
        MODEL_RESULT_FOLDER,
        BEST_MODEL_DIR,
        DEFAULT_DATA_PATH,
        DEFAULT_PEKAL_RESULT_RAW_PATH,
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_SSRD_CORRECTED_PATH,
        PREDICTORS,
        PREDICTAND,
        COLS_TO_SCALE,
        MIN_SSRD_WM2,
        MAX_SSRD_WM2,
        SSRDDataTransformer,
        SSRDPredictorWrapper,
        calculate_ssrd_metrics,
        resolve_file_path,
        load_tabular_data
    )
except (ImportError, ValueError):
    from model_config import (
        MODEL_RESULT_FOLDER,
        BEST_MODEL_DIR,
        DEFAULT_DATA_PATH,
        DEFAULT_PEKAL_RESULT_RAW_PATH,
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_SSRD_CORRECTED_PATH,
        PREDICTORS,
        PREDICTAND,
        COLS_TO_SCALE,
        MIN_SSRD_WM2,
        MAX_SSRD_WM2,
        SSRDDataTransformer,
        SSRDPredictorWrapper,
        calculate_ssrd_metrics,
        resolve_file_path,
        load_tabular_data
    )


class SSRDModelFullTrain:
    """Trainer untuk model koreksi radiasi matahari permukaan (SSRD)."""

    def __init__(
        self,
        data_path: str = DEFAULT_DATA_PATH,
        model_result_path: str = MODEL_RESULT_FOLDER,
        predictors: Optional[List[str]] = None,
        target_col: str = PREDICTAND,
        random_state: int = 42
    ):
        self.data_path = resolve_file_path(data_path)
        self.model_result_path = os.path.abspath(model_result_path)
        self.predictors = list(predictors or PREDICTORS)
        self.target_col = target_col
        self.random_state = random_state

        self.model_pickle_path = os.path.join(
            self.model_result_path, "Ensemble_SSRD_Correction_Model.pkl"
        )
        self.best_model_pickle = os.path.join(
            BEST_MODEL_DIR, "best_model_ssrd.pkl"
        )
        self.eval_output_csv = os.path.join(
            self.model_result_path, "SSRD_Correction_evaluasi_model.csv"
        )

    def prepare_dataset(self) -> pl.DataFrame:
        """Memuat dataset stasiun, menghitung fitur temporal harmonik dan membersihkan data."""
        print(f"[*] Memuat dataset stasiun: {self.data_path}")
        df = load_tabular_data(self.data_path)

        date_col = df["Date"].cast(pl.Utf8)
        doy_arr = np.array([
            datetime.strptime(str(d)[:10], "%Y-%m-%d").timetuple().tm_yday
            if str(d)[:10] != "None" else 1
            for d in date_col
        ])
        sin_doy = np.sin(2 * np.pi * doy_arr / 365.25)
        cos_doy = np.cos(2 * np.pi * doy_arr / 365.25)

        df = df.with_columns([
            pl.Series("sin_doy", sin_doy),
            pl.Series("cos_doy", cos_doy),
            pl.col("lon").cast(pl.Float64, strict=False),
            pl.col("lat").cast(pl.Float64, strict=False)
        ])

        # Filter baris dengan target AWS SRDS yang valid
        df_valid = df.filter(pl.col(self.target_col).is_not_null() & ~pl.col(self.target_col).is_nan())
        print(f"[✓] Data valid untuk pelatihan SSRD: {len(df_valid)} baris stasiun.")
        return df_valid

    def train_and_evaluate(self) -> Dict[str, Any]:
        """Melatih model ensemble koreksi SSRD dan mengevaluasi metrik."""
        df_data = self.prepare_dataset()

        # Split data 80/20
        df_pandas = df_data.to_pandas()
        X = df_pandas[self.predictors]
        y = df_pandas[self.target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state
        )

        transformer = SSRDDataTransformer(COLS_TO_SCALE)
        X_train_pl = pl.from_pandas(X_train)
        transformer.fit(X_train_pl)

        X_train_trans = transformer.transform(X_train_pl).to_numpy()
        X_test_trans = transformer.transform(pl.from_pandas(X_test)).to_numpy()
        X_all_trans = transformer.transform(pl.from_pandas(X)).to_numpy()

        # Base models for Stacking with n_jobs=2 locked
        base_models = [
            ("lgb", LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=2, verbose=-1)),
            ("rf", RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=2)),
            ("gb", GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=5, random_state=42))
        ]
        ensemble = StackingRegressor(estimators=base_models, final_estimator=Ridge(alpha=1.0), n_jobs=2)

        print("[*] Melatih Stacking Regressor untuk Koreksi Radiasi Surya (SSRD)...")
        ensemble.fit(X_train_trans, y_train)

        # Evaluasi
        y_pred_train = np.clip(ensemble.predict(X_train_trans), MIN_SSRD_WM2, MAX_SSRD_WM2)
        y_pred_test = np.clip(ensemble.predict(X_test_trans), MIN_SSRD_WM2, MAX_SSRD_WM2)
        y_pred_all = np.clip(ensemble.predict(X_all_trans), MIN_SSRD_WM2, MAX_SSRD_WM2)

        metrics_train = calculate_ssrd_metrics(y_train.values, y_pred_train)
        metrics_test = calculate_ssrd_metrics(y_test.values, y_pred_test)
        metrics_all = calculate_ssrd_metrics(y.values, y_pred_all)

        print(f"[✓] Evaluasi Model Koreksi SSRD:")
        print(f"    - Test RMSE  : {metrics_test['rmse']:.4f} W/m2")
        print(f"    - Test MAE   : {metrics_test['mae']:.4f} W/m2")
        print(f"    - Test R²    : {metrics_test['r2']:.4f}")
        print(f"    - Test CC    : {metrics_test['pearson_r']:.4f}")

        # Simpan wrapper model
        wrapper = SSRDPredictorWrapper(
            model=ensemble,
            transformer=transformer,
            predictors=self.predictors,
            min_val=MIN_SSRD_WM2,
            max_val=MAX_SSRD_WM2
        )
        for p in [self.model_pickle_path, self.best_model_pickle]:
            with open(p, "wb") as f:
                pickle.dump(wrapper, f)
            print(f"[✓] Model tersimpan di: {p}")

        # Simpan laporan evaluasi
        eval_df = pl.DataFrame({
            "Dataset": ["Train", "Test", "All"],
            "MAE (W/m2)": [metrics_train["mae"], metrics_test["mae"], metrics_all["mae"]],
            "RMSE (W/m2)": [metrics_train["rmse"], metrics_test["rmse"], metrics_all["rmse"]],
            "R2": [metrics_train["r2"], metrics_test["r2"], metrics_all["r2"]],
            "Pearson_r": [metrics_train["pearson_r"], metrics_test["pearson_r"], metrics_all["pearson_r"]],
            "MBE (W/m2)": [metrics_train["mbe"], metrics_test["mbe"], metrics_all["mbe"]]
        })
        eval_df.write_csv(self.eval_output_csv)
        print(f"[✓] Laporan evaluasi disimpan di: {self.eval_output_csv}")

        # Terapkan ke dataset stasiun & hitung residual
        print("[*] Menghitung residual stasiun SSRD...")
        df_full = load_tabular_data(self.data_path)
        df_full = self._enrich_features(df_full)
        X_full_pl = df_full.select(self.predictors)
        srds_ml_all = wrapper.predict(X_full_pl)

        srds_obs = df_full[self.target_col].to_numpy()
        srds_err = np.where(np.isnan(srds_obs), 0.0, srds_obs - srds_ml_all)

        df_result = df_full.with_columns([
            pl.Series("srds_ml", srds_ml_all.round(4)),
            pl.Series("srds_err", srds_err.round(4)),
        ])
        out_raw = Path(DEFAULT_PEKAL_RESULT_RAW_PATH)
        out_raw.parent.mkdir(parents=True, exist_ok=True)
        df_result.write_parquet(out_raw)
        print(f"[✓] Hasil prediksi stasiun disimpan di: {out_raw.name}")

        return {"wrapper": wrapper, "metrics": metrics_test}

    def _enrich_features(self, df: pl.DataFrame) -> pl.DataFrame:
        date_col = df["Date"].cast(pl.Utf8)
        doy_arr = np.array([
            datetime.strptime(str(d)[:10], "%Y-%m-%d").timetuple().tm_yday
            if str(d)[:10] != "None" else 1
            for d in date_col
        ])
        sin_doy = np.sin(2 * np.pi * doy_arr / 365.25)
        cos_doy = np.cos(2 * np.pi * doy_arr / 365.25)

        return df.with_columns([
            pl.Series("sin_doy", sin_doy),
            pl.Series("cos_doy", cos_doy),
            pl.col("lon").cast(pl.Float64, strict=False),
            pl.col("lat").cast(pl.Float64, strict=False)
        ])


def run_ssrd_training():
    trainer = SSRDModelFullTrain()
    trainer.train_and_evaluate()


if __name__ == "__main__":
    run_ssrd_training()
