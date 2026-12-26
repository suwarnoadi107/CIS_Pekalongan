"""
Module: best_model_training
---------------------------
Melatih model Machine Learning terbaik untuk Wind Speed Bias Correction,
menerapkan Magnitude Scaling untuk merekonstruksi komponen vektor u dan v,
menghitung galat residual stasiun, serta memprediksi grid resolusi tinggi Pekalongan (2.500 titik).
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
        DEFAULT_PKLG_WIND_CORRECTED_PATH,
        PREDICTORS,
        PREDICTAND,
        COLS_TO_SCALE,
        MIN_WS_MS,
        MAX_WS_MS,
        WindDataTransformer,
        WindPredictorWrapper,
        calculate_wind_metrics,
        resolve_file_path,
        load_tabular_data
    )
    from .magnitude_scaling_engine import MagnitudeScalingEngine
except (ImportError, ValueError):
    from model_config import (
        MODEL_RESULT_FOLDER,
        BEST_MODEL_DIR,
        DEFAULT_DATA_PATH,
        DEFAULT_PEKAL_RESULT_RAW_PATH,
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_WIND_CORRECTED_PATH,
        PREDICTORS,
        PREDICTAND,
        COLS_TO_SCALE,
        MIN_WS_MS,
        MAX_WS_MS,
        WindDataTransformer,
        WindPredictorWrapper,
        calculate_wind_metrics,
        resolve_file_path,
        load_tabular_data
    )
    from magnitude_scaling_engine import MagnitudeScalingEngine


class WindModelFullTrain:
    """Trainer untuk model koreksi kecepatan angin dan Magnitude Scaling rekonstruksi vektor."""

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
            self.model_result_path, "Ensemble_Wind_Correction_Model.pkl"
        )
        self.best_model_pickle = os.path.join(
            BEST_MODEL_DIR, "best_model_wind.pkl"
        )
        self.eval_output_csv = os.path.join(
            self.model_result_path, "WIND_Correction_evaluasi_model.csv"
        )
        self.scaling_engine = MagnitudeScalingEngine()

    def prepare_dataset(self) -> pl.DataFrame:
        """Memuat dataset stasiun, menghitung WS dan fitur temporal harmonik."""
        print(f"[*] Memuat dataset stasiun: {self.data_path}")
        df = load_tabular_data(self.data_path)

        # 1. Hitung AWS WS dan ERA5 WS jika belum ada
        u_aws = df["AWS u (m/s)"].to_numpy() if "AWS u (m/s)" in df.columns else np.zeros(len(df))
        v_aws = df["AWS v (m/s)"].to_numpy() if "AWS v (m/s)" in df.columns else np.zeros(len(df))
        ws_aws = np.sqrt(u_aws**2 + v_aws**2)

        u_era = df["ERA5 u (m/s)"].to_numpy() if "ERA5 u (m/s)" in df.columns else np.zeros(len(df))
        v_era = df["ERA5 v (m/s)"].to_numpy() if "ERA5 v (m/s)" in df.columns else np.zeros(len(df))
        ws_era = np.sqrt(u_era**2 + v_era**2)

        # 2. Hitung sin_doy dan cos_doy
        date_col = df["Date"].cast(pl.Utf8)
        doy_arr = np.array([
            datetime.strptime(str(d)[:10], "%Y-%m-%d").timetuple().tm_yday
            if str(d)[:10] != "None" else 1
            for d in date_col
        ])
        sin_doy = np.sin(2 * np.pi * doy_arr / 365.25)
        cos_doy = np.cos(2 * np.pi * doy_arr / 365.25)

        df = df.with_columns([
            pl.Series("AWS WS (m/s)", ws_aws),
            pl.Series("ERA5 WS (m/s)", ws_era),
            pl.Series("sin_doy", sin_doy),
            pl.Series("cos_doy", cos_doy),
            pl.col("lon").cast(pl.Float64, strict=False),
            pl.col("lat").cast(pl.Float64, strict=False)
        ])

        # Filter baris dengan target yang valid
        df_valid = df.filter(pl.col("AWS WS (m/s)").is_not_null() & ~pl.col("AWS WS (m/s)").is_nan())
        print(f"[✓] Data valid untuk pelatihan: {len(df_valid)} baris stasiun.")
        return df_valid

    def train_and_evaluate(self) -> Dict[str, Any]:
        """Melatih model ensemble koreksi kecepatan angin dan mengevaluasi metrik."""
        df_data = self.prepare_dataset()

        # Split data 80/20
        df_pandas = df_data.to_pandas()
        X = df_pandas[self.predictors]
        y = df_pandas[self.target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state
        )

        transformer = WindDataTransformer(COLS_TO_SCALE)
        X_train_pl = pl.from_pandas(X_train)
        transformer.fit(X_train_pl)

        X_train_trans = transformer.transform(X_train_pl).to_numpy()
        X_test_trans = transformer.transform(pl.from_pandas(X_test)).to_numpy()
        X_all_trans = transformer.transform(pl.from_pandas(X)).to_numpy()

        # Base models for Stacking
        base_models = [
            ("lgb", LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=2, verbose=-1)),
            ("rf", RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=2)),
            ("gb", GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=5, random_state=42))
        ]
        ensemble = StackingRegressor(estimators=base_models, final_estimator=Ridge(alpha=1.0), n_jobs=2)

        print("[*] Melatih Stacking Regressor untuk Koreksi Kecepatan Angin...")
        ensemble.fit(X_train_trans, y_train)

        # Evaluasi
        y_pred_train = np.clip(ensemble.predict(X_train_trans), MIN_WS_MS, MAX_WS_MS)
        y_pred_test = np.clip(ensemble.predict(X_test_trans), MIN_WS_MS, MAX_WS_MS)
        y_pred_all = np.clip(ensemble.predict(X_all_trans), MIN_WS_MS, MAX_WS_MS)

        metrics_train = calculate_wind_metrics(y_train.values, y_pred_train)
        metrics_test = calculate_wind_metrics(y_test.values, y_pred_test)
        metrics_all = calculate_wind_metrics(y.values, y_pred_all)

        print(f"[✓] Evaluasi Model Koreksi Angin:")
        print(f"    - Test RMSE  : {metrics_test['rmse']:.4f} m/s")
        print(f"    - Test MAE   : {metrics_test['mae']:.4f} m/s")
        print(f"    - Test R²    : {metrics_test['r2']:.4f}")
        print(f"    - Test CC    : {metrics_test['pearson_r']:.4f}")

        # Simpan wrapper model
        wrapper = WindPredictorWrapper(
            model=ensemble,
            transformer=transformer,
            predictors=self.predictors,
            min_val=MIN_WS_MS,
            max_val=MAX_WS_MS
        )
        for p in [self.model_pickle_path, self.best_model_pickle]:
            with open(p, "wb") as f:
                pickle.dump(wrapper, f)
            print(f"[✓] Model tersimpan di: {p}")

        # Simpan laporan evaluasi
        eval_df = pl.DataFrame({
            "Dataset": ["Train", "Test", "All"],
            "MAE (m/s)": [metrics_train["mae"], metrics_test["mae"], metrics_all["mae"]],
            "RMSE (m/s)": [metrics_train["rmse"], metrics_test["rmse"], metrics_all["rmse"]],
            "R2": [metrics_train["r2"], metrics_test["r2"], metrics_all["r2"]],
            "Pearson_r": [metrics_train["pearson_r"], metrics_test["pearson_r"], metrics_all["pearson_r"]],
            "MBE (m/s)": [metrics_train["mbe"], metrics_test["mbe"], metrics_all["mbe"]]
        })
        eval_df.write_csv(self.eval_output_csv)
        print(f"[✓] Laporan evaluasi disimpan di: {self.eval_output_csv}")

        # Terapkan ke dataset stasiun & hitung residual
        print("[*] Menghitung residual stasiun dan Magnitude Scaling...")
        df_full = load_tabular_data(self.data_path)
        # Hitung fitur untuk seluruh data
        df_full = self._enrich_features(df_full)
        X_full_pl = df_full.select(self.predictors)
        ws_ml_all = wrapper.predict(X_full_pl)

        # Hitung residual stasiun ws_err
        ws_obs = df_full["AWS WS (m/s)"].to_numpy()
        ws_err = np.where(np.isnan(ws_obs), 0.0, ws_obs - ws_ml_all)

        # Magnitude Scaling pada data stasiun
        u_era = df_full["ERA5 u (m/s)"].to_numpy()
        v_era = df_full["ERA5 v (m/s)"].to_numpy()
        u_ml, v_ml, wd_ml = self.scaling_engine.apply_scaling(u_era, v_era, ws_ml_all)

        df_result = df_full.with_columns([
            pl.Series("ws_ml", ws_ml_all.round(4)),
            pl.Series("ws_err", ws_err.round(4)),
            pl.Series("u10_ml", u_ml.round(4)),
            pl.Series("v10_ml", v_ml.round(4)),
            pl.Series("wd_ml", wd_ml.round(2))
        ])
        out_raw = Path(DEFAULT_PEKAL_RESULT_RAW_PATH)
        out_raw.parent.mkdir(parents=True, exist_ok=True)
        df_result.write_parquet(out_raw)
        print(f"[✓] Hasil prediksi stasiun disimpan di: {out_raw.name}")

        return {"wrapper": wrapper, "metrics": metrics_test}

    def _enrich_features(self, df: pl.DataFrame) -> pl.DataFrame:
        u_aws = df["AWS u (m/s)"].to_numpy() if "AWS u (m/s)" in df.columns else np.zeros(len(df))
        v_aws = df["AWS v (m/s)"].to_numpy() if "AWS v (m/s)" in df.columns else np.zeros(len(df))
        ws_aws = np.sqrt(u_aws**2 + v_aws**2)

        u_era = df["ERA5 u (m/s)"].to_numpy() if "ERA5 u (m/s)" in df.columns else np.zeros(len(df))
        v_era = df["ERA5 v (m/s)"].to_numpy() if "ERA5 v (m/s)" in df.columns else np.zeros(len(df))
        ws_era = np.sqrt(u_era**2 + v_era**2)

        date_col = df["Date"].cast(pl.Utf8)
        doy_arr = np.array([
            datetime.strptime(str(d)[:10], "%Y-%m-%d").timetuple().tm_yday
            if str(d)[:10] != "None" else 1
            for d in date_col
        ])
        sin_doy = np.sin(2 * np.pi * doy_arr / 365.25)
        cos_doy = np.cos(2 * np.pi * doy_arr / 365.25)

        return df.with_columns([
            pl.Series("AWS WS (m/s)", ws_aws),
            pl.Series("ERA5 WS (m/s)", ws_era),
            pl.Series("sin_doy", sin_doy),
            pl.Series("cos_doy", cos_doy),
            pl.col("lon").cast(pl.Float64, strict=False),
            pl.col("lat").cast(pl.Float64, strict=False)
        ])


def run_wind_training():
    trainer = WindModelFullTrain()
    trainer.train_and_evaluate()


if __name__ == "__main__":
    run_wind_training()
