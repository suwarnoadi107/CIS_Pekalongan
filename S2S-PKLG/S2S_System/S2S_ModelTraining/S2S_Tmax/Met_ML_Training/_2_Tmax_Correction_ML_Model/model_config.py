"""
Module: model_config
--------------------
Konfigurasi utama untuk eksperimen Machine Learning Koreksi Suhu Rata-rata (Tavg Bias Correction),
pencarian hyperparameter (K-Fold CV), metode ensemble Stacking (MLP),
serta definisi fitur prediktor, prediktan, dan MinMaxScaler.

Spesifikasi:
- Regresi tabular standar (non-time series, tanpa lag/lead).
- Prediktor : mswx_tavg, mswx_relhum_pct, Longitude, Latitude, elev, relief_10km, dist_coast_km, hillshade.
- Prediktan  : temp_c (Suhu Rata-rata 2m Harian dalam °C).
- Tanpa transformasi log-scale (variabel suhu adalah kontinu dan mendekati Gaussian).
- Min-Max Normalization pada fitur numerik terpilih:
  mswx_tavg, mswx_relhum_pct, elev, relief_10km, dist_coast_km, hillshade.
  (Longitude dan Latitude dibiarkan unscaled).
- Ensemble   : StackingRegressor dengan meta-learner MLPRegressor / Ridge.
- Validasi   : K-Fold Cross Validation (5-Fold, shuffle=True).
- Metrik     : MAE, RMSE, R2, Pearson r, MBE.
- Operasi data menggunakan Polars.
"""

import os
import json
import pickle
import itertools
from pathlib import Path
from typing import Union, Optional, List, Dict, Any, Tuple
import numpy as np
import polars as pl
from datetime import datetime
from scipy.stats import pearsonr
from sklearn.base import clone, BaseEstimator, TransformerMixin
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    BaggingRegressor,
    AdaBoostRegressor,
    StackingRegressor
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split, GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler

import lightgbm as lgb
from lightgbm import LGBMRegressor

import xgboost as xgb
from xgboost import XGBRegressor

from catboost import CatBoostRegressor

import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", category=UserWarning)

# Direktori lokasi file skrip ini berada
file_dir = os.path.dirname(os.path.abspath(__file__))

# Muat variabel environment jika ada
env_file = os.path.abspath(os.path.join(file_dir, "..", "..", ".env"))
if os.path.exists(env_file):
    try:
        from dotenv import load_dotenv
        load_dotenv(env_file)
    except Exception:
        pass

# Folder penampung hasil pelatihan model
hari_ini = datetime.now()
format_tanggal = hari_ini.strftime("%Y%m")
MODEL_RESULT_FOLDER_ = f"TMAX_MODEL_{format_tanggal}"
MODEL_RESULT_FOLDER = os.path.join(file_dir, MODEL_RESULT_FOLDER_)
os.makedirs(MODEL_RESULT_FOLDER, exist_ok=True)

BEST_MODEL_DIR = os.path.join(file_dir, "best_model_tmax")
os.makedirs(BEST_MODEL_DIR, exist_ok=True)

def resolve_file_path(path: Union[str, Path]) -> str:
    """Resolve file path preferring .parquet over .csv if available."""
    p = Path(path)
    if p.exists():
        return str(p)
    if p.with_suffix(".parquet").exists():
        return str(p.with_suffix(".parquet"))
    if p.with_suffix(".csv").exists():
        return str(p.with_suffix(".csv"))
    return str(p)


def load_tabular_data(path: Union[str, Path]) -> pl.DataFrame:
    """Load table using Polars, automatically handling .parquet and .csv formats."""
    resolved = resolve_file_path(path)
    p = Path(resolved)
    if not p.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {path}")
    if p.suffix == ".parquet":
        return pl.read_parquet(p)
    return pl.read_csv(p)


# Path dataset default (mendukung .parquet dan .csv secara otomatis)
DEFAULT_DATA_PATH = resolve_file_path(
    os.path.join(file_dir, "..", "_DATASET_NEW", "_ML_DATA", "pekal_tmax_raw.parquet")
)
if not Path(DEFAULT_DATA_PATH).exists():
    fallback_cand = resolve_file_path(
        os.path.join(file_dir, "..", "_DATASET_NEW", "_ML_DATA", "pekal_tmin_raw.parquet")
    )
    if Path(fallback_cand).exists():
        DEFAULT_DATA_PATH = fallback_cand

DEFAULT_PEKAL_RESULT_RAW_PATH = resolve_file_path(
    os.path.join(file_dir, "..", "_DATASET_NEW", "_ML_DATA", "pekal_tmax_result_raw.parquet")
)
if not Path(DEFAULT_PEKAL_RESULT_RAW_PATH).exists():
    DEFAULT_PEKAL_RESULT_RAW_PATH = DEFAULT_DATA_PATH
DEFAULT_PEKAL_TMAX_CORRECTED_PATH = DEFAULT_PEKAL_RESULT_RAW_PATH  # Alias
DEFAULT_PEKAL_TAVG_CORRECTED_PATH = DEFAULT_PEKAL_RESULT_RAW_PATH  # Backward compat alias

DEFAULT_PKLG_GRID_PATH = resolve_file_path(
    os.path.join(file_dir, "..", "_DATASET_NEW", "_PKLG_DATA", "pklg_input_tmax.parquet")
)
if not Path(DEFAULT_PKLG_GRID_PATH).exists():
    grid_cand = resolve_file_path(
        os.path.join(file_dir, "..", "_DATASET_NEW", "_PKLG_DATA", "pklg_rh_corrected.parquet")
    )
    if Path(grid_cand).exists():
        DEFAULT_PKLG_GRID_PATH = grid_cand

DEFAULT_PKLG_TMAX_CORRECTED_PATH = resolve_file_path(
    os.path.join(file_dir, "..", "_DATASET_NEW", "_PKLG_DATA", "pklg_tmax_corrected.parquet")
)
DEFAULT_PKLG_TAVG_CORRECTED_PATH = DEFAULT_PKLG_TMAX_CORRECTED_PATH # Alias
DEFAULT_PKLG_TMIN_CORRECTED_PATH = DEFAULT_PKLG_TMAX_CORRECTED_PATH # Alias

# Definisi Fitur Prediktor dan Target Prediktan
PREDICTORS = [
    "era5_tmax",
    "mswx_tmax",
    "Longitude",
    "Latitude",
    "elev",
    "relief_10km",
    "dist_coast_km",
    "hillshade"
]
PREDICTAND = "temp_c_max"

# Batas fisik temperatur maksimum Jawa Tengah (°C) untuk safety clipping
MIN_TEMP_C = 18.0
MAX_TEMP_C = 45.0

# Fitur yang dikenakan Min-Max Scaling
COLS_TO_SCALE = [
    "era5_tmax",
    "mswx_tmax",
    "elev",
    "relief_10km",
    "dist_coast_km",
    "hillshade"
]
UNSCALED_COLS = ["Longitude", "Latitude"]


class TavgDataTransformer(BaseEstimator, TransformerMixin):
    """
    Transformer untuk preparasi dan Min-Max Normalisasi fitur tabular Tavg.
    Menerapkan MinMaxScaler pada fitur numerik non-koordinat,
    serta menjaga fitur koordinat (Longitude, Latitude) tetap unscaled.
    """

    def __init__(
        self,
        predictors: Optional[List[str]] = None,
        cols_to_scale: Optional[List[str]] = None,
        unscaled_cols: Optional[List[str]] = None
    ):
        self.predictors = list(predictors or PREDICTORS)
        self.cols_to_scale = list(cols_to_scale or COLS_TO_SCALE)
        self.unscaled_cols = list(unscaled_cols or UNSCALED_COLS)
        self.scaler = MinMaxScaler()
        self.medians_: Dict[str, float] = {}

    def fit(self, X: Union[pl.DataFrame, np.ndarray], y=None):
        if isinstance(X, pl.DataFrame):
            df = X.select(self.predictors)
        else:
            df = pl.DataFrame(X, schema=self.predictors)

        # Hitung median per kolom untuk imputasi null/nan
        for col in self.predictors:
            series = df[col].cast(pl.Float64, strict=False)
            med = series.median()
            self.medians_[col] = float(med) if med is not None else 0.0

        # Siapkan matriks fitur berskala
        scale_cols_present = [c for c in self.cols_to_scale if c in self.predictors]
        if scale_cols_present:
            vals_scale = df.select([
                pl.col(c).cast(pl.Float64, strict=False).fill_null(self.medians_[c])
                for c in scale_cols_present
            ]).to_numpy()
            self.scaler.fit(vals_scale)

        return self

    def transform(self, X: Union[pl.DataFrame, np.ndarray]) -> np.ndarray:
        if isinstance(X, pl.DataFrame):
            # Cek alias alternatif jika kolom belum persis
            exprs = []
            for col in self.predictors:
                if col in X.columns:
                    exprs.append(pl.col(col).cast(pl.Float64, strict=False))
                elif col == "era5_tmax" and "mswx_tmax" in X.columns:
                    exprs.append(pl.col("mswx_tmax").cast(pl.Float64, strict=False).alias("era5_tmax"))
                elif col == "mswx_tmax" and "era5_tmax" in X.columns:
                    exprs.append(pl.col("era5_tmax").cast(pl.Float64, strict=False).alias("mswx_tmax"))
                elif col == "mswx_relhum_pct" and "mswx_rh_corrected" in X.columns:
                    exprs.append(pl.col("mswx_rh_corrected").cast(pl.Float64, strict=False).alias("mswx_relhum_pct"))
                elif col == "mswx_relhum_pct" and "MSWX RH" in X.columns:
                    exprs.append(pl.col("MSWX RH").cast(pl.Float64, strict=False).alias("mswx_relhum_pct"))
                elif col == "mswx_tmin" and "MSWX Tmin" in X.columns:
                    exprs.append(pl.col("MSWX Tmin").cast(pl.Float64, strict=False).alias("mswx_tmin"))
                elif col == "mswx_tmin" and "mswx_tavg_corrected" in X.columns:
                    exprs.append(pl.col("mswx_tavg_corrected").cast(pl.Float64, strict=False).alias("mswx_tmin"))
                elif col == "mswx_tmin" and "mswx_tavg" in X.columns:
                    exprs.append(pl.col("mswx_tavg").cast(pl.Float64, strict=False).alias("mswx_tmin"))
                elif col == "mswx_tavg" and "MSWX Tavg" in X.columns:
                    exprs.append(pl.col("MSWX Tavg").cast(pl.Float64, strict=False).alias("mswx_tavg"))
                elif col in ["Longitude", "lon"] and "lon" in X.columns:
                    exprs.append(pl.col("lon").cast(pl.Float64, strict=False).alias("Longitude"))
                elif col in ["Latitude", "lat"] and "lat" in X.columns:
                    exprs.append(pl.col("lat").cast(pl.Float64, strict=False).alias("Latitude"))
                else:
                    exprs.append(pl.lit(self.medians_.get(col, 0.0), dtype=pl.Float64).alias(col))
            df = X.select(exprs)
        else:
            df = pl.DataFrame(X, schema=self.predictors)

        # Imputasi null dengan median latih
        cleaned_df = df.select([
            pl.col(c).cast(pl.Float64, strict=False).fill_null(self.medians_.get(c, 0.0))
            for c in self.predictors
        ])

        scale_cols_present = [c for c in self.cols_to_scale if c in self.predictors]
        unscaled_cols_present = [c for c in self.unscaled_cols if c in self.predictors]

        if scale_cols_present:
            vals_scale = cleaned_df.select(scale_cols_present).to_numpy()
            scaled_arr = self.scaler.transform(vals_scale)
        else:
            scaled_arr = np.empty((len(cleaned_df), 0))

        if unscaled_cols_present:
            unscaled_arr = cleaned_df.select(unscaled_cols_present).to_numpy()
        else:
            unscaled_arr = np.empty((len(cleaned_df), 0))

        # Rekonstruksi urutan kolom persis sesuai self.predictors
        out_cols = []
        s_idx = 0
        u_idx = 0
        for col in self.predictors:
            if col in scale_cols_present:
                out_cols.append(scaled_arr[:, s_idx:s_idx+1])
                s_idx += 1
            else:
                out_cols.append(unscaled_arr[:, u_idx:u_idx+1])
                u_idx += 1

        return np.hstack(out_cols)


class TavgPredictorWrapper:
    """
    Wrapper terpadu yang memadukan estimator (model regresi/ensemble)
    dengan TavgDataTransformer, serta melakukan post-prediction clipping.
    """

    def __init__(
        self,
        model: Any,
        transformer: TavgDataTransformer,
        predictors: Optional[List[str]] = None,
        min_temp: float = MIN_TEMP_C,
        max_temp: float = MAX_TEMP_C
    ):
        self.model = model
        self.transformer = transformer
        self.predictors = list(predictors or PREDICTORS)
        self.min_temp = min_temp
        self.max_temp = max_temp

    def predict(self, X: Union[pl.DataFrame, np.ndarray]) -> np.ndarray:
        X_trans = self.transformer.transform(X)
        raw_pred = self.model.predict(X_trans)
        raw_pred = np.asarray(raw_pred, dtype=np.float64).ravel()
        # Batasi ke rentang suhu realistis
        clipped = np.clip(raw_pred, self.min_temp, self.max_temp)
        return clipped


# Pool model regresi dasar yang diuji
base_models_pool = [
    ("rf", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=2)),
    ("gb", GradientBoostingRegressor(n_estimators=100, random_state=42)),
    ("lgbm", LGBMRegressor(n_estimators=100, force_col_wise=True, random_state=42, verbose=-1, n_jobs=2)),
    ("xgb", XGBRegressor(n_estimators=100, random_state=42, n_jobs=2)),
    ("cat", CatBoostRegressor(iterations=100, learning_rate=0.08, depth=6, loss_function="RMSE", random_seed=42, verbose=0, thread_count=2)),
    ("bag", BaggingRegressor(n_estimators=100, random_state=42, n_jobs=2)),
    ("ada", AdaBoostRegressor(n_estimators=100, random_state=42)),
    ("ridge", Ridge(alpha=1.0, random_state=42)),
    ("lr", LinearRegression(n_jobs=2)),
]

# Meta-learner MLPRegressor untuk Stacking
mlp = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    random_state=42,
    max_iter=500,
    early_stopping=True
)

# 5-Fold Cross Validation
kfold_cv = KFold(n_splits=5, shuffle=True, random_state=42)

# Konfigurasi hyperparameter tuning
model_master_config = {
    "rf": (RandomForestRegressor(random_state=42, n_jobs=2), {
        "max_depth": [5, 10, 15],
        "n_estimators": [100, 200]
    }),
    "gb": (GradientBoostingRegressor(loss="squared_error", random_state=42), {
        "max_depth": [3, 5],
        "learning_rate": [0.03, 0.05],
        "n_estimators": [100, 200]
    }),
    "xgb": (xgb.XGBRegressor(tree_method="hist", random_state=42, subsample=0.8, colsample_bytree=0.8, n_jobs=2), {
        "max_depth": [3, 5, 7],
        "learning_rate": [0.02, 0.05],
        "n_estimators": [100, 200]
    }),
    "lgb": (lgb.LGBMRegressor(random_state=42, verbose=-1, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, n_jobs=2), {
        "max_depth": [3, 5, 7],
        "learning_rate": [0.02, 0.05],
        "n_estimators": [100, 200]
    }),
    "lgbm": (lgb.LGBMRegressor(random_state=42, verbose=-1, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, n_jobs=2), {
        "max_depth": [3, 5, 7],
        "learning_rate": [0.02, 0.05],
        "n_estimators": [100, 200]
    }),
    "cat": (CatBoostRegressor(random_seed=42, verbose=0), {
        "depth": [4, 6],
        "learning_rate": [0.03, 0.08],
        "iterations": [100, 200]
    }),
    "bag": (BaggingRegressor(random_state=42, n_jobs=2), {
        "n_estimators": [50, 100],
        "max_samples": [0.7, 1.0]
    }),
    "ridge": (Ridge(random_state=42), {
        "alpha": [0.1, 1.0, 10.0]
    }),
    "lr": (LinearRegression(), {})
}


def calculate_tavg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Hitung ringkasan metrik regresi suhu kontinu (MAE, RMSE, R2, Pearson r, MBE)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()

    # Buang NaN jika ada
    mask = (~np.isnan(yt)) & (~np.isnan(yp))
    yt = yt[mask]
    yp = yp[mask]

    if len(yt) < 2:
        return {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "pearson_r": float("nan"), "mbe": float("nan")}

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))
    r2 = float(r2_score(yt, yp))

    try:
        r, _ = pearsonr(yt, yp)
        r = float(r) if not np.isnan(r) else 0.0
    except Exception:
        r = 0.0

    mbe = float(np.mean(yp - yt))

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "pearson_r": round(r, 4),
        "mbe": round(mbe, 4)
    }

# Aliases for Tmax subsystem
TmaxDataTransformer = TavgDataTransformer
TmaxPredictorWrapper = TavgPredictorWrapper
calculate_tmax_metrics = calculate_tavg_metrics

# Aliases for Tmin subsystem
TminDataTransformer = TavgDataTransformer
TminPredictorWrapper = TavgPredictorWrapper
calculate_tmin_metrics = calculate_tavg_metrics
