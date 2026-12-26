"""
Module: model_config
--------------------
Konfigurasi Machine Learning Koreksi Radiasi Surya Permukaan (SSRD / Surface Solar Radiation Downwards).

Spesifikasi:
- Prediktor : ERA5 SRDS, MSWX SRDS, AWS RH CORRECTED PKL, AWS Tavg CORRECTED, lon, lat, elev, aspect, slope, relief_10km, dist_coast_km, hillshade, sin_doy, cos_doy.
- Prediktan  : AWS SRDS (W/m2) (Fluks radiasi surya harian rata-rata stasiun AWS, non-negatif).
- Model      : Gradient Boosting (LGBM, XGBoost, CatBoost, Random Forest, Stacking Regressor dengan Ridge).
- Constraint : n_jobs=2 dikunci di seluruh model regresi untuk stabilitas komputasi.
- Validasi   : K-Fold Cross Validation (5-Fold, shuffle=True).
- Metrik     : MAE, RMSE, R2, Pearson r, MBE.
"""

import os
import json
import pickle
from pathlib import Path
from typing import Union, Optional, List, Dict, Any, Tuple
from datetime import datetime
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import pearsonr

from sklearn.base import clone, BaseEstimator, TransformerMixin
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    StackingRegressor
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import MinMaxScaler

import lightgbm as lgb
from lightgbm import LGBMRegressor
import xgboost as xgb
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

import warnings
warnings.filterwarnings("ignore")

file_dir = os.path.dirname(os.path.abspath(__file__))

# Folder penampung hasil pelatihan model
hari_ini = datetime.now()
format_tanggal = hari_ini.strftime("%Y%m")
MODEL_RESULT_FOLDER_ = f"SSRD_MODEL_{format_tanggal}"
MODEL_RESULT_FOLDER = os.path.join(file_dir, MODEL_RESULT_FOLDER_)
os.makedirs(MODEL_RESULT_FOLDER, exist_ok=True)

BEST_MODEL_DIR = os.path.join(file_dir, "best_model_ssrd")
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

# Path dataset default
DEFAULT_DATA_PATH = resolve_file_path(
    os.path.join(file_dir, "..", "_DATASET_V0", "_DATASET_RAW_PEKAL.csv")
)

DEFAULT_PEKAL_RESULT_RAW_PATH = resolve_file_path(
    os.path.join(file_dir, "..", "_DATASET_NEW", "_ML_DATA", "pekal_ssrd_result_raw.parquet")
)

DEFAULT_PKLG_GRID_PATH = resolve_file_path(
    os.path.join(file_dir, "..", "_DATASET_V0", "_PKLG_DATA.parquet")
)

DEFAULT_PKLG_SSRD_CORRECTED_PATH = resolve_file_path(
    os.path.join(file_dir, "..", "_DATASET_NEW", "_PKLG_DATA", "pklg_ssrd_corrected.parquet")
)

# Definisi Fitur Prediktor dan Target Prediktan
PREDICTORS = [
    "ERA5 SRDS",
    "MSWX SRDS",
    "AWS RH CORRECTED PKL",
    "AWS Tavg CORRECTED",
    "lon",
    "lat",
    "elev",
    "aspect",
    "relief_10km",
    "dist_coast_km",
    "hillshade",
    "sin_doy",
    "cos_doy"
]
PREDICTAND = "AWS SRDS (W/m2)"

# Batas fisik radiasi surya harian permukaan di wilayah tropis (W/m2)
MIN_SSRD_WM2 = 0.0
MAX_SSRD_WM2 = 400.0

COLS_TO_SCALE = [
    "ERA5 SRDS",
    "MSWX SRDS",
    "AWS RH CORRECTED PKL",
    "AWS Tavg CORRECTED",
    "elev",
    "aspect",
    "relief_10km",
    "dist_coast_km",
    "hillshade"
]
UNSCALED_COLS = ["lon", "lat", "sin_doy", "cos_doy"]


class SSRDDataTransformer(BaseEstimator, TransformerMixin):
    """Transformer MinMaxScaler untuk fitur kontinu radiasi surya."""

    def __init__(self, cols_to_scale: Optional[List[str]] = None):
        self.cols_to_scale = cols_to_scale or COLS_TO_SCALE
        self.scaler = MinMaxScaler(feature_range=(0, 1))

    def fit(self, X: pl.DataFrame, y=None):
        cols_present = [c for c in self.cols_to_scale if c in X.columns]
        if cols_present:
            arr = np.nan_to_num(X.select(cols_present).to_numpy(), nan=0.0)
            self.scaler.fit(arr)
        return self

    def transform(self, X: pl.DataFrame) -> pl.DataFrame:
        cols_present = [c for c in self.cols_to_scale if c in X.columns]
        if not cols_present:
            return X
        raw_arr = np.nan_to_num(X.select(cols_present).to_numpy(), nan=0.0)
        scaled_arr = self.scaler.transform(raw_arr)
        scaled_df = pl.DataFrame(scaled_arr, schema=cols_present)
        other_cols = [c for c in X.columns if c not in cols_present]
        if other_cols:
            other_arr = np.nan_to_num(X.select(other_cols).to_numpy(), nan=0.0)
            other_df = pl.DataFrame(other_arr, schema=other_cols)
            return pl.concat([other_df, scaled_df], how="horizontal")
        return scaled_df


class SSRDPredictorWrapper:
    """Wrapper model terlatih untuk prediksi dan evaluasi SSRD dengan physical boundary clipping."""

    def __init__(self, model, transformer: SSRDDataTransformer, predictors: List[str], min_val: float = MIN_SSRD_WM2, max_val: float = MAX_SSRD_WM2):
        self.model = model
        self.transformer = transformer
        self.predictors = predictors
        self.min_val = min_val
        self.max_val = max_val

    def predict(self, X: Union[pl.DataFrame, pd.DataFrame, np.ndarray]) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            X = pl.from_pandas(X)
        if isinstance(X, pl.DataFrame):
            X_trans = self.transformer.transform(X.select(self.predictors))
            X_arr = np.nan_to_num(X_trans.to_numpy(), nan=0.0)
        else:
            X_arr = np.nan_to_num(np.asarray(X), nan=0.0)
        preds = self.model.predict(X_arr)
        return np.clip(preds, self.min_val, self.max_val)


def calculate_ssrd_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Menghitung metrik performa regresi radiasi matahari."""
    y_true_c = np.asarray(y_true, dtype=np.float64)
    y_pred_c = np.asarray(y_pred, dtype=np.float64)

    valid_mask = ~(np.isnan(y_true_c) | np.isnan(y_pred_c))
    y_true_clean = y_true_c[valid_mask]
    y_pred_clean = y_pred_c[valid_mask]

    if len(y_true_clean) < 2:
        return {"mae": 0.0, "rmse": 0.0, "r2": 0.0, "pearson_r": 0.0, "mbe": 0.0}

    mae = float(mean_absolute_error(y_true_clean, y_pred_clean))
    rmse = float(root_mean_squared_error(y_true_clean, y_pred_clean))
    r2 = float(r2_score(y_true_clean, y_pred_clean))
    mbe = float(np.mean(y_pred_clean - y_true_clean))
    try:
        r, _ = pearsonr(y_true_clean, y_pred_clean)
        pearson_val = float(r) if not np.isnan(r) else 0.0
    except Exception:
        pearson_val = 0.0

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "pearson_r": round(pearson_val, 4),
        "mbe": round(mbe, 4)
    }
