"""
Module: model_config
--------------------
Konfigurasi utama untuk eksperimen Machine Learning Regresi Tabular Standar,
pencarian hyperparameter (K-Fold CV), metode ensemble Stacking (MLP),
serta definisi fitur prediktor dan prediktan pada proyek Koreksi Bias Kelembapan Relatif (RH).

Spesifikasi:
- Regresi tabular standar (non-time series, tanpa lag/lead).
- Prediktor : Longitude, Latitude, mswx_relhum_pct, elev, dist_coast_km, hillshade.
- Prediktan  : rh_percent.
- Ensemble   : StackingRegressor dengan final_estimator MLPRegressor.
- Validasi   : K-Fold Cross Validation (5-Fold, shuffle=True).
- Tanpa normalisasi/standarisasi.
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
from sklearn.base import clone
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    BaggingRegressor,
    AdaBoostRegressor,
    StackingRegressor
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split, GridSearchCV
from sklearn.neural_network import MLPRegressor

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

# Muat variabel environment dari S2S_System/.env jika ada
s2s_system_env = os.path.abspath(os.path.join(file_dir, "..", "..", ".env"))
if os.path.exists(s2s_system_env):
    try:
        from dotenv import load_dotenv
        load_dotenv(s2s_system_env)
    except Exception:
        pass

# Folder penampung hasil pelatihan model
hari_ini = datetime.now()
format_tanggal = hari_ini.strftime("%Y%m")
MODEL_RESULT_FOLDER_ = f"RH_MODEL_{format_tanggal}"
MODEL_RESULT_FOLDER = os.path.join(file_dir, MODEL_RESULT_FOLDER_)
os.makedirs(MODEL_RESULT_FOLDER, exist_ok=True)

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
    os.path.join(file_dir, "..", "_DATASET_NEW", "_ML_DATA", "pekal_rh_raw.parquet")
)
DEFAULT_PKLG_GRID_PATH = resolve_file_path(
    os.path.join(file_dir, "..", "_DATASET_NEW", "_PKLG_DATA", "pklg_input_rh.parquet")
)
DEFAULT_PKLG_RH_CORRECTED_PATH = resolve_file_path(
    os.path.join(file_dir, "..", "_DATASET_NEW", "_PKLG_DATA", "pklg_rh_corrected.parquet")
)

# Definisi Fitur Prediktor dan Target Prediktan

PREDICTORS = ["Longitude", "Latitude", "mswx_relhum_pct", "elev", "dist_coast_km", "hillshade"]
PREDICTAND = "rh_percent"

# Pool model regresi dasar yang digunakan untuk pengujian ensemble
base_models_pool = [
    ('rf', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=2)),
    ('gb', GradientBoostingRegressor(n_estimators=100, random_state=42)),
    ('lgbm', LGBMRegressor(n_estimators=100, force_col_wise=True, random_state=42, verbose=-1, n_jobs=2)),
    ('bag', BaggingRegressor(n_estimators=100, random_state=42, n_jobs=2)),
    ('xgb', XGBRegressor(n_estimators=100, random_state=42, n_jobs=2)),
    ('cat', CatBoostRegressor(iterations=100, learning_rate=0.1, depth=6, loss_function='RMSE', random_seed=42, verbose=0, thread_count=2)),
    ('ada', AdaBoostRegressor(n_estimators=100, random_state=42)),
    ('lr', LinearRegression(n_jobs=2)),
]

# Model Multi-Layer Perceptron sebagai metamodel (final estimator) pada StackingRegressor
mlp = MLPRegressor(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    random_state=42,
    max_iter=500
)

# Konfigurasi Cross-Validation Standar (5-Fold KFold dengan shuffle)
kfold_cv = KFold(n_splits=5, shuffle=True, random_state=42)

# Konfigurasi hyperparameter tuning untuk masing-masing algoritma regresi dasar
model_master_config = {
    'rf': (RandomForestRegressor(random_state=42, n_jobs=2), {
        'max_depth': [5, 10],
        'n_estimators': [100, 200]
    }),
    'gb': (GradientBoostingRegressor(loss='squared_error', random_state=42), {
        'max_depth': [3, 5],
        'learning_rate': [0.03, 0.05],
        'n_estimators': [100, 200]
    }),
    'xgb': (xgb.XGBRegressor(tree_method='hist', random_state=42, subsample=0.7, colsample_bytree=0.7, n_jobs=2), {
        'max_depth': [3, 5],
        'learning_rate': [0.01, 0.05],
        'n_estimators': [100, 200]
    }),
    'lgb': (lgb.LGBMRegressor(random_state=42, verbose=-1, subsample=0.7, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0, n_jobs=2), {
        'max_depth': [3, 5],
        'learning_rate': [0.01, 0.05],
        'n_estimators': [100, 200]
    }),
    'lgbm': (lgb.LGBMRegressor(random_state=42, verbose=-1, subsample=0.7, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0, n_jobs=2), {
        'max_depth': [3, 5],
        'learning_rate': [0.01, 0.05],
        'n_estimators': [100, 200]
    }),
    'cat': (CatBoostRegressor(random_state=42, verbose=0, l2_leaf_reg=3.0, loss_function='RMSE', thread_count=2), {
        'depth': [4, 6],
        'learning_rate': [0.05, 0.1],
        'iterations': [100, 200]
    }),
    'bag': (BaggingRegressor(random_state=42, n_jobs=2), {
        'n_estimators': [50, 100],
        'max_samples': [0.8, 1.0]
    }),
    'ada': (AdaBoostRegressor(loss='linear', random_state=42), {
        'n_estimators': [50, 100],
        'learning_rate': [0.05, 0.1]
    }),
    'lr': (LinearRegression(n_jobs=2), {
        'fit_intercept': [True, False]
    })
}
