"""
Module: model_config
--------------------
Konfigurasi utama untuk eksperimen Machine Learning Koreksi Curah Hujan (Precipitation Correction),
pencarian hyperparameter (K-Fold CV), metode ensemble Stacking (MLP),
serta definisi fitur prediktor, prediktan, rumus log_scale, dan MinMaxScaler.

Spesifikasi:
- Regresi tabular standar (non-time series, tanpa lag/lead).
- Prediktor : mswep_precip_mm, chirps_precip_mm, mswep_precip_3d_acc_mm,
              chirps_precip_3d_acc_mm, mswx_rh_corrected, Longitude, Latitude, elev, relief_10km.
- Prediktan  : precip_acc_mm.
- Log-scale transformation:
    log_val = 0.01
    def log_scale(kol, log_val=0.01):
        kol = np.log(kol + log_val) - np.log(log_val)
        return kol
- Penerapan log_scale:
    1. Pada prediktan (precip_acc_mm)
    2. Pada prediktor (mswep_precip_mm dan chirps_precip_mm)
- Min-Max Normalization:
    Dilakukan setelah log_scale pada seluruh features KECUALI Longitude, Latitude, dan precip_acc_mm.
- Ensemble: StackingRegressor dengan final_estimator MLPRegressor.
- Validasi: K-Fold Cross Validation (5-Fold, shuffle=True).
- Operasi data menggunakan Polars.
"""

import os
import json
import pickle
import itertools
from pathlib import Path
import numpy as np
import polars as pl
from datetime import datetime
from typing import Optional, List, Tuple, Dict, Any, Union
from scipy.stats import pearsonr
from sklearn.base import clone, BaseEstimator, TransformerMixin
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
MODEL_RESULT_FOLDER_ = f"PRECIP_MODEL_{format_tanggal}"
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
DEFAULT_PEKAL_RESULT_RAW_PATH = resolve_file_path(
    os.path.join(file_dir, "..", "_DATASET_NEW", "_ML_DATA", "pekal_result_raw.parquet")
)
DEFAULT_PEKAL_PRECIP_CORRECTED_PATH = DEFAULT_PEKAL_RESULT_RAW_PATH  # Alias

DEFAULT_PKLG_GRID_PATH = resolve_file_path(
    os.path.join(file_dir, "..", "_DATASET_NEW", "_PKLG_DATA", "pklg_rh_corrected.parquet")
)
DEFAULT_PKLG_CH_CORRECTED_PATH = resolve_file_path(
    os.path.join(file_dir, "..", "_DATASET_NEW", "_PKLG_DATA", "pklg_ch_corrected.parquet")
)
DEFAULT_PKLG_PRECIP_CORRECTED_PATH = DEFAULT_PKLG_CH_CORRECTED_PATH  # Alias

# Definisi Fitur Prediktor dan Target Prediktan
PREDICTORS = [
    "mswep_precip_mm",
    "chirps_precip_mm",
    "mswep_precip_3d_acc_mm",
    "chirps_precip_3d_acc_mm",
    "mswx_rh_corrected",
    "Longitude",
    "Latitude",
    "elev",
    "relief_10km"
]
PREDICTAND = "precip_acc_mm"

# Fitur yang dikenakan transformasi log_scale dan Min-Max Scaling
LOG_VAL = 0.01
MAX_PRECIP_MM = 500.0

COLS_TO_LOG = ["mswep_precip_mm", "chirps_precip_mm"]
COLS_TO_SCALE = [
    "mswep_precip_mm",
    "chirps_precip_mm",
    "mswep_precip_3d_acc_mm",
    "chirps_precip_3d_acc_mm",
    "mswx_rh_corrected",
    "elev",
    "relief_10km"
]
UNSCALED_COLS = ["Longitude", "Latitude"]


def log_scale(kol: Union[np.ndarray, float], log_val: float = LOG_VAL) -> np.ndarray:
    """Transformasi log-scale standar: log(kol + log_val) - log(log_val)."""
    arr = np.asarray(kol, dtype=np.float64)
    return np.log(np.maximum(arr, 0.0) + log_val) - np.log(log_val)


def inv_log_scale(
    kol: Union[np.ndarray, float],
    log_val: float = LOG_VAL,
    max_precip: float = MAX_PRECIP_MM
) -> np.ndarray:
    """Invers transformasi log-scale aman dengan clipping: exp(clip(kol) + log(log_val)) - log_val."""
    arr = np.asarray(kol, dtype=np.float64)
    max_log = float(log_scale(max_precip, log_val))
    arr_clipped = np.clip(arr, 0.0, max_log)
    return np.maximum(0.0, np.exp(arr_clipped + np.log(log_val)) - log_val)


class PrecipDataTransformer(BaseEstimator, TransformerMixin):
    """Transformer komprehensif untuk log-scaling dan Min-Max Normalization pada fitur curah hujan."""

    def __init__(
        self,
        log_val: float = LOG_VAL,
        cols_to_log: Optional[List[str]] = None,
        cols_to_scale: Optional[List[str]] = None,
        unscaled_cols: Optional[List[str]] = None,
        feature_order: Optional[List[str]] = None
    ):
        self.log_val = log_val
        self.cols_to_log = list(cols_to_log) if cols_to_log is not None else list(COLS_TO_LOG)
        self.cols_to_scale = list(cols_to_scale) if cols_to_scale is not None else list(COLS_TO_SCALE)
        self.unscaled_cols = list(unscaled_cols) if unscaled_cols is not None else list(UNSCALED_COLS)
        self.feature_order = list(feature_order) if feature_order is not None else list(PREDICTORS)
        self.scaler = MinMaxScaler()
        self.is_fitted = False

    def fit(self, X: Union[pl.DataFrame, np.ndarray, Dict[str, Any]], y=None):
        """Fit MinMaxScaler pada fitur target setelah diterapkan log-scale."""
        df = self._ensure_polars(X)

        # 1. Terapkan log_scale pada cols_to_log
        df_log = df.clone()
        for col in self.cols_to_log:
            if col in df_log.columns:
                arr = df_log[col].to_numpy()
                df_log = df_log.with_columns(pl.Series(col, log_scale(arr, self.log_val)))

        # 2. Fit MinMaxScaler pada cols_to_scale
        scale_data = df_log.select(self.cols_to_scale).to_numpy()
        self.scaler.fit(scale_data)
        self.is_fitted = True
        return self

    def transform(self, X: Union[pl.DataFrame, np.ndarray, Dict[str, Any]]) -> np.ndarray:
        """Transformasi fitur prediktor: log-scale lalu Min-Max Normalization."""
        if not self.is_fitted:
            raise ValueError("PrecipDataTransformer belum di-fit. Jalankan fit() terlebih dahulu.")

        df = self._ensure_polars(X)

        # 1. Log-scale
        df_log = df.clone()
        for col in self.cols_to_log:
            if col in df_log.columns:
                arr = df_log[col].to_numpy()
                df_log = df_log.with_columns(pl.Series(col, log_scale(arr, self.log_val)))

        # 2. Transform MinMaxScaler
        scale_data = df_log.select(self.cols_to_scale).to_numpy()
        scaled_vals = self.scaler.transform(scale_data)

        df_scaled = df_log.with_columns([
            pl.Series(name, scaled_vals[:, i]) for i, name in enumerate(self.cols_to_scale)
        ])

        # 3. Urutkan sesuai feature_order dan kembalikan NumPy array bertipe float64
        return df_scaled.select(self.feature_order).to_numpy().astype(np.float64)

    def fit_transform(self, X: Union[pl.DataFrame, np.ndarray], y=None) -> np.ndarray:
        return self.fit(X, y).transform(X)

    def _ensure_polars(self, X: Any) -> pl.DataFrame:
        if isinstance(X, pl.DataFrame):
            df = X.clone()
        elif isinstance(X, dict):
            df = pl.DataFrame(X)
        elif isinstance(X, np.ndarray):
            if X.shape[1] == len(self.feature_order):
                df = pl.DataFrame({name: X[:, i] for i, name in enumerate(self.feature_order)})
            else:
                raise ValueError(f"Dimensi matriks X ({X.shape[1]}) tidak cocok dengan feature_order ({len(self.feature_order)}).")
        else:
            df = pl.DataFrame(X)

        exprs = []
        if "lon" in df.columns:
            exprs.append(pl.col("lon").cast(pl.Float64, strict=False).alias("Longitude"))
        elif "Longitude" in df.columns and df["Longitude"].dtype in (pl.Utf8, pl.String, pl.Categorical):
            exprs.append(
                pl.col("Longitude").cast(pl.String).str.replace_all(r"[^\d.-]", "").cast(pl.Float64, strict=False).alias("Longitude")
            )

        if "lat" in df.columns:
            exprs.append(pl.col("lat").cast(pl.Float64, strict=False).alias("Latitude"))
        elif "Latitude" in df.columns and df["Latitude"].dtype in (pl.Utf8, pl.String, pl.Categorical):
            exprs.append(
                pl.col("Latitude").cast(pl.String).str.replace_all(r"[^\d.-]", "").cast(pl.Float64, strict=False).alias("Latitude")
            )

        if exprs:
            df = df.with_columns(exprs)

        return df


class PrecipPredictorWrapper:
    """
    Wrapper class untuk membungkus model ML + PrecipDataTransformer
    sehingga inferensi dapat langsung menerima Polars DataFrame atau NumPy array mentah.
    """

    def __init__(
        self,
        model,
        transformer: Optional[PrecipDataTransformer] = None,
        log_val: float = LOG_VAL,
        max_precip: float = MAX_PRECIP_MM
    ):
        self.model = model
        self.transformer = transformer
        self.log_val = log_val
        self.max_precip = max_precip

    def predict_log(self, X) -> np.ndarray:
        """Memprediksi nilai curah hujan dalam skala log."""
        if self.transformer is not None and isinstance(X, pl.DataFrame):
            X_trans = self.transformer.transform(X)
        elif hasattr(X, "to_numpy"):
            X_trans = X.to_numpy()
        else:
            X_trans = np.asarray(X)
        preds = self.model.predict(X_trans)
        max_log = float(log_scale(self.max_precip, self.log_val))
        return np.clip(preds, 0.0, max_log)

    def predict(self, X) -> np.ndarray:
        """Memprediksi nilai curah hujan aktual dalam satuan milimeter (mm) (invers log_scale aman)."""
        preds_log = self.predict_log(X)
        preds_mm = inv_log_scale(preds_log, self.log_val, self.max_precip)
        return preds_mm

    def __getstate__(self):
        return {
            "model": self.__dict__.get("model"),
            "transformer": self.__dict__.get("transformer"),
            "log_val": self.__dict__.get("log_val", LOG_VAL),
            "max_precip": self.__dict__.get("max_precip", MAX_PRECIP_MM),
        }

    def __setstate__(self, state):
        self.__dict__["model"] = state.get("model")
        self.__dict__["transformer"] = state.get("transformer")
        self.__dict__["log_val"] = state.get("log_val", LOG_VAL)
        self.__dict__["max_precip"] = state.get("max_precip", MAX_PRECIP_MM)

    def __getattr__(self, name):
        if name in ("model", "transformer", "log_val", "max_precip"):
            raise AttributeError(name)
        if "model" in self.__dict__ and self.__dict__["model"] is not None:
            return getattr(self.__dict__["model"], name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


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

# =============================================================================
# DEFINISI INTERVAL & AMBANG BATAS DETEKSI CURAH HUJAN (BMKG / WMO)
# =============================================================================
DETECTION_INTERVALS = [
    {"code": "0.5-1.0mm", "min": 0.5, "max": 1.0, "label": "0.5 <= CH < 1.0 mm (Sangat Ringan)"},
    {"code": "1.0-2.5mm", "min": 1.0, "max": 2.5, "label": "1.0 <= CH < 2.5 mm (Ringan Bawah)"},
    {"code": "2.5-10.0mm", "min": 2.5, "max": 10.0, "label": "2.5 <= CH < 10.0 mm (Ringan)"},
    {"code": "10.0-20.0mm", "min": 10.0, "max": 20.0, "label": "10.0 <= CH < 20.0 mm (Sedang Bawah)"},
    {"code": "20.0-50.0mm", "min": 20.0, "max": 50.0, "label": "20.0 <= CH < 50.0 mm (Sedang - Lebat)"},
    {"code": ">=50.0mm", "min": 50.0, "max": None, "label": "CH >= 50.0 mm (Lebat / Ekstrem)"},
]

CUMULATIVE_THRESHOLDS = [
    {"code": ">=0.5mm", "min": 0.5, "max": None, "label": "CH >= 0.5 mm (Deteksi Hujan)"},
    {"code": ">=1.0mm", "min": 1.0, "max": None, "label": "CH >= 1.0 mm"},
    {"code": ">=2.5mm", "min": 2.5, "max": None, "label": "CH >= 2.5 mm"},
    {"code": ">=10.0mm", "min": 10.0, "max": None, "label": "CH >= 10.0 mm"},
    {"code": ">=20.0mm", "min": 20.0, "max": None, "label": "CH >= 20.0 mm"},
    {"code": ">=50.0mm", "min": 50.0, "max": None, "label": "CH >= 50.0 mm (Hujan Lebat)"},
]


def compute_contingency_metrics(
    obs: np.ndarray,
    pred: np.ndarray,
    threshold_min: float,
    threshold_max: Optional[float] = None
) -> Dict[str, Any]:
    """
    Menghitung matriks kontingensi 2x2 dan skor verifikasi meteorologi (WMO / BMKG):
    Hits (H), False Alarms (F), Misses (M), Correct Negatives (C),
    POD, FAR, CSI, HSS, ETS, dan FBI.
    """
    obs_arr = np.asarray(obs, dtype=np.float64)
    pred_arr = np.asarray(pred, dtype=np.float64)

    valid_mask = ~np.isnan(obs_arr) & ~np.isnan(pred_arr)
    obs_clean = obs_arr[valid_mask]
    pred_clean = pred_arr[valid_mask]

    n = len(obs_clean)
    if n == 0:
        return {
            "N": 0, "obs_count": 0, "pred_count": 0,
            "H": 0, "F": 0, "M": 0, "C": 0,
            "POD": 0.0, "FAR": 0.0, "CSI": 0.0, "HSS": 0.0, "ETS": 0.0, "FBI": 0.0
        }

    if threshold_max is not None:
        obs_mask = (obs_clean >= threshold_min) & (obs_clean < threshold_max)
        pred_mask = (pred_clean >= threshold_min) & (pred_clean < threshold_max)
    else:
        obs_mask = (obs_clean >= threshold_min)
        pred_mask = (pred_clean >= threshold_min)

    h = int(np.sum(obs_mask & pred_mask))
    f = int(np.sum(~obs_mask & pred_mask))
    m = int(np.sum(obs_mask & ~pred_mask))
    c = int(np.sum(~obs_mask & ~pred_mask))

    pod = h / (h + m) if (h + m) > 0 else 0.0
    far = f / (h + f) if (h + f) > 0 else 0.0
    csi = h / (h + f + m) if (h + f + m) > 0 else 0.0
    fbi = (h + f) / (h + m) if (h + m) > 0 else 0.0

    expected_hits = ((h + m) * (h + f)) / n if n > 0 else 0.0
    denom_hss = ((h + m) * (m + c) + (h + f) * (f + c))
    hss = (2.0 * (h * c - f * m)) / denom_hss if denom_hss > 0 else 0.0

    denom_ets = (h + f + m - expected_hits)
    ets = (h - expected_hits) / denom_ets if denom_ets > 0 else 0.0

    return {
        "N": n,
        "obs_count": int(np.sum(obs_mask)),
        "pred_count": int(np.sum(pred_mask)),
        "H": h,
        "F": f,
        "M": m,
        "C": c,
        "POD": round(pod, 4),
        "FAR": round(far, 4),
        "CSI": round(csi, 4),
        "HSS": round(hss, 4),
        "ETS": round(ets, 4),
        "FBI": round(fbi, 4)
    }


def compute_all_detection_scores(
    obs: np.ndarray,
    pred: np.ndarray,
    model_name: str
) -> List[Dict[str, Any]]:
    """Menghitung metrik kontingensi untuk seluruh interval dan ambang batas kumulatif."""
    results = []

    for item in DETECTION_INTERVALS:
        metrics = compute_contingency_metrics(obs, pred, item["min"], item["max"])
        results.append({
            "model_name": model_name,
            "threshold_type": "Interval",
            "threshold_code": item["code"],
            "threshold_label": item["label"],
            **metrics
        })

    for item in CUMULATIVE_THRESHOLDS:
        metrics = compute_contingency_metrics(obs, pred, item["min"], item["max"])
        results.append({
            "model_name": model_name,
            "threshold_type": "Cumulative",
            "threshold_code": item["code"],
            "threshold_label": item["label"],
            **metrics
        })

    return results
