"""
Module: model_config
--------------------
Konfigurasi utama untuk eksperimen machine learning, pencarian hyperparameter,
metode ensemble, serta penentuan parameter lead time pada proyek AWQM Nowcasting.

Modul ini menyediakan:
- Inisialisasi direktori penyimpanan model (`MODEL_RESULT_FOLDER`).
- Definisi pool model dasar regresi (RandomForest, GradientBoosting, LGBM, XGBoost, CatBoost, AdaBoost, Bagging, LinearRegression).
- Definisi arsitektur MLPRegressor sebagai final estimator pada StackingRegressor.
- Konfigurasi master pencarian hyperparameter (`model_master_config`) untuk TimeSeriesSplit GridSearchCV.
- Daftar lead time target yang aktif (t+1 hingga t+24).
"""

import os
import json
import pickle
import itertools
import numpy as np
import pandas as pd

import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")

from catboost import CatBoostRegressor
from datetime import datetime
from scipy.stats import pearsonr
from sklearn.base import clone
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    BaggingRegressor,
    AdaBoostRegressor,
    VotingRegressor,
    StackingRegressor
)
from sklearn.linear_model import LinearRegression, Ridge, BayesianRidge, ElasticNet, Lasso
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.neural_network import MLPRegressor

import lightgbm as lgb
from lightgbm import LGBMRegressor

import xgboost as xgb
from xgboost import XGBRegressor

# Direktori lokasi file skrip ini berada
file_dir = os.path.dirname(os.path.abspath(__file__))

# Folder penampung hasil pelatihan model berdasarkan tahun-bulan saat ini
hari_ini = datetime.now()
format_tanggal = hari_ini.strftime("%Y%m")
MODEL_RESULT_FOLDER_ = f"FORECAST_MODEL_{format_tanggal}"
MODEL_RESULT_FOLDER = os.path.join(file_dir, MODEL_RESULT_FOLDER_)
os.makedirs(MODEL_RESULT_FOLDER, exist_ok=True)

# Default base models pool (backward-compatible)
base_models_pool = [
    ('rf', RandomForestRegressor(n_estimators=100, random_state=42)),
    ('gb', GradientBoostingRegressor(n_estimators=100, random_state=42)),
    ('lgbm', LGBMRegressor(n_estimators=100, force_col_wise=True, random_state=42, verbose=-1)),
    ('bag', BaggingRegressor(n_estimators=100, random_state=42)),
    ('xgb', XGBRegressor(n_estimators=100, random_state=42, verbosity=0)),
    ('cat', CatBoostRegressor(iterations=100, learning_rate=0.1, depth=6, loss_function='RMSE', random_seed=42, verbose=0)),
    ('ada', AdaBoostRegressor(n_estimators=100, random_state=42)),
    ('ridge', Ridge(alpha=1.0, random_state=42)),
    ('lr', LinearRegression()),
]

# Model Multi-Layer Perceptron sebagai metamodel (final estimator) pada StackingRegressor
mlp = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation='relu',
    solver='adam',
    random_state=42,
    max_iter=400
)

# ==============================================================================
# PILAR 2: HORIZON-AWARE MODEL COMPLEXITY & ADAPTIVE POOL
# ==============================================================================
def get_base_models_pool(lead_time: int):
    """
    Menyediakan pool kandidat model regresi yang disesuaikan secara adaptif dengan lead time:
    - Horizon Pendek (t+1 .. t+3): Kapasitas tinggi non-linear (GBDT, RF, Stacking)
    - Horizon Menengah (t+4 .. t+6): Pohon ter-regularisasi ketat + model linear (Voting)
    - Horizon Panjang (t+7 .. t+10): Model linear ber-regularisasi penalti L2/L1 (Ridge, Bayesian, ElasticNet)
    """
    if lead_time <= 3:
        return [
            ('rf', RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)),
            ('gb', GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42)),
            ('lgbm', LGBMRegressor(n_estimators=100, max_depth=6, force_col_wise=True, random_state=42, verbose=-1)),
            ('xgb', XGBRegressor(n_estimators=100, max_depth=5, random_state=42, verbosity=0)),
            ('cat', CatBoostRegressor(iterations=100, depth=5, learning_rate=0.08, loss_function='RMSE', random_seed=42, verbose=0)),
            ('bag', BaggingRegressor(n_estimators=100, random_state=42)),
            ('ada', AdaBoostRegressor(n_estimators=100, random_state=42)),
            ('ridge', Ridge(alpha=1.0, random_state=42)),
            ('lr', Ridge(alpha=10.0, random_state=42)),
        ]
    elif lead_time <= 6:
        return [
            ('rf', RandomForestRegressor(n_estimators=80, max_depth=5, min_samples_leaf=3, random_state=42)),
            ('gb', GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42)),
            ('lgbm', LGBMRegressor(n_estimators=80, max_depth=4, reg_lambda=2.0, force_col_wise=True, random_state=42, verbose=-1)),
            ('ridge', Ridge(alpha=2.0, random_state=42)),
            ('bayesian', BayesianRidge()),
            ('elastic', ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42)),
            ('lr', Ridge(alpha=10.0, random_state=42)),
        ]
    else:
        # Horizon Panjang (t+7 .. t+10): Menolak varians noise, fokus pada regularisasi penalti L2/L1
        return [
            ('ridge', Ridge(alpha=5.0, random_state=42)),
            ('bayesian', BayesianRidge()),
            ('elastic', ElasticNet(alpha=0.2, l1_ratio=0.5, random_state=42)),
            ('lasso', Lasso(alpha=0.05, random_state=42)),
            ('rf_shallow', RandomForestRegressor(n_estimators=50, max_depth=3, min_samples_leaf=5, random_state=42)),
            ('gb_shallow', GradientBoostingRegressor(n_estimators=50, max_depth=2, learning_rate=0.03, random_state=42)),
            ('lr', Ridge(alpha=15.0, random_state=42)),
        ]

def get_allowable_ensembles(lead_time: int):
    """
    Membatasi metode ensemble berdasarkan horizon:
    - Horizon Pendek (t+1 .. t+3): Stacking (dengan MLP meta-learner) dan Voting diizinkan.
    - Horizon Menengah (t+4 .. t+6): Hanya Voting (averaging / variance reduction) untuk mencegah meta-overfitting.
    - Horizon Panjang (t+7 .. t+10): Hanya Voting sederhana atau Model Satuan. Stacking dilarang keras.
    """
    if lead_time <= 3:
        return ["Stacking", "Voting"]
    elif lead_time <= 6:
        return ["Voting"]
    else:
        return ["Voting"]

def get_master_model_by_name(name: str):
    """Memulihkan objek model berdasarkan identifier string saat recovery dari checkpoint."""
    master_dict = {
        'rf': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
        'gb': GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42),
        'lgbm': LGBMRegressor(n_estimators=100, max_depth=6, force_col_wise=True, random_state=42, verbose=-1),
        'lgb': LGBMRegressor(n_estimators=100, max_depth=6, force_col_wise=True, random_state=42, verbose=-1),
        'xgb': XGBRegressor(n_estimators=100, max_depth=5, random_state=42, verbosity=0),
        'cat': CatBoostRegressor(iterations=100, depth=5, learning_rate=0.08, loss_function='RMSE', random_seed=42, verbose=0),
        'bag': BaggingRegressor(n_estimators=100, random_state=42),
        'ada': AdaBoostRegressor(n_estimators=100, random_state=42),
        'ridge': Ridge(alpha=2.0, random_state=42),
        'bayesian': BayesianRidge(),
        'elastic': ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42),
        'lasso': Lasso(alpha=0.05, random_state=42),
        'rf_shallow': RandomForestRegressor(n_estimators=50, max_depth=3, min_samples_leaf=5, random_state=42),
        'gb_shallow': GradientBoostingRegressor(n_estimators=50, max_depth=2, learning_rate=0.03, random_state=42),
        'lr': LinearRegression(),
    }
    return master_dict.get(name, LinearRegression())

# ==============================================================================
# PILAR 3: OVERFITTING-PENALIZED SELECTION SCORE
# ==============================================================================
def compute_selection_score(test_r2, train_r2, lead_time):
    """
    Menghitung skor evaluasi turnamen dengan penalti terhadap gap generalisasi (train_R2 - test_R2)
    serta penalti ganda jika test_R2 bernilai negatif.
    Formula: Skor = test_R2 - lambda_gap * max(0, train_R2 - test_R2)
    """
    if test_r2 is None or np.isnan(test_r2):
        return -999.0

    # Bobot penalti gap meningkat seiring bertambahnya lead time
    if lead_time <= 3:
        lambda_gap = 0.15
    elif lead_time <= 6:
        lambda_gap = 0.35
    else:
        lambda_gap = 0.60

    gap = max(0.0, train_r2 - test_r2) if (train_r2 is not None and not np.isnan(train_r2)) else 0.0

    if test_r2 < 0:
        base_score = float(test_r2 * 2.0 - 1.0)
    else:
        base_score = float(test_r2)

    return float(base_score - (lambda_gap * gap))

# Struktur data penampung hasil evaluasi sementara
models = {}
evaluation_results = {}
all_evaluation_summary = []

# Konfigurasi Cross-Validation TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=5)

# Konfigurasi hyperparameter tuning untuk masing-masing algoritma regresi dasar
model_master_config = {
    'rf': (RandomForestRegressor(random_state=42, n_jobs=-1), {
        'max_depth': [5, 10],
        'n_estimators': [100, 200]
    }),
    'gb': (GradientBoostingRegressor(loss='absolute_error', random_state=42), {
        'max_depth': [3, 5],
        'learning_rate': [0.03, 0.05],
        'n_estimators': [100, 200]
    }),
    'xgb': (xgb.XGBRegressor(objective='reg:absoluteerror', tree_method='hist', random_state=42, subsample=0.7, colsample_bytree=0.7), {
        'max_depth': [3, 5],
        'learning_rate': [0.01, 0.05],
        'n_estimators': [100, 200]
    }),
    'lgb': (lgb.LGBMRegressor(objective='regression_l1', random_state=42, verbose=-1, subsample=0.7, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0), {
        'max_depth': [3, 5],
        'learning_rate': [0.01, 0.05],
        'n_estimators': [100, 200]
    }),
    'lgbm': (lgb.LGBMRegressor(objective='regression_l1', random_state=42, verbose=-1, subsample=0.7, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0), {
        'max_depth': [3, 5],
        'learning_rate': [0.01, 0.05],
        'n_estimators': [100, 200]
    }),
    'cat': (CatBoostRegressor(objective='MAE', random_state=42, verbose=0, l2_leaf_reg=3.0, loss_function='RMSE'), {
        'depth': [4, 6],
        'learning_rate': [0.05, 0.1],
        'iterations': [100, 200]
    }),
    'bag': (BaggingRegressor(random_state=42, n_jobs=-1), {
        'n_estimators': [50, 100],
        'max_samples': [0.8, 1.0]
    }),
    'ada': (AdaBoostRegressor(loss='exponential', random_state=42), {
        'n_estimators': [50, 100],
        'learning_rate': [0.05, 0.1]
    }),
    'lr': (LinearRegression(), {
        'fit_intercept': [True, False]
    })
}

# Target lead time: Hari t+1 hingga t+10 ke depan untuk sistem prakiraan 10-hari
active_lead_times = list(range(1, 11))
total_plots = len(active_lead_times)