"""
Package: _2_Precip_Correction_ML_Model
--------------------------------------
Modul Machine Learning untuk Koreksi Bias Curah Hujan Harian (Precipitation Correction)
pada Sistem Prediksi Iklim S2S Kabupaten Pekalongan.

Fitur & Pipeline:
- Standarisasi Fitur & Min-Max Scaling setelah Log-Scale (log_val = 0.01).
- Seleksi Kombinasi Base Model Backward Elimination StackingRegressor (MLP).
- Evaluasi Diagnostik Komprehensif (Scatter 1:1, Baseline MSWEP/CHIRPS, Residual Histogram, Time Series).
- Pembanding Versi Model Otomatis & Promosi ke `best_model_precip/`.
"""

from .model_config import (
    MODEL_RESULT_FOLDER,
    DEFAULT_DATA_PATH,
    DEFAULT_PKLG_GRID_PATH,
    DEFAULT_PKLG_PRECIP_CORRECTED_PATH,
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
    kfold_cv
)

from .base_model_selection import PrecipModelSelector
from .best_model_training import PrecipModelFullTrain
from .model_comparator import PrecipModelVersionComparator
from .main import run_pipeline

__all__ = [
    "MODEL_RESULT_FOLDER",
    "DEFAULT_DATA_PATH",
    "DEFAULT_PKLG_GRID_PATH",
    "DEFAULT_PKLG_PRECIP_CORRECTED_PATH",
    "PREDICTORS",
    "PREDICTAND",
    "LOG_VAL",
    "COLS_TO_LOG",
    "COLS_TO_SCALE",
    "UNSCALED_COLS",
    "log_scale",
    "inv_log_scale",
    "PrecipDataTransformer",
    "PrecipPredictorWrapper",
    "base_models_pool",
    "mlp",
    "kfold_cv",
    "PrecipModelSelector",
    "PrecipModelFullTrain",
    "PrecipModelVersionComparator",
    "run_pipeline"
]
