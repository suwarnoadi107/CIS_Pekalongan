"""
================================================================================
🌟 S2S BEST MODEL SELECTION - CONFIGURATION MODULE
================================================================================
Konfigurasi terpusat untuk benchmarking, seleksi model terbaik, dan manajemen
pencadangan (backup / archival) antara model hasil pelatihan (MODEL/) dan model
operasional aktif (S2S_Ops/GCM_S2S_Downscale/).
Mendukung multi-variabel otomatis (Precip, Tavg, Tmin, Tmax, D2M, SSRD, Wind).
"""

import os
from pathlib import Path
from typing import List, Dict, Any

# Root Resolution
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
VAR_NAME = PROJECT_ROOT.name.replace("S2S_", "")

# Input/Candidate Model Paths (Newly Trained DL Models)
MODEL_ROOT_PATH = PROJECT_ROOT / "MODEL"
MODEL_DIR = MODEL_ROOT_PATH / "Model"
MEANSTD_DIR = MODEL_ROOT_PATH / "MeanStd"
VIZ_DIR = MODEL_ROOT_PATH / "Visualization"
LOADER_DIR = MODEL_ROOT_PATH / "DataLoader"

# Centralized Backup & Archive Directory
LAST_VERSION_DIR = MODEL_ROOT_PATH / "Last_Version"
LAST_VERSION_MODEL_DIR = LAST_VERSION_DIR / "Model"
LAST_VERSION_MEANSTD_DIR = LAST_VERSION_DIR / "MeanStd"
LAST_VERSION_VIZ_DIR = LAST_VERSION_DIR / "Visualization"
LAST_VERSION_LOADER_DIR = LAST_VERSION_DIR / "DataLoader"

# Active Operational Paths (S2S_Ops Downscaling Engine)
OPS_ROOT = PROJECT_ROOT / "S2S_Ops"
OPS_DOWNSCALE_DIR = OPS_ROOT / "GCM_S2S_Downscale"
OPS_MODEL_DIR = OPS_DOWNSCALE_DIR / "Model"
OPS_MEANSTD_DIR = OPS_DOWNSCALE_DIR / "MeanStd"

# Target GCMs and Step Range
DEFAULT_GCMS = ["ECMWF", "JMA", "KMA"]
DEFAULT_STEP_START = 1
DEFAULT_STEP_END = 34

# Variable Specific Configurations
IS_PRECIP = VAR_NAME == "Precip"
PRIMARY_MEANSTD_PREFIX = "Precip" if IS_PRECIP else VAR_NAME
PRECIP_THRESHOLDS = [1.0, 2.5, 10.0, 20.0, 50.0, 100.0] if IS_PRECIP else []

# Continuous Metrics Direction (True if Higher is Better, False if Lower is Better)
METRIC_DIRECTIONS: Dict[str, bool] = {
    "RMSE": False,  # Lower is better
    "MAE": False,   # Lower is better
    "CC": True,     # Higher is better
    "R2": True,     # Higher is better
    "KGE": True,    # Higher is better
    "Accuracy": True,
    "POD": True,
    "FAR": False,   # Lower is better
    "CSI": True,
    "ETS": True,
    "FSS": True,
}

# Metric Weights for Composite Score Calculation
if IS_PRECIP:
    # Precip: 50% Continuous, 50% Categorical/Extreme Detection
    METRIC_WEIGHTS: Dict[str, float] = {
        "RMSE": 0.15,
        "MAE": 0.10,
        "CC": 0.10,
        "R2": 0.10,
        "KGE": 0.05,
        "CSI": 0.20,
        "ETS": 0.10,
        "POD": 0.10,
        "FAR": 0.10,
    }
else:
    # Non-Precip Continuous: 100% Continuous
    METRIC_WEIGHTS: Dict[str, float] = {
        "RMSE": 0.30,
        "MAE": 0.25,
        "CC": 0.20,
        "R2": 0.15,
        "KGE": 0.10,
    }

# Minimum composite improvement threshold to justify model replacement (0.0 = any improvement)
MIN_IMPROVEMENT_THRESHOLD = 0.0

# Ensure essential directories exist
for _d in [
    MODEL_ROOT_PATH,
    MODEL_DIR,
    MEANSTD_DIR,
    VIZ_DIR,
    LOADER_DIR,
    LAST_VERSION_DIR,
    LAST_VERSION_MODEL_DIR,
    LAST_VERSION_MEANSTD_DIR,
    LAST_VERSION_VIZ_DIR,
    LAST_VERSION_LOADER_DIR,
    OPS_MODEL_DIR,
    OPS_MEANSTD_DIR,
]:
    _d.mkdir(parents=True, exist_ok=True)
