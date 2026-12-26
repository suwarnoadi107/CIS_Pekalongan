#!/usr/bin/env python3
"""
Setup and configure all variable operational modules in S2S_Operational/Predict.
Ensures every variable points directly to S2S_Operational/Output/<Variable>/ for HRES downscaled outputs
and S2S_ModelTraining/S2S_<Variable>/MODEL/ for trained weights and normalization parameters.
"""

import os
from pathlib import Path

OPERATIONAL_ROOT = Path(__file__).resolve().parent
PREDICT_ROOT = OPERATIONAL_ROOT / "Predict"
SYSTEM_ROOT = OPERATIONAL_ROOT.parent

VARS_CONFIG = {
    "Precip": {
        "primary_var": "precip",
        "var_key": "precip",
        "is_precip": True,
        "is_terrain": True,
        "non_var_precip": True,
        "var_list": ["t2m", "d2m", "srds"],
        "model_subsystem": "S2S_Precip",
        "thresholds": [0, 1, 2.5, 10, 20, 50, 100],
    },
    "Tavg": {
        "primary_var": "t2m",
        "var_key": "t2m",
        "is_precip": False,
        "is_terrain": True,
        "non_var_precip": True,
        "var_list": ["srds"],
        "model_subsystem": "S2S_Tavg",
        "thresholds": [22, 24, 26, 28, 30, 32],
    },
    "Tmin": {
        "primary_var": "mn2t",
        "var_key": "mn2t",
        "is_precip": False,
        "is_terrain": True,
        "non_var_precip": True,
        "var_list": ["srds"],
        "model_subsystem": "S2S_Tmin",
        "thresholds": [18, 20, 22, 24, 26],
    },
    "Tmax": {
        "primary_var": "mx2t",
        "var_key": "mx2t",
        "is_precip": False,
        "is_terrain": True,
        "non_var_precip": True,
        "var_list": ["srds"],
        "model_subsystem": "S2S_Tmax",
        "thresholds": [28, 30, 32, 34, 36, 38],
    },
    "D2M": {
        "primary_var": "d2m",
        "var_key": "d2m",
        "is_precip": False,
        "is_terrain": True,
        "non_var_precip": True,
        "var_list": ["t2m", "srds"],
        "model_subsystem": "S2S_D2M",
        "thresholds": [20, 22, 24, 26, 28, 30],
    },
    "SSRD": {
        "primary_var": "srds",
        "var_key": "srds",
        "is_precip": False,
        "is_terrain": True,
        "non_var_precip": True,
        "var_list": ["t2m", "d2m"],
        "model_subsystem": "S2S_SSRD",
        "thresholds": [50, 100, 150, 200, 250, 300],
    },
    "Wind": {
        "primary_var": "wind",
        "var_key": "wind",
        "is_precip": False,
        "is_terrain": True,
        "non_var_precip": True,
        "var_list": ["srds"],
        "model_subsystem": "S2S_Wind",
        "thresholds": [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0],
    },
}


def setup_downscale_config(var_name: str, meta: dict):
    downscale_dir = PREDICT_ROOT / var_name / "GCM_S2S_Downscale"
    downscale_dir.mkdir(parents=True, exist_ok=True)
    config_file = downscale_dir / "config.py"

    content = f'''"""Configuration parameters for GCM S2S spatial downscaling module ({var_name}).
Centralized inside S2S_Operational/Predict/{var_name}, saving HRES output directly to S2S_Operational/Output/{var_name}/
"""

from .modul import *
from pathlib import Path
import os

# Base paths
parent_path = Path(__file__).resolve().parent
current_path = parent_path.parent
predict_dir = current_path.parent
operational_root = predict_dir.parent
system_root = operational_root.parent

_dem_tif = system_root / "S2S_DataTraining" / "Topography" / "DEM_SRTM_30m_Jawa_Bali.tif"
if not _dem_tif.exists():
    _dem_tif = predict_dir / "Shared" / "Dataset" / "_DATA_TOPO.parquet"
DEM_PATH = str(_dem_tif)

_pulling_proc = operational_root / "Pulling" / "PROCESSED"
_data_training_proc = system_root / "S2S_DataTraining" / "GCM_S2S" / "PROCESSED"
if _pulling_proc.exists():
    PATH_INPUT = str(_pulling_proc)
elif _data_training_proc.exists():
    PATH_INPUT = str(_data_training_proc)
else:
    PATH_INPUT = str(_pulling_proc)
pekalongan_dem = "DEM_SRTM_30m_Jawa_Bali.tif"

BASE_S2S_PATH = current_path
PROCESS_PATH = PATH_INPUT

# Centralized HRES Output: Stored strictly in S2S_Operational/Output/{var_name}/
OUTPUT_ROOT = operational_root / "Output" / "{var_name}"
HRES_PATH = str(OUTPUT_ROOT)
os.makedirs(HRES_PATH, exist_ok=True)

LOGS_PATH = str(parent_path / "logs")
os.makedirs(LOGS_PATH, exist_ok=True)

# Preprocess Data Setting (Prioritas: S2S_Ops/Predict MeanStd -> Fallback: S2S_ModelTraining MeanStd)
_ops_meanstd_dir = parent_path / "MeanStd"
_training_meanstd_dir = system_root / "S2S_ModelTraining" / f"S2S_{var_name}" / "MODEL" / "MeanStd"
if (_ops_meanstd_dir / "normalization_registry.parquet").exists():
    MEAN_STD_PATH = str(_ops_meanstd_dir)
elif _training_meanstd_dir.exists():
    MEAN_STD_PATH = str(_training_meanstd_dir)
else:
    MEAN_STD_PATH = str(_ops_meanstd_dir)
MEAN_STD_PAR = True

SEQUENCE_LENGTH = 1
LOW_GRID = 5
FINE_GRID = 60

CONTROL_INCLUDE = True
PERTURBED_INCLUDE = True
MEMBER_VALUE = None

MULTI_VAR = True
TEMP_ENCODE = True
IS_TERRAIN = {meta["is_terrain"]}
PRIMARY_VAR = "{meta["primary_var"]}"
NON_VAR_PRECIP = {meta["non_var_precip"]}
VAR_LIST = {meta["var_list"]}

Z_SCORE = True
BATCH_SIZE_NUM = 32
AUGMENTATION = False

# Model path (Prioritas: S2S_Ops/Predict Model terverifikasi -> Fallback: S2S_ModelTraining Model)
_ops_model_dir = parent_path / "Model"
_training_model_dir = system_root / "S2S_ModelTraining" / f"S2S_{var_name}" / "MODEL" / "Model"
if not _training_model_dir.exists():
    _training_model_dir = system_root / "S2S_ModelTraining" / "{var_name}" / "MODEL" / "Model"
if _ops_model_dir.exists() and len(list(_ops_model_dir.glob("srdrn_*.pth"))) >= 102:
    MODEL_PATH = str(_ops_model_dir)
else:
    MODEL_PATH = str(_training_model_dir)
ATTENTION_MECHANISM = True
PIXEL_SHUFFLE = False

NUM_IN_CHANNELS = 2 if TEMP_ENCODE == False else 4
if NON_VAR_PRECIP:
    NUM_IN_CHANNELS += len(VAR_LIST)

NUM_OUT_CHANNELS = 1
NUM_RES_BLOCK = 16
UPSCALE_FACTOR = (2, 2, 3)

RETENTION_DAYS = 90
LATENCY_PULLING_DAYS = 3
'''
    config_file.write_text(content)
    print(f"[✓] Configured {var_name} downscale config -> {config_file}")


def setup_product_config(var_name: str, meta: dict):
    product_dir = PREDICT_ROOT / var_name / "GCM_S2S_Product"
    product_dir.mkdir(parents=True, exist_ok=True)
    config_file = product_dir / "config.py"

    content = f'''"""Configuration parameters for GCM S2S product generation module ({var_name}).
Centralized inside S2S_Operational/Predict/{var_name}.
"""

from .modul import *
from pathlib import Path
import os

parent_path = Path(__file__).resolve().parent
current_path = parent_path.parent
predict_dir = current_path.parent
operational_root = predict_dir.parent

# Centralized Input & Output (Flat, non-layered)
PATH_INPUT = str(operational_root / "Output" / "{var_name}")
PRODUCT_PATH = str(operational_root / "Output" / "{var_name}")
os.makedirs(PRODUCT_PATH, exist_ok=True)

LOGS_PATH = str(parent_path / "logs")
os.makedirs(LOGS_PATH, exist_ok=True)
LOCAL_EXTRACTION = str(parent_path / "aws_pekal.csv")

THRESHOLD_PROB = {meta["thresholds"]}
RETENTION_DAYS = 90
LATENCY_PULLING_DAYS = 3

VAR_NAME = "{var_name}"
VAR_KEY = "{meta["var_key"]}"
IS_PRECIP = {meta["is_precip"]}
'''
    config_file.write_text(content)
    print(f"[✓] Configured {var_name} product config -> {config_file}")


def main():
    print("=== Configuring S2S_Operational/Predict Modules ===")
    for var, meta in VARS_CONFIG.items():
        setup_downscale_config(var, meta)
        setup_product_config(var, meta)
    print("=== Done configuring Predict modules ===")


if __name__ == "__main__":
    main()
