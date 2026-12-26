"""Configuration parameters for GCM S2S spatial downscaling module (Precip).
Centralized inside S2S_Operational/Predict/Precip, saving HRES output directly to S2S_Operational/Output/Precip/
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

# Centralized HRES Output: Stored strictly in S2S_Operational/Output/Precip/
OUTPUT_ROOT = operational_root / "Output" / "Precip"
HRES_PATH = str(OUTPUT_ROOT)
os.makedirs(HRES_PATH, exist_ok=True)

LOGS_PATH = str(parent_path / "logs")
os.makedirs(LOGS_PATH, exist_ok=True)

# Preprocess Data Setting (Prioritas: S2S_Ops/Predict MeanStd -> Fallback: S2S_ModelTraining MeanStd)
_ops_meanstd_dir = parent_path / "MeanStd"
_training_meanstd_dir = system_root / "S2S_ModelTraining" / f"S2S_Precip" / "MODEL" / "MeanStd"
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
IS_TERRAIN = True
PRIMARY_VAR = "precip"
NON_VAR_PRECIP = True
VAR_LIST = ['t2m', 'd2m', 'srds']

Z_SCORE = True
BATCH_SIZE_NUM = 32
AUGMENTATION = False

# Model path (Prioritas: S2S_Ops/Predict Model terverifikasi -> Fallback: S2S_ModelTraining Model)
_ops_model_dir = parent_path / "Model"
_training_model_dir = system_root / "S2S_ModelTraining" / f"S2S_Precip" / "MODEL" / "Model"
if not _training_model_dir.exists():
    _training_model_dir = system_root / "S2S_ModelTraining" / "Precip" / "MODEL" / "Model"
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
