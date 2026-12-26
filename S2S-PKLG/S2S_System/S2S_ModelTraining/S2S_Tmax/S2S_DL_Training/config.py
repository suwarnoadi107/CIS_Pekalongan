import os
from pathlib import Path

# Base project resolution
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

# Centralized S2S_DataTraining resolution
SYSTEM_ROOT = PROJECT_ROOT.parent.parent
DATA_TRAINING_DIR = SYSTEM_ROOT / "S2S_DataTraining"

# Dataset paths: Prioritize S2S_DataTraining single source of truth
if DATA_TRAINING_DIR.exists():
    GCM_PROCESSED_DIR = DATA_TRAINING_DIR / "GCM_S2S" / "PROCESSED"
    TOPO_DIR = DATA_TRAINING_DIR / "Topography"
    PKLG_DATA_DIR = DATA_TRAINING_DIR / "Ground_Truth"
    V0_DATASET_DIR = DATA_TRAINING_DIR / "Dataset_V0" / "_DATASET_DL_V0"
else:
    DATASET_NEW_DIR = PROJECT_ROOT / "Met_ML_Training" / "_DATASET_NEW"
    PKLG_DATA_DIR = DATASET_NEW_DIR / "_PKLG_DATA"
    GCM_PROCESSED_DIR = DATASET_NEW_DIR / "_DATA_GCM_S2S" / "PROCESSED"
    TOPO_DIR = DATASET_NEW_DIR / "_DATA_TOPO"
    V0_DATASET_DIR = PROJECT_ROOT / "Met_ML_Training" / "_DATASET_V0" / "_DATASET_DL_V0"

WIN_DATASET_DIR = Path("C:/Users/adwar/Downloads/S2S-PKLG/Dataset")

# Base Data Path resolution
if PKLG_DATA_DIR.exists():
    BASE_DATA_PATH = str(PKLG_DATA_DIR)
elif V0_DATASET_DIR.exists():
    BASE_DATA_PATH = str(V0_DATASET_DIR)
elif WIN_DATASET_DIR.exists():
    BASE_DATA_PATH = str(WIN_DATASET_DIR)
else:
    BASE_DATA_PATH = str(PKLG_DATA_DIR)

# GCM S2S Folder Path resolution
if GCM_PROCESSED_DIR.exists():
    GCM_DATA_PATH = str(GCM_PROCESSED_DIR)
    GCM_FOLDER = str(GCM_PROCESSED_DIR)
elif (V0_DATASET_DIR / "GCM S2S").exists():
    GCM_DATA_PATH = str(V0_DATASET_DIR / "GCM S2S")
    GCM_FOLDER = "GCM S2S"
else:
    GCM_DATA_PATH = str(GCM_PROCESSED_DIR)
    GCM_FOLDER = str(GCM_PROCESSED_DIR)

# Output Paths for Model artifacts
MODEL_ROOT_PATH = PROJECT_ROOT / "MODEL"
BASE_LOADER_PATH = str(MODEL_ROOT_PATH / "DataLoader")
BASE_VIZ_PATH = str(MODEL_ROOT_PATH / "Visualization")
BASE_MOD_PATH = str(MODEL_ROOT_PATH / "Model")
BASE_MST_PATH = str(MODEL_ROOT_PATH / "MeanStd")

# Ensure required MODEL directories exist
for _d in [MODEL_ROOT_PATH, Path(BASE_LOADER_PATH), Path(BASE_VIZ_PATH), Path(BASE_MOD_PATH), Path(BASE_MST_PATH)]:
    _d.mkdir(parents=True, exist_ok=True)

# Ground Truth Dataset Configuration
pekalongan_blending_grid = 'pekalongan_1km.nc'
pekalongan_interpolasi = 'blend.parquet' if (PKLG_DATA_DIR / 'blend.parquet').exists() else 'pekalongan_interpolasi.parquet'

# Topographic DEM Configuration
if (TOPO_DIR / 'DEM_SRTM_30m_Jawa_Bali.tif').exists():
    pekalongan_dem = str(TOPO_DIR / 'DEM_SRTM_30m_Jawa_Bali.tif')
elif (V0_DATASET_DIR / 'DEM_SRTM_30m_Jawa_Bali.tif').exists():
    pekalongan_dem = str(V0_DATASET_DIR / 'DEM_SRTM_30m_Jawa_Bali.tif')
else:
    pekalongan_dem = 'DEM_SRTM_30m_Jawa_Bali.tif'

# Preprocess Data Setting
DAY_SKIP = 29                     # Aligning input and target data dates/times, downscale to t+1
SEQUENCE_LENGTH = 1               # Set 1 because it isn't sequence
LOW_GRID = 5; FINE_GRID = 60      # Resolution of LR and HR

PRIMARY_VAR = 't2m'                   # GCM S2S coarse predictor variable ('t2m'), target predictant is 'tmax_corr'
CONTROL_INCLUDE = True            # Include GCM Control in model training
PERTURBED_INCLUDE = True          # Include GCM Perturbed in model training
MEMBER_VALUE = None               # Set the members value for model training

MULTI_VAR = True                  # Add the member of GCM as variable input
TEMP_ENCODE = True                # Add sin/cos value of julian date as variable input
IS_TERRAIN = True                 # Add terrain DEM as variable input (Topography for temperature)
NON_VAR_PRECIP = True             # Add auxiliary variable input (srds)
VAR_LIST = ['srds']               # Auxiliary variables: Surface solar radiation only (no precip, no d2m)

Z_SCORE = True                    # Apply Z-score normalization in temperature
BATCH_SIZE_NUM = 32               # Batch Size for KMA & JMA
BATCH_SIZE_ECMWF = 128            # Accelerated Batch Size for 100-member ECMWF
AUGMENTATION = False              # Apply augmentation to the data

# SET MODEL AND TRAINING PARAMETER
ATTENTION_MECHANISM = True                          # Apply attention mechanism in default mode
PIXEL_SHUFFLE = False                               # Apply pixel shuffle mechanism

NUM_IN_CHANNELS = 2 if TEMP_ENCODE == False else 4  # Base channels: t2m, member, sin_doy, cos_doy
if NON_VAR_PRECIP == True:
  NUM_IN_CHANNELS += len(VAR_LIST)                  # Add auxiliary channel (srds) -> Total = 5

NUM_OUT_CHANNELS = 1                                # Set the number of channels/variables output
UPSCALE_FACTOR = (2, 2, 3)                          # Upscale factor/scale value

LOSS_FUNCTION = 'MAE+SSIM'                          # Combined MAE and SSIM loss for temperature
EPOCH_NUMBER = 1000                                # Set the maximum of epochs
PATIENCE = 20                                       # Set the number of patience before model stops
LR_RATE = 1e-4                                      # Set the learning rate value
