"""Configuration settings for Met_ML GCM S2S Historical/Training Data Retrieval.

Integrates with the central Data Retrieval configuration in `Met_ML_Training/_0_Data_Retrieval/config.py`
to resolve dynamic `start_date`, `end_date`, and data storage directories (`_DATA_GCM_S2S`).
"""

import os
import sys
from pathlib import Path
from datetime import date, datetime
from typing import Optional, Union, List

# Dynamic Path Resolution
CURRENT_DIR = Path(__file__).resolve().parent
DATA_RETRIEVAL_DIR = CURRENT_DIR.parent
MET_ML_DIR = DATA_RETRIEVAL_DIR.parent
BASE_DIR = MET_ML_DIR.parent
ROOT_DIR = BASE_DIR


# Resolve Central Retrieval Config
try:
    from ..config import (
        START_DATE,
        END_DATE,
        START_DATE_STR,
        END_DATE_STR,
        DATA_GCM_S2S_DIR,
        GCM_S2S_RAW_DIR,
        GCM_S2S_PROC_DIR,
        LOGS_DIR,
    )
except (ImportError, ValueError):
    try:
        config_path = DATA_RETRIEVAL_DIR / "config.py"
        if config_path.exists():
            import importlib.util
            spec = importlib.util.spec_from_file_location("config", str(config_path))
            cfg = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cfg)
            START_DATE = cfg.START_DATE
            END_DATE = cfg.END_DATE
            START_DATE_STR = cfg.START_DATE_STR
            END_DATE_STR = cfg.END_DATE_STR
            DATA_GCM_S2S_DIR = cfg.DATA_GCM_S2S_DIR
            GCM_S2S_RAW_DIR = cfg.GCM_S2S_RAW_DIR
            GCM_S2S_PROC_DIR = cfg.GCM_S2S_PROC_DIR
            LOGS_DIR = cfg.LOGS_DIR
        else:
            DATA_GCM_S2S_DIR = MET_ML_DIR / "_DATASET_NEW" / "_DATA_GCM_S2S"
            GCM_S2S_RAW_DIR = DATA_GCM_S2S_DIR / "RAW"
            GCM_S2S_PROC_DIR = DATA_GCM_S2S_DIR / "PROCESSED"
            LOGS_DIR = DATA_RETRIEVAL_DIR / "logs"
            START_DATE = None
            END_DATE = None
            START_DATE_STR = None
            END_DATE_STR = None
    except Exception:
        DATA_GCM_S2S_DIR = MET_ML_DIR / "_DATASET_NEW" / "_DATA_GCM_S2S"
        GCM_S2S_RAW_DIR = DATA_GCM_S2S_DIR / "RAW"
        GCM_S2S_PROC_DIR = DATA_GCM_S2S_DIR / "PROCESSED"
        LOGS_DIR = DATA_RETRIEVAL_DIR / "logs"
        START_DATE = None
        END_DATE = None
        START_DATE_STR = None
        END_DATE_STR = None

# Storage paths
RAW_DIR = str(GCM_S2S_RAW_DIR)
PROC_DIR = str(GCM_S2S_PROC_DIR)
LOGS_PATH = str(LOGS_DIR)

# Baseline DL V0 dataset directory
v0_candidate = MET_ML_DIR / "_DATASET_V0" / "_DATASET_DL_V0" / "GCM S2S"
if v0_candidate.exists():
    DATASET_DL_V0_GCM_DIR = v0_candidate
else:
    DATASET_DL_V0_GCM_DIR = MET_ML_DIR / "_DATASET_DL_V0" / "GCM S2S"

os.makedirs(GCM_S2S_RAW_DIR, exist_ok=True)
os.makedirs(GCM_S2S_PROC_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)



# Load environment variables from .env if present
try:
    from ..env_loader import load_dotenv
    load_dotenv()
except (ImportError, ValueError):
    try:
        from env_loader import load_dotenv
        load_dotenv()
    except ImportError:
        pass

# ECMWF CDS API Credentials (100% dynamically loaded from .env)
EMAIL_API = os.getenv("CDS_API_EMAIL", os.getenv("EMAIL_API", ""))
API_URL = os.getenv("CDS_API_URL", os.getenv("API_URL", "https://ecds.ecmwf.int/api"))
KEY_API = os.getenv("CDS_API_KEY", os.getenv("KEY_API", ""))

if API_URL:
    os.environ["CDSAPI_URL"] = API_URL
if KEY_API:
    os.environ["CDSAPI_KEY"] = KEY_API
    try:
        cdsapirc_home = Path.home() / ".cdsapirc"
        if not cdsapirc_home.exists():
            cdsapirc_home.write_text(f"url: {API_URL}\nkey: {KEY_API}\n", encoding="utf-8")
            try:
                os.chmod(cdsapirc_home, 0o600)
            except Exception:
                pass
    except Exception:
        pass




# GCM S2S Models and Metadata
CONTROL_TYPE, PERTURBED_TYPE = 'control_forecast', 'perturbed_forecast'
ECMWF_CODE, JMA_CODE, KMA_CODE, NCEP_CODE = 'ecmwf', 'jma', 'kma', 'ncep' 
ECMWF_MEMBERS, JMA_MEMBERS, KMA_MEMBERS, NCEP_MEMBERS = 100, 4, 7, 15
ECMWF_STEPS, JMA_STEPS, KMA_STEPS, NCEP_STEPS = 1104, 816, 1440, 1056

# Spatial Bounding Box: [North, West, South, East]
AREA = [20, 85, -20, 150]  # Initial download area
INA_EXTENT = (95, -10, 125, 5)  # Indonesia subset extent [W, S, E, N]

# Variable codes
LEVEL_VAR_SURFACE = 'single_level'
PRECIP_VAR_CODE = 'total_precipitation'
T2M_VAR_CODE = '2_m_temperature'
D2M_VAR_CODE = '2_m_dewpoint_temperature'
SRDS_VAR_CODE = 'surface_solar_radiation_downwards'
TMIN_VAR_CODE = 'minimum_2m_temperature'
TMAX_VAR_CODE = 'maximum_2m_temperature'
WIND_VAR_CODE = '10m_wind_speed'
U10_VAR_CODE = '10m_u_component_of_wind'
V10_VAR_CODE = '10m_v_component_of_wind'

# Target variables list
DEFAULT_VARIABLES = ['PRECIP', 'SRDS', 'T2M', 'D2M', 'TMIN', 'TMAX', 'WIND']
DEFAULT_MODELS = ['JMA', 'KMA', 'ECMWF']

# Checkpoint State Tracker
DEFAULT_PROGRESS_FILE = DATA_GCM_S2S_DIR / "gcms2s_progress.json"
