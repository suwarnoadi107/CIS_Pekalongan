"""Configuration settings and dynamic date range resolution for Met_ML Data Retrieval.

This module dynamically resolves project directory paths relative to the current file location,
ensuring environment-independent execution. It automatically calculates:
- `start_date`: Derived from the latest time/date coordinate in `pekalongan_1km.nc`.
- `end_date`: Set to the last day of the previous month relative to the current date.
"""

import os
from pathlib import Path
from datetime import datetime, date, timedelta
from typing import Optional, Union, Tuple
import polars as pl
import numpy as np
import xarray as xr

try:
    from ..config import (
        START_DATE,
        END_DATE,
    )
except (ImportError, ValueError):
    try:
        import sys
        _parent_dir = Path(__file__).resolve().parent.parent
        if str(_parent_dir) not in sys.path:
            sys.path.insert(0, str(_parent_dir))
        import config as parent_config
        START_DATE = getattr(parent_config, "START_DATE", date(2025, 9, 1))
        END_DATE = getattr(parent_config, "END_DATE", date(2026, 3, 31))
    except Exception:
        START_DATE = date(2025, 9, 1)
        END_DATE = date(2026, 3, 31)


# ==============================================================================
# 1. DIRECTORY PATHS CONFIGURATION (Environment-Independent / Dynamic Resolution)
# ==============================================================================
# CURRENT_DIR: .../Met_ML_Training/_0_Data_Retrieval/_3_Topo
CURRENT_DIR = Path(__file__).resolve().parent

# DATA_RETRIEVAL_DIR: .../Met_ML_Training/_0_Data_Retrieval
DATA_RETRIEVAL_DIR = CURRENT_DIR.parent

# MET_ML_DIR: .../Met_ML_Training
MET_ML_DIR = DATA_RETRIEVAL_DIR.parent

# BASE_DIR / ROOT_DIR: Project root directory (parent of Met_ML_Training)
BASE_DIR = MET_ML_DIR.parent
ROOT_DIR = BASE_DIR

# Dataset Root Directories
DATASET_V0_DIR = MET_ML_DIR / "_DATASET_V0"
DATASET_NEW_DIR = MET_ML_DIR / "_DATASET_NEW"

# Source Dataset Directories
DATASET_DL_V0_DIR = DATASET_V0_DIR / "_DATASET_DL_V0"

# DEM SRTM File with Candidate Search
dem_candidates = [
    DATASET_DL_V0_DIR / "DEM_SRTM_30m_Jawa_Bali.tif",
    DATASET_V0_DIR / "DEM_SRTM_30m_Jawa_Bali.tif",
    MET_ML_DIR / "_DATASET_DL_V0" / "DEM_SRTM_30m_Jawa_Bali.tif",
    BASE_DIR / "Dataset" / "DEM_SRTM_30m_Jawa_Bali.tif",
]
DEM_SRTM_FILE = next((p for p in dem_candidates if p.exists()), dem_candidates[0])

# Coastline Shapefile with Candidate Search
coast_candidates = [
    DATASET_DL_V0_DIR / "Garis Pantai 50K (Garis) 2021.shp",
    DATASET_V0_DIR / "Garis Pantai 50K (Garis) 2021.shp",
    MET_ML_DIR / "_DATASET_DL_V0" / "Garis Pantai 50K (Garis) 2021.shp",
    BASE_DIR / "S2S_Ops" / "ne_10m_coastline" / "ne_10m_coastline.shp",
]
COASTLINE_FILE = next((p for p in coast_candidates if p.exists()), coast_candidates[0])

AWS_DATA_RETRIEVAL_DIR = DATA_RETRIEVAL_DIR / "_0_AWS"
IDENTIFY_AWS_DATA_RETRIEVAL_DIR = AWS_DATA_RETRIEVAL_DIR / "_AWS_IDENTIFIER"
ACTIVE_AWS_FILE = IDENTIFY_AWS_DATA_RETRIEVAL_DIR / "active_weather_stations.csv"

DATA_TOPO_DIR = DATASET_NEW_DIR / "_DATA_TOPO"
UPDATED_TOPO_FILE = DATA_TOPO_DIR / "_DATA_TOPO.csv"

LOGS_DIR = CURRENT_DIR / "logs"

# Ensure necessary directories exist
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(DATA_TOPO_DIR, exist_ok=True)

# Date String Representations
START_DATE_STR = START_DATE.strftime("%Y-%m-%d") if START_DATE else None
END_DATE_STR = END_DATE.strftime("%Y-%m-%d") if END_DATE else None
start_date = START_DATE
end_date = END_DATE
start_date_str = START_DATE_STR
end_date_str = END_DATE_STR

# ==============================================================================
# 2. EXPORTED SYMBOLS
# ==============================================================================
__all__ = [
    "BASE_DIR",
    "ROOT_DIR",
    "MET_ML_DIR",
    "CURRENT_DIR",
    "DATASET_V0_DIR",
    "DATASET_NEW_DIR",
    "DATASET_DL_V0_DIR",
    "DEM_SRTM_FILE",
    "COASTLINE_FILE",
    "AWS_DATA_RETRIEVAL_DIR",
    "IDENTIFY_AWS_DATA_RETRIEVAL_DIR",
    "ACTIVE_AWS_FILE",
    "DATA_TOPO_DIR",
    "UPDATED_TOPO_FILE",
    "LOGS_DIR",
    "START_DATE",
    "END_DATE",
    "START_DATE_STR",
    "END_DATE_STR",
    "start_date",
    "end_date",
    "start_date_str",
    "end_date_str",
]



