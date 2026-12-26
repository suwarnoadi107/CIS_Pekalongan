"""Configuration settings and paths for CHIRPS Reanalysis Data Retrieval.

This module dynamically resolves paths for CHIRPS raster downloading, clipping to the
target Central Java / Pekalongan domain, and converting to NetCDF.
"""

import os
import sys
from pathlib import Path
from datetime import datetime, date, timedelta
from typing import Optional, Union, Tuple

# Dynamic parent resolution
CURRENT_DIR = Path(__file__).resolve().parent
REANALYSIS_DIR = CURRENT_DIR.parent
DATA_RETRIEVAL_DIR = REANALYSIS_DIR.parent
MET_ML_DIR = DATA_RETRIEVAL_DIR.parent
BASE_DIR = MET_ML_DIR.parent
ROOT_DIR = BASE_DIR

# Import dynamic START_DATE and END_DATE from _0_Data_Retrieval.config
try:
    from ...config import START_DATE, END_DATE
except (ImportError, ValueError):
    try:
        if str(DATA_RETRIEVAL_DIR) not in sys.path:
            sys.path.insert(0, str(DATA_RETRIEVAL_DIR))
        from config import START_DATE, END_DATE
    except Exception:
        START_DATE = date(2025, 9, 30)
        END_DATE = date(2026, 7, 31)

# Dataset Storage Directories
DATASET_NEW_DIR = MET_ML_DIR / "_DATASET_NEW"
CHIRPS_NEW_DIR = DATASET_NEW_DIR / "_DATA_CHIRPS"
CHIRPS_RAW_DIR = CHIRPS_NEW_DIR / "RAW"
CHIRPS_PROCESSED_DIR = CHIRPS_NEW_DIR / "PROCESSED"
LOGS_DIR = CURRENT_DIR / "logs"

# Ensure directories exist
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(CHIRPS_NEW_DIR, exist_ok=True)
os.makedirs(CHIRPS_RAW_DIR, exist_ok=True)
os.makedirs(CHIRPS_PROCESSED_DIR, exist_ok=True)

# Geographic Domain (Java Island Extent)
# Format: (lon_min, lat_min, lon_max, lat_max)
JAVA_EXTENT: Tuple[float, float, float, float] = (103.235, -9.2, 116.63, -4.283)
CENTRAL_JAVA_EXTENT = JAVA_EXTENT


# Base URL Endpoints for CHIRPS products
CHIRP_V3_URL_TEMPLATE = "https://data.chc.ucsb.edu/products/CHIRP-v3.0/daily/global/tifs/{year}/chirp-v3.0.{year}.{month:02d}.{day:02d}.tif"
CHIRPS_V2_URL_TEMPLATE = "https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_daily/tifs/p05/{year}/chirps-v2.0.{year}.{month:02d}.{day:02d}.tif.gz"
CHIRPS_V2_PRELIM_URL_TEMPLATE = "https://data.chc.ucsb.edu/products/CHIRPS-2.0/prelim/global_daily/tifs/p05/{year}/chirps-v2.0.{year}.{month:02d}.{day:02d}.tif.gz"

# Date string helpers
START_DATE_STR = START_DATE.strftime("%Y-%m-%d") if START_DATE else None
END_DATE_STR = END_DATE.strftime("%Y-%m-%d") if END_DATE else None
start_date = START_DATE
end_date = END_DATE
start_date_str = START_DATE_STR
end_date_str = END_DATE_STR

__all__ = [
    "BASE_DIR",
    "ROOT_DIR",
    "MET_ML_DIR",
    "DATA_RETRIEVAL_DIR",
    "REANALYSIS_DIR",
    "CURRENT_DIR",
    "DATASET_NEW_DIR",
    "CHIRPS_NEW_DIR",
    "CHIRPS_RAW_DIR",
    "CHIRPS_PROCESSED_DIR",
    "LOGS_DIR",
    "CENTRAL_JAVA_EXTENT",
    "CHIRP_V3_URL_TEMPLATE",
    "CHIRPS_V2_URL_TEMPLATE",
    "CHIRPS_V2_PRELIM_URL_TEMPLATE",
    "START_DATE",
    "END_DATE",
    "START_DATE_STR",
    "END_DATE_STR",
    "start_date",
    "end_date",
    "start_date_str",
    "end_date_str",
]
