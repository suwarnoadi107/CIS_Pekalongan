"""Configuration settings for ERA5 Zarr retrieval from EarthDataHub."""

import os
import sys
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, Tuple

# Base Directory Resolution
CURRENT_DIR = Path(__file__).resolve().parent
REANALYSIS_DIR = CURRENT_DIR.parent
DATA_RETRIEVAL_DIR = REANALYSIS_DIR.parent
MET_ML_DIR = DATA_RETRIEVAL_DIR.parent
ROOT_DIR = MET_ML_DIR.parent
BASE_DIR = ROOT_DIR

# Shared datasets
DATASET_V0_DIR = MET_ML_DIR / "_DATASET_V0"
DATASET_NEW_DIR = MET_ML_DIR / "_DATASET_NEW"

# ERA5 target storage paths
ERA5_NEW_DIR = DATASET_NEW_DIR / "_DATA_ERA5"
ERA5_RAW_DIR = ERA5_NEW_DIR / "RAW"
ERA5_PROCESSED_DIR = ERA5_NEW_DIR / "PROCESSED"
LOGS_DIR = CURRENT_DIR / "logs"
CACHE_DIR = CURRENT_DIR / ".cache"
CHUNKS_CACHE_DIR = CACHE_DIR / "chunks"

# Ensure directories exist
os.makedirs(ERA5_NEW_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(CHUNKS_CACHE_DIR, exist_ok=True)

# EarthDataHub ERA5 Zarr Endpoint & Credentials
EDH_BASE_URL = "https://data.earthdatahub.destine.eu/era5/era5-single-levels-atmosphere-v0.zarr"

def get_api_datahub_key() -> str:
    """Load API_DATAHUB token dynamically from environment or .env files."""
    key = os.getenv("API_DATAHUB")
    if key:
        return key.strip().strip("'\"")

    cand_env_files = [
        CURRENT_DIR / ".env",
        MET_ML_DIR / ".env",
        ROOT_DIR / ".env",
        ROOT_DIR.parents[1] / ".env",                  # S2S_System/.env
        ROOT_DIR.parents[2] / "ERA5-ZARR" / ".env",    # S2S-PKLG/ERA5-ZARR/.env
        ROOT_DIR.parents[2] / ".env",                  # S2S-PKLG/.env
        ROOT_DIR.parents[3] / ".env",                  # CIS_Pekalongan/.env
    ]
    for p in cand_env_files:
        if p.exists() and p.is_file():
            try:
                for line in p.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line.startswith("API_DATAHUB="):
                        val = line.split("=", 1)[1].strip().strip("'\"")
                        if val:
                            os.environ["API_DATAHUB"] = val
                            return val
            except Exception:
                pass
    return ""

API_DATAHUB = get_api_datahub_key()

# Geographic Domain (Java Island Extent - identical to MSWX)
# Format: (lon_min, lat_min, lon_max, lat_max)
JAVA_EXTENT: Tuple[float, float, float, float] = (103.235, -9.2, 116.63, -4.283)
CENTRAL_JAVA_EXTENT = JAVA_EXTENT

# ERA5 0.25-degree Global Grid Slicing Constants
LAT_INDEX_START = 377
LAT_INDEX_END = 398
LON_INDEX_START = 413
LON_INDEX_END = 467

# Zarr Chunking Constants
TIME_CHUNK_SIZE = 1080
LAT_CHUNK_SIZE = 60
LON_CHUNK_SIZE = 60
REFERENCE_EPOCH = datetime(1940, 1, 1, 0, 0, 0)

# Dynamic Retrieval Date Range
try:
    if str(DATA_RETRIEVAL_DIR) not in sys.path:
        sys.path.insert(0, str(DATA_RETRIEVAL_DIR))
    from config import START_DATE, END_DATE, START_DATE_STR, END_DATE_STR, get_retrieval_date_range
except Exception:
    START_DATE = date(2025, 9, 30)
    _today = date.today()
    END_DATE = _today.replace(day=1) - timedelta(days=1)
    START_DATE_STR = START_DATE.strftime("%Y-%m-%d")
    END_DATE_STR = END_DATE.strftime("%Y-%m-%d")

start_date = START_DATE
end_date = END_DATE
start_date_str = START_DATE_STR
end_date_str = END_DATE_STR
