"""Configuration settings and Google Drive endpoints for MSWX (Relative Humidity) Retrieval."""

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

# MSWX target storage paths
MSWX_NEW_DIR = DATASET_NEW_DIR / "_DATA_MSWX"
MSWX_RAW_DIR = MSWX_NEW_DIR / "RAW"
MSWX_PROCESSED_DIR = MSWX_NEW_DIR / "PROCESSED"
LOGS_DIR = CURRENT_DIR / "logs"

# Google Drive Subfolder IDs for MSWX Multi-Variable Retrieval
MSWX_GDRIVE_ROOT_ID = "1R1KRmldXmLj_09kzE2wKSrbXUzU3pQN9"
MSWX_NRT_RELHUM_DAILY_ID = "1XTvdDjtFOrJbG69ExtdBP1-7lPs4EyCL"
MSWX_PAST_RELHUM_DAILY_ID = "1EcBx7pdD23P7G2V8-HDrk0Sr7uJm9uvc"
MSWX_NRT_TEMP_DAILY_ID = "1cVIEwv9U4nwCxJxbU99Qx0izidKyDgKi"
MSWX_PAST_TEMP_DAILY_ID = "10l3ThTEkabK0yfk7DvpEcNgXkhbF9NNt"
MSWX_NRT_TMIN_DAILY_ID = "1ZQreWvmT1yF19e6Yl4pHWqKifRUiDk6E"
MSWX_PAST_TMIN_DAILY_ID = "1_h0hgJThJLXhVOk905IJ7EFpkFV5KDSC"
MSWX_NRT_TMAX_DAILY_ID = "189X3z8IRGABcXYhMFYXaJPd4ftwKE7qm"
MSWX_PAST_TMAX_DAILY_ID = "1BKvHhO1JsBKKzMPCbzl5UpvqpRXHTj9c"
MSWX_NRT_SWD_DAILY_ID = "1yMVGkm513XV9-YtuPIUUhEPZaHndwCcn"
MSWX_PAST_SWD_DAILY_ID = "1usXbIOi4_jBUdDaZbzPKXznx9PTYzHRv"
MSWX_NRT_WIND_DAILY_ID = "16ADLvshrOH_S3sia0MPoPqbASiLoOjIR"
MSWX_PAST_WIND_DAILY_ID = "1ZaL1-1SitnlovSdnYdbNecC0dnlN3Qou"

# Cache directory for Drive catalogs
CACHE_DIR = CURRENT_DIR / ".cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# Geographic Domain (Java Island Extent)
# Format: (lon_min, lat_min, lon_max, lat_max)
JAVA_EXTENT: Tuple[float, float, float, float] = (103.235, -9.2, 116.63, -4.283)
CENTRAL_JAVA_EXTENT = JAVA_EXTENT


# Dynamic Retrieval Date Range from pekalongan_1km.nc or fallback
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
