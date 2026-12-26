"""Configuration settings and Google Drive endpoints for MSWEP Precipitation Retrieval."""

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

# MSWEP target storage paths
MSWEP_NEW_DIR = DATASET_NEW_DIR / "_DATA_MSWEP"
MSWEP_RAW_DIR = MSWEP_NEW_DIR / "RAW"
MSWEP_PROCESSED_DIR = MSWEP_NEW_DIR / "PROCESSED"
LOGS_DIR = CURRENT_DIR / "logs"

# Ensure directories exist
os.makedirs(MSWEP_NEW_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# Google Drive Root & Subfolder IDs for MSWEP V2.80
MSWEP_GDRIVE_ROOT_ID = "1Kok05OPVESTpyyan7NafR-2WwuSJ4TO9"
MSWEP_NRT_DAILY_FOLDER_ID = "1aehP6YDNOO73ab3tvTZet2Sh5uPdG9I_"
MSWEP_PAST_DAILY_FOLDER_ID = "1gWoZ2bK2u5osJ8Iw-dvguZ56Kmz2QWrL"
MSWEP_NRT_MONTHLY_FOLDER_ID = "1TOjayWKXBftMd6mTfE2sQ3Hj0YNK7Qa_"
MSWEP_PAST_MONTHLY_FOLDER_ID = "16BS6ezP7AEJPgZ8dA1FH6-IIIZUp8ASE"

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
