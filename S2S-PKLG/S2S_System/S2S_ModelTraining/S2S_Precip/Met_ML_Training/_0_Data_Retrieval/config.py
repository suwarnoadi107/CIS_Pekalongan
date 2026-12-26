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


# ==============================================================================
# 1. DIRECTORY PATHS CONFIGURATION (Environment-Independent / Dynamic Resolution)
# ==============================================================================
# CURRENT_DIR: .../Met_ML_Training/_0_Data_Retrieval
CURRENT_DIR = Path(__file__).resolve().parent

# MET_ML_DIR: .../Met_ML_Training
MET_ML_DIR = CURRENT_DIR.parent

# BASE_DIR / ROOT_DIR: Project root directory (parent of Met_ML_Training)
BASE_DIR = MET_ML_DIR.parent
ROOT_DIR = BASE_DIR

# Dataset Root Directories
DATASET_V0_DIR = MET_ML_DIR / "_DATASET_V0"
DATASET_NEW_DIR = MET_ML_DIR / "_DATASET_NEW"

# Dataset V0 Subdirectories & Reference Datasets
DATASET_DL_V0_DIR = DATASET_V0_DIR / "_DATASET_DL_V0"
DATASET_DL_V0_GCM_DIR = DATASET_DL_V0_DIR / "GCM S2S"
_primary_nc = DATASET_NEW_DIR / "_PKLG_DATA" / "pekalongan_1km.nc"
NC_DATASET_PATH = _primary_nc if _primary_nc.exists() else (DATASET_DL_V0_DIR / "pekalongan_1km.nc")

# Dataset NEW Subdirectories (New Retrievable / Processed Datasets)
# AWS Data Storage Paths
DATA_AWS_DIR = DATASET_NEW_DIR / "_DATA_AWS"
AWS_RAW_DIR = DATA_AWS_DIR / "RAW"
AWS_DAILY_DIR = DATA_AWS_DIR / "DAILY"

# GCM S2S Data Storage Paths
DATA_GCM_S2S_DIR = DATASET_NEW_DIR / "_DATA_GCM_S2S"
GCM_S2S_RAW_DIR = DATA_GCM_S2S_DIR / "RAW"
GCM_S2S_PROC_DIR = DATA_GCM_S2S_DIR / "PROCESSED"

# Topography Data Storage Path
DATA_TOPO_DIR = DATASET_NEW_DIR / "_DATA_TOPO"

# CHIRPS Satellite / Reanalysis Storage Path
DATA_CHIRPS_DIR = DATASET_NEW_DIR / "_DATA_CHIRPS"

# MSWEP Google Drive Reanalysis Storage Path
DATA_MSWEP_DIR = DATASET_NEW_DIR / "_DATA_MSWEP"

# MSWX Google Drive Reanalysis Storage Path
DATA_MSWX_DIR = DATASET_NEW_DIR / "_DATA_MSWX"

# Machine Learning Target Feature Dataset Path
DATA_ML_DIR = DATASET_NEW_DIR / "_ML_DATA"
REANALYSIS_TOPO_RAW_PATH = DATA_ML_DIR / "reanalysis_topo_raw.csv"
REANALYSIS_MERGE_PATH = REANALYSIS_TOPO_RAW_PATH  # Alias
UPDATE_OBS_REANAL_TOPO_RAW_PATH = DATA_ML_DIR / "update_obs_reanal_topo_raw.csv"
RAW_ML_DATA_PATH = UPDATE_OBS_REANAL_TOPO_RAW_PATH  # Alias
PEKAL_RH_RAW_PATH = DATA_ML_DIR / "pekal_rh_raw.csv"
PEKAL_RAW_PATH = PEKAL_RH_RAW_PATH  # Alias
PEKAL_PRECIP_RAW_PATH = DATA_ML_DIR / "pekal_precip_raw.csv"
PEKAL_RESULT_RAW_PATH = DATA_ML_DIR / "pekal_result_raw.csv"

# Pekalongan High-Resolution Grid Extraction Path
PKLG_DATA_DIR = DATASET_NEW_DIR / "_PKLG_DATA"
PKLG_REANAL_TOPO_PATH = PKLG_DATA_DIR / "pklg_reanalysis_topo.csv"
PKLG_INPUT_RH_PATH = PKLG_DATA_DIR / "pklg_input_rh.csv"
PKLG_RH_CORRECTED_PATH = PKLG_DATA_DIR / "pklg_rh_corrected.csv"
PKLG_CH_CORRECTED_PATH = PKLG_DATA_DIR / "pklg_ch_corrected.csv"
os.makedirs(PKLG_DATA_DIR, exist_ok=True)




# Geographic Domain (Java Island Extent)
# Format: (lon_min, lat_min, lon_max, lat_max)
JAVA_EXTENT: Tuple[float, float, float, float] = (103.235, -9.2, 116.63, -4.283)
CENTRAL_JAVA_EXTENT = JAVA_EXTENT

# Pipeline & Module Directories
AWS_DIR = CURRENT_DIR / "_0_AWS"
REANALYSIS_DIR = CURRENT_DIR / "_1_Reanalysis"
CHIRPS_DIR = REANALYSIS_DIR / "_CHIRPS"
MSWEP_DIR = REANALYSIS_DIR / "_MSWEP"
MSWX_DIR = REANALYSIS_DIR / "_MSWX"
GCM_S2S_DIR = CURRENT_DIR / "_2_GCM_S2S"
TOPO_DIR = CURRENT_DIR / "_3_Topo"
LOGS_DIR = CURRENT_DIR / "logs"

# Ensure necessary directories exist
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(DATASET_V0_DIR, exist_ok=True)
os.makedirs(DATASET_NEW_DIR, exist_ok=True)
os.makedirs(AWS_RAW_DIR, exist_ok=True)
os.makedirs(AWS_DAILY_DIR, exist_ok=True)
os.makedirs(DATA_GCM_S2S_DIR, exist_ok=True)
os.makedirs(GCM_S2S_RAW_DIR, exist_ok=True)
os.makedirs(GCM_S2S_PROC_DIR, exist_ok=True)
os.makedirs(DATA_CHIRPS_DIR, exist_ok=True)
os.makedirs(DATA_MSWEP_DIR, exist_ok=True)
os.makedirs(DATA_MSWX_DIR, exist_ok=True)
os.makedirs(DATA_TOPO_DIR, exist_ok=True)
os.makedirs(DATA_ML_DIR, exist_ok=True)

os.makedirs(DATA_TOPO_DIR, exist_ok=True)


# Load environment variables from .env if present
try:
    from .env_loader import load_dotenv
    load_dotenv()
except ImportError:
    try:
        from env_loader import load_dotenv
        load_dotenv()
    except ImportError:
        pass

# Secrets and Credentials (100% dynamically loaded from .env)
CDS_API_KEY = os.getenv("CDS_API_KEY", "")
CDS_API_EMAIL = os.getenv("CDS_API_EMAIL", "")
CDS_API_URL = os.getenv("CDS_API_URL", "https://ecds.ecmwf.int/api")

API_DATAHUB = os.getenv("API_DATAHUB", "")
WUNDERGROUND_API_KEY = os.getenv("WUNDERGROUND_API_KEY", "")
WUNDERGROUND_API_KEYS = [k.strip() for k in os.getenv("WUNDERGROUND_API_KEYS", WUNDERGROUND_API_KEY).split(",") if k.strip()]
WUNDERGROUND_BASE_URL = os.getenv("WUNDERGROUND_BASE_URL", "https://api.weather.com")


# ==============================================================================
# 2. DATE CALCULATION HELPER FUNCTIONS
# ==============================================================================
def get_latest_nc_date(nc_path: Optional[Union[str, Path]] = None) -> date:
    """Extract the latest time/date coordinate from the target NetCDF dataset.

    Parameters:
        nc_path (str or Path, optional): Path to NetCDF dataset. Defaults to `NC_DATASET_PATH`.

    Returns:
        datetime.date: The latest date found in the dataset coordinate.

    Raises:
        FileNotFoundError: If the specified NetCDF dataset does not exist.
        ValueError: If no recognized time coordinate is found in the dataset.
    """
    target_path = Path(nc_path) if nc_path else NC_DATASET_PATH

    if not target_path.exists():
        candidates = [
            DATASET_NEW_DIR / "_PKLG_DATA" / "pekalongan_1km.nc",
            DATASET_V0_DIR / "_DATASET_DL_V0" / "pekalongan_1km.nc",
            MET_ML_DIR / "_DATASET_DL_V0" / "pekalongan_1km.nc",
            MET_ML_DIR / "_DATASET" / "pekalongan_1km.nc",
            BASE_DIR / "Dataset" / "pekalongan_1km.nc",
            BASE_DIR / "pekalongan_1km.nc",
        ]
        found = False
        for cand in candidates:
            if cand.exists():
                target_path = cand
                found = True
                break
        if not found:
            raise FileNotFoundError(f"NetCDF dataset file not found at: {target_path}")


    with xr.open_dataset(target_path) as ds:
        time_coord_name = None
        for candidate in ["Date", "date", "time", "Time", "datetime", "valid_time"]:
            if candidate in ds.coords or candidate in ds.variables:
                time_coord_name = candidate
                break

        if time_coord_name is None:
            raise ValueError(
                f"No suitable date/time coordinate found in {target_path}. "
                f"Available coords/vars: {list(ds.coords.keys()) + list(ds.data_vars.keys())}"
            )

        latest_val = ds[time_coord_name].values.max()
        # Convert to datetime.date
        if isinstance(latest_val, np.datetime64):
            latest_date = datetime.fromisoformat(str(latest_val)[:10]).date()
        elif isinstance(latest_val, datetime):
            latest_date = latest_val.date()
        elif isinstance(latest_val, date):
            latest_date = latest_val
        else:
            latest_date = datetime.fromisoformat(str(latest_val)[:10]).date()

    return latest_date




def get_last_day_previous_month(ref_date: Optional[Union[date, datetime]] = None) -> date:
    """Calculate the last day of the previous month relative to the reference date.

    Parameters:
        ref_date (date or datetime, optional): Reference date. Defaults to current date (today).

    Returns:
        datetime.date: The last calendar day of the previous month.
    """
    if ref_date is None:
        ref_date = date.today()
    elif isinstance(ref_date, datetime):
        ref_date = ref_date.date()

    # First day of reference month minus one day gives the last day of the previous month
    first_day_current_month = ref_date.replace(day=1)
    last_day_prev_month = first_day_current_month - timedelta(days=1)

    return last_day_prev_month


def get_retrieval_date_range(
    nc_path: Optional[Union[str, Path]] = None,
    ref_date: Optional[Union[date, datetime]] = None
) -> Tuple[date, date]:
    """Retrieve both start_date (from NC dataset) and end_date (last day of previous month).

    Parameters:
        nc_path (str or Path, optional): Path to NetCDF dataset. Defaults to `NC_DATASET_PATH`.
        ref_date (date or datetime, optional): Reference date for end_date calculation.

    Returns:
        tuple[date, date]: Tuple containing (start_date, end_date) as `datetime.date` objects.
    """
    s_date = get_latest_nc_date(nc_path)
    e_date = get_last_day_previous_month(ref_date)
    return s_date, e_date


# ==============================================================================
# 3. EVALUATED DATE CONFIGURATION CONSTANTS
# ==============================================================================
try:
    START_DATE: date = get_latest_nc_date(NC_DATASET_PATH)
except Exception as _err:
    # Fallback to None or default if NC file is unavailable during lightweight imports
    START_DATE = None

try:
    sys_root = Path(__file__).resolve().parents[3]
    if str(sys_root) not in sys.path:
        sys.path.insert(0, str(sys_root))
    from training_timeline_policy import get_training_cutoff_date
    _cutoff_str = get_training_cutoff_date()
    END_DATE: date = datetime.strptime(_cutoff_str, "%Y-%m-%d").date()
except Exception:
    END_DATE: date = get_last_day_previous_month(date.today())

# Formatted string representations (YYYY-MM-DD)
START_DATE_STR: Optional[str] = START_DATE.strftime("%Y-%m-%d") if START_DATE else None
END_DATE_STR: str = END_DATE.strftime("%Y-%m-%d")

# Lowercase aliases for convenience
start_date = START_DATE
end_date = END_DATE
start_date_str = START_DATE_STR
end_date_str = END_DATE_STR

data_aws_dir = DATA_AWS_DIR
aws_raw_dir = AWS_RAW_DIR
aws_daily_dir = AWS_DAILY_DIR

data_gcm_s2s_dir = DATA_GCM_S2S_DIR
gcm_s2s_raw_dir = GCM_S2S_RAW_DIR
gcm_s2s_proc_dir = GCM_S2S_PROC_DIR


# ==============================================================================
# 4. EXPORTED SYMBOLS
# ==============================================================================
__all__ = [
    "BASE_DIR",
    "ROOT_DIR",
    "MET_ML_DIR",
    "CURRENT_DIR",
    "DATASET_V0_DIR",
    "DATASET_NEW_DIR",
    "NC_DATASET_PATH",
    "DATA_AWS_DIR",
    "AWS_RAW_DIR",
    "AWS_DAILY_DIR",
    "data_aws_dir",
    "aws_raw_dir",
    "aws_daily_dir",
    "DATA_GCM_S2S_DIR",
    "GCM_S2S_RAW_DIR",
    "GCM_S2S_PROC_DIR",
    "data_gcm_s2s_dir",
    "gcm_s2s_raw_dir",
    "gcm_s2s_proc_dir",
    "DATA_CHIRPS_DIR",
    "DATA_MSWEP_DIR",
    "DATA_MSWX_DIR",
    "DATA_TOPO_DIR",
    "DATA_ML_DIR",
    "REANALYSIS_TOPO_RAW_PATH",
    "REANALYSIS_MERGE_PATH",
    "UPDATE_OBS_REANAL_TOPO_RAW_PATH",
    "RAW_ML_DATA_PATH",
    "PEKAL_RH_RAW_PATH",
    "PEKAL_RAW_PATH",
    "PKLG_DATA_DIR",
    "PKLG_REANAL_TOPO_PATH",
    "JAVA_EXTENT",
    "CENTRAL_JAVA_EXTENT",



    "AWS_DIR",
    "REANALYSIS_DIR",
    "CHIRPS_DIR",
    "MSWEP_DIR",
    "MSWX_DIR",
    "GCM_S2S_DIR",
    "TOPO_DIR",
    "LOGS_DIR",
    "get_latest_nc_date",
    "get_last_day_previous_month",
    "get_retrieval_date_range",
    "START_DATE",
    "END_DATE",
    "START_DATE_STR",
    "END_DATE_STR",
    "start_date",
    "end_date",
    "start_date_str",
    "end_date_str",
]




# ==============================================================================
# 5. CLI / TEST EXECUTION
# ==============================================================================
if __name__ == "__main__":
    print("============================================================")
    print("  Met_ML_Training Data Retrieval Configuration")
    print("============================================================")
    print(f"Project Root Directory : {ROOT_DIR}")
    print(f"Met_ML Directory       : {MET_ML_DIR}")
    print(f"Retrieval Directory    : {CURRENT_DIR}")
    print(f"NC Dataset Path        : {NC_DATASET_PATH} (Exists: {NC_DATASET_PATH.exists()})")
    print("------------------------------------------------------------")
    print(f"AWS Data Root Path     : {DATA_AWS_DIR}")
    print(f"AWS RAW Storage Path   : {AWS_RAW_DIR} (Exists: {AWS_RAW_DIR.exists()})")
    print(f"AWS DAILY Storage Path : {AWS_DAILY_DIR} (Exists: {AWS_DAILY_DIR.exists()})")
    print("------------------------------------------------------------")
    print(f"Start Date (Latest NC) : {START_DATE_STR} ({type(START_DATE)})")
    print(f"End Date (Last Day M-1): {END_DATE_STR} ({type(END_DATE)})")
    print("============================================================")

