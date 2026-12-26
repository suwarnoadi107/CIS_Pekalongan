"""Configuration settings for Pekalongan Master Dataset Updater."""

import os
from pathlib import Path

# Base Paths
CURRENT_DIR = Path(__file__).resolve().parent
DATA_RETRIEVAL_DIR = CURRENT_DIR.parent
MET_ML_DIR = DATA_RETRIEVAL_DIR.parent
ROOT_DIR = MET_ML_DIR.parent

DATASET_V0_DIR = MET_ML_DIR / "_DATASET_V0"
DATASET_NEW_DIR = MET_ML_DIR / "_DATASET_NEW"
DATA_ML_DIR = DATASET_NEW_DIR / "_ML_DATA"

def resolve_dataset_path(path: Path) -> Path:
    """Resolve path preferring existing .parquet or .csv file."""
    p = Path(path)
    if p.exists():
        return p
    if p.with_suffix(".parquet").exists():
        return p.with_suffix(".parquet")
    if p.with_suffix(".csv").exists():
        return p.with_suffix(".csv")
    return p


# Dataset Paths
V0_PEKAL_RAW_PATH = resolve_dataset_path(DATASET_V0_DIR / "_DATASET_RAW_PEKAL.parquet")
PEKAL_RH_RAW_PATH = resolve_dataset_path(DATA_ML_DIR / "pekal_rh_raw.parquet")
PEKAL_RAW_PATH = PEKAL_RH_RAW_PATH  # Backward compatibility alias
UPDATE_OBS_REANAL_TOPO_RAW_PATH = resolve_dataset_path(DATA_ML_DIR / "update_obs_reanal_topo_raw.parquet")
REANALYSIS_TOPO_RAW_PATH = resolve_dataset_path(DATA_ML_DIR / "reanalysis_topo_raw.parquet")

# Target Standard Column Schema for all 8 Meteorological Variables
STANDARD_COLUMNS = [
    "lon",
    "lat",
    "date",
    "hillshade",
    "ID",
    "Longitude",
    "Latitude",
    "Elevasi (m)",
    "elev",
    "relief_10km",
    "dist_coast_m",
    "dist_coast_km",
    "chirps_precip_mm",
    "chirps_precip_3d_acc_mm",
    "mswep_precip_mm",
    "mswep_precip_3d_acc_mm",
    "mswx_relhum_pct",
    "mswx_tmin",
    "mswx_tmax",
    "mswx_tavg",
    "mswx_ssrd",
    "mswx_wind",
    "era5_tmin",
    "era5_tmax",
    "era5_tavg",
    "era5_d2m",
    "era5_ssrd",
    "era5_u10",
    "era5_v10",
    "temp_c",
    "temp_c_max",
    "temp_c_min",
    "dew_point_temp_c",
    "rh_percent",
    "precip_rate_mm",
    "precip_acc_mm",
    "wind_dir_deg",
    "wind_speed_ms",
]

# Ensure output directory exists
os.makedirs(DATA_ML_DIR, exist_ok=True)

__all__ = [
    "CURRENT_DIR",
    "DATA_RETRIEVAL_DIR",
    "MET_ML_DIR",
    "DATASET_V0_DIR",
    "DATASET_NEW_DIR",
    "DATA_ML_DIR",
    "V0_PEKAL_RAW_PATH",
    "PEKAL_RH_RAW_PATH",
    "PEKAL_RAW_PATH",
    "UPDATE_OBS_REANAL_TOPO_RAW_PATH",
    "REANALYSIS_TOPO_RAW_PATH",
    "STANDARD_COLUMNS",
]

