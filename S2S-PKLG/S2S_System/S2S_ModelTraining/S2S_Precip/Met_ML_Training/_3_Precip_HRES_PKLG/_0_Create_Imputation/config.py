"""Configuration for Pekalongan High-Resolution Imputation Feature Extraction Subsystem."""

import os
from pathlib import Path
from datetime import datetime, date

# Directory structure
CURRENT_DIR = Path(__file__).resolve().parent
PRECIP_HRES_DIR = CURRENT_DIR.parent
MET_ML_DIR = PRECIP_HRES_DIR.parent
ROOT_DIR = MET_ML_DIR.parent

# Datasets
DATASET_V0_DIR = MET_ML_DIR / "_DATASET_V0"
DATASET_NEW_DIR = MET_ML_DIR / "_DATASET_NEW"

# Input Files
PKLG_LONLAT_CSV = CURRENT_DIR / "_PKLG_LONLAT.csv"

DEM_SRTM_FILE = DATASET_V0_DIR / "_DATASET_DL_V0" / "DEM_SRTM_30m_Jawa_Bali.tif"
if not DEM_SRTM_FILE.exists():
    cand = DATASET_V0_DIR / "_DATA_TOPO" / "dem_pekalongan.tif"
    if cand.exists():
        DEM_SRTM_FILE = cand

COASTLINE_FILE = ROOT_DIR / "S2S_Ops" / "ne_10m_coastline" / "ne_10m_coastline.shp"

# Reanalysis Source Directories
DATA_CHIRPS_DIR = DATASET_NEW_DIR / "_DATA_CHIRPS"
DATA_MSWEP_DIR = DATASET_NEW_DIR / "_DATA_MSWEP"
DATA_MSWX_DIR = DATASET_NEW_DIR / "_DATA_MSWX"

# Target Output Directory & Files
PKLG_DATA_DIR = DATASET_NEW_DIR / "_PKLG_DATA"
PKLG_REANAL_TOPO_CSV = PKLG_DATA_DIR / "pklg_reanalysis_topo.csv"
PKLG_INPUT_RH_CSV = PKLG_DATA_DIR / "pklg_input_rh.csv"
V0_PKLG_DATA_CSV = DATASET_V0_DIR / "_PKLG_DATA.csv"

# Ensure output directory exists
os.makedirs(PKLG_DATA_DIR, exist_ok=True)

# Default Date Range (Dynamic from Master Config if available)
try:
    from Met_ML_Training._0_Data_Retrieval.config import START_DATE, END_DATE
except (ImportError, ValueError):
    START_DATE = date(2025, 9, 30)
    END_DATE = date(2026, 7, 31)

__all__ = [
    "CURRENT_DIR",
    "PRECIP_HRES_DIR",
    "MET_ML_DIR",
    "ROOT_DIR",
    "PKLG_LONLAT_CSV",
    "DEM_SRTM_FILE",
    "COASTLINE_FILE",
    "DATA_CHIRPS_DIR",
    "DATA_MSWEP_DIR",
    "DATA_MSWX_DIR",
    "PKLG_DATA_DIR",
    "PKLG_REANAL_TOPO_CSV",
    "PKLG_INPUT_RH_CSV",
    "V0_PKLG_DATA_CSV",
    "START_DATE",
    "END_DATE",
]
