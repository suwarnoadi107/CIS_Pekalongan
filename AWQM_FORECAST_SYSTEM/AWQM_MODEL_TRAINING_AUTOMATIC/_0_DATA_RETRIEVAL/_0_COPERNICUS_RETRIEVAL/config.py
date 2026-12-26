"""
================================================================================
🌊 CONFIGURATION FOR MARINE COPERNICUS MODEL RETRIEVAL (PEKALONGAN)
================================================================================
Menyimpan konfigurasi koordinat observasi, dataset CMEMS Copernicus Marine,
faktor konversi unit, skema kolom luaran, dan path arsip untuk sistem AWQM.
"""

import os
from pathlib import Path

# Path Direktori
SCRIPT_DIR = Path(__file__).resolve().parent
RETRIEVAL_ROOT = SCRIPT_DIR.parent
TRAINING_ROOT = RETRIEVAL_ROOT.parent
QC_DATASET_DIR = TRAINING_ROOT / "_1_DATA_QC" / "DATASET"
ARCHIVE_DIR = SCRIPT_DIR / "ARCHIVE"

# Koordinat Stasiun untuk Copernicus Marine
STATION_COORDINATES = {
    "AWQ1_AWQ2": {
        "lon": 109.661,
        "lat": -6.847,
        "filename": "MARINE_AWQ1_AWQ2.csv",
        "description": "Marine Copernicus reference for AWQ1 (Jeruksari Utara) & AWQ2 (Jeruksari Selatan)"
    },
    "AWQ3": {
        "lon": 109.709,
        "lat": -6.859,
        "filename": "MARINE_AWQ3.csv",
        "description": "Marine Copernicus reference for AWQ3 (Degayu)"
    }
}

# Backward compatibility alias
LON_AWQ1_2 = 109.661
LAT_AWQ1_2 = -6.847
LON_AWQ3 = 109.709
LAT_AWQ3 = -6.859

# Dataset CMEMS & Variabel
# 1. Physics Daily: Salinitas (sob) dan Suhu Air (tob)
DATASET_PHYSICS = "cmems_mod_glo_phy_anfc_0.083deg_P1D-m"
VARS_PHYSICS = ["sob", "tob"]

# 2. Biogeochemistry Bio Daily: Dissolved Oxygen (o2)
DATASET_BGC_BIO = "cmems_mod_glo_bgc-bio_anfc_0.25deg_P1D-m"
VARS_BGC_BIO = ["o2"]
O2_TO_MG_L_FACTOR = 0.0319988  # mmol/m^3 * 31.9988 g/mol / 1000 = mg/L

# 3. Biogeochemistry Carbon Daily: pH
DATASET_BGC_CAR = "cmems_mod_glo_bgc-car_anfc_0.25deg_P1D-m"
VARS_BGC_CAR = ["ph"]

# 4. Physics Hourly: Pasang Surut / Ocean Tide
DATASET_TIDE_HOURLY = "cmems_mod_glo_phy_anfc_merged-sl_PT1H-i"
VARS_TIDE = ["ocean_tide"]
TIDE_M_TO_CM_FACTOR = 100.0  # meter -> centimeter

# Skema Kolom Standar Sesuai Permintaan
OUTPUT_COLUMNS = [
    "time",
    "lon",
    "lat",
    "salinitas",
    "do",
    "tide_min",
    "tide_avg",
    "tide_max",
    "sea_water_temp",
    "ph"
]
