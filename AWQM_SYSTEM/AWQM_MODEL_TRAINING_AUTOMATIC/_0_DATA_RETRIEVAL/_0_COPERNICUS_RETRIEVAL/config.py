"""
================================================================================
🌊 CONFIGURATION FOR HOURLY MARINE COPERNICUS MODEL RETRIEVAL (PEKALONGAN)
================================================================================
Menyimpan konfigurasi koordinat observasi, dataset CMEMS Copernicus Marine Hourly,
faktor konversi unit, skema kolom luaran, dan path arsip untuk sistem AWQM.
"""

import os
from pathlib import Path

# Path Direktori
SCRIPT_DIR = Path(__file__).resolve().parent
RETRIEVAL_ROOT = SCRIPT_DIR.parent
TRAINING_ROOT = RETRIEVAL_ROOT.parent
QC_DATASET_DIR = TRAINING_ROOT / "_1_DATA_QC" / "DATASET"
QC_CLEAN_DIR = TRAINING_ROOT / "_1_DATA_QC" / "CLEAN_DATASET"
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

# ==============================================================================
# HOURLY COPERNICUS CONFIGURATION
# Sesuai spesifikasi pengguna:
# parameter_hourly = ["salinity", "sea_water_temperature", "sea_surface_height_above_geoid"]
# dataset_id_hourly = ['cmems_mod_glo_phy_anfc_0.083deg_PT1H-m', 'cmems_mod_glo_phy_anfc_0.083deg_PT1H-m',
#                      'cmems_mod_glo_phy_anfc_merged-sl_PT1H-i']
# variable_hourly = ['so', 'thetao', 'ocean_tide']
# unit_hourly = ['/10^3', 'degC', 'm']
# target_unit_hourly = ['ppt', 'degC', 'cm']
# ==============================================================================
PARAMETER_HOURLY = ["salinity", "sea_water_temperature", "sea_surface_height_above_geoid"]
DATASET_ID_HOURLY = [
    "cmems_mod_glo_phy_anfc_0.083deg_PT1H-m",
    "cmems_mod_glo_phy_anfc_0.083deg_PT1H-m",
    "cmems_mod_glo_phy_anfc_merged-sl_PT1H-i"
]
VARIABLE_HOURLY = ["so", "thetao", "ocean_tide"]
UNIT_HOURLY = ["/10^3", "degC", "m"]
TARGET_UNIT_HOURLY = ["ppt", "degC", "cm"]

# Dataset grouping for retrieval optimization
DATASET_PHYSICS_HOURLY = "cmems_mod_glo_phy_anfc_0.083deg_PT1H-m"
VARS_PHYSICS_HOURLY = ["so", "thetao"]

DATASET_TIDE_HOURLY = "cmems_mod_glo_phy_anfc_merged-sl_PT1H-i"
VARS_TIDE_HOURLY = ["ocean_tide"]

# Conversion Factors
SO_TO_PPT_FACTOR = 1.0          # /10^3 (PSU) -> ppt (1:1)
THETAO_TO_DEGC_FACTOR = 1.0     # degC -> degC (1:1)
TIDE_M_TO_CM_FACTOR = 100.0     # meter -> centimeter

# Skema Kolom Standar Luaran Hourly
OUTPUT_COLUMNS = [
    "Time",
    "lon",
    "lat",
    "salinitas",       # so (ppt)
    "sea_water_temp",  # thetao (degC)
    "ocean_tide"       # ocean_tide (cm)
]
