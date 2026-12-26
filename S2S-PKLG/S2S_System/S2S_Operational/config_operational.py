#!/usr/bin/env python3
"""
================================================================================
🌍 S2S_Operational: CENTRAL OPERATIONAL CONFIGURATION
================================================================================
Pusat konfigurasi operasional terpadu sistem S2S Pekalongan:
- Menetapkan direktori penyimpanan produk final HRES per variabel di subfolder Output/
- Resolusi path model terlatih (SRDRN .pth) dari masing-masing sub-sistem
- Parameter inferensi operasional, lead time (34 hari), dan batas fisik atmosfer
================================================================================
"""

import os
from pathlib import Path

# Base Paths
OPERATIONAL_DIR = Path(__file__).resolve().parent
SYSTEM_DIR = OPERATIONAL_DIR.parent
CIS_ROOT = OPERATIONAL_DIR.parents[2]

# Centralized Production Output Storage (CIS_Pekalongan/Output/Weather_S2S)
# Menyimpan DUA Master Zarr per variabel: <var>_operational.zarr (1 siklus terbaru)
# + <var>_master_compiled.zarr (kompilasi multi-hari, append along time) + s2s_<var>_stations.csv
OUTPUT_DIR = CIS_ROOT / "Output" / "Weather_S2S"
OUTPUT_PRECIP = OUTPUT_DIR / "Precip"
OUTPUT_TAVG = OUTPUT_DIR / "Tavg"
OUTPUT_TMIN = OUTPUT_DIR / "Tmin"
OUTPUT_TMAX = OUTPUT_DIR / "Tmax"
OUTPUT_D2M = OUTPUT_DIR / "D2M"
OUTPUT_RH = OUTPUT_DIR / "RH"
OUTPUT_SSRD = OUTPUT_DIR / "SSRD"
OUTPUT_WIND = OUTPUT_DIR / "Wind"
LOGS_DIR = OPERATIONAL_DIR / "logs"

# Ensure all output directories exist
for d in [
    OUTPUT_DIR, OUTPUT_PRECIP, OUTPUT_TAVG, OUTPUT_TMIN, OUTPUT_TMAX,
    OUTPUT_D2M, OUTPUT_RH, OUTPUT_SSRD, OUTPUT_WIND, LOGS_DIR
]:
    d.mkdir(parents=True, exist_ok=True)

# Subsystem Model Artifact Paths (Pointing to S2S_ModelTraining)
TRAINING_DIR = SYSTEM_DIR / "S2S_ModelTraining"

def _resolve_model_dir(var: str) -> Path:
    var_cap = var.capitalize() if var != "d2m" else "D2M"
    if var.lower() == "precip":
        var_cap = "Precip"
    p = TRAINING_DIR / var_cap / "MODEL" / "Model"
    if p.exists():
        return p
    return TRAINING_DIR / f"S2S_{var_cap}" / "MODEL" / "Model"

MODELS_ROOT = {
    "precip": _resolve_model_dir("Precip"),
    "tavg":   _resolve_model_dir("Tavg"),
    "tmin":   _resolve_model_dir("Tmin"),
    "tmax":   _resolve_model_dir("Tmax"),
    "d2m":    _resolve_model_dir("D2M"),
    "rh":     _resolve_model_dir("RH"),
    "ssrd":   _resolve_model_dir("SSRD"),
    "wind":   _resolve_model_dir("Wind"),
}

# Centralized Data Directory
DATA_TRAINING_DIR = SYSTEM_DIR / "S2S_DataTraining"

# Topography DEM
if (DATA_TRAINING_DIR / "Topography" / "DEM_SRTM_30m_Jawa_Bali.tif").exists():
    DEM_PATH = DATA_TRAINING_DIR / "Topography" / "DEM_SRTM_30m_Jawa_Bali.tif"
elif (TRAINING_DIR / "S2S_Precip" / "Met_ML_Training" / "_DATASET_NEW" / "_DATA_TOPO" / "DEM_SRTM_30m_Jawa_Bali.tif").exists():
    DEM_PATH = TRAINING_DIR / "S2S_Precip" / "Met_ML_Training" / "_DATASET_NEW" / "_DATA_TOPO" / "DEM_SRTM_30m_Jawa_Bali.tif"
else:
    DEM_PATH = DATA_TRAINING_DIR / "Dataset_V0" / "_DATASET_DL_V0" / "DEM_SRTM_30m_Jawa_Bali.tif"

# GCM S2S Input Zarr Stores
if (DATA_TRAINING_DIR / "GCM_S2S" / "PROCESSED").exists():
    GCM_DATA_DIR = DATA_TRAINING_DIR / "GCM_S2S" / "PROCESSED"
else:
    GCM_DATA_DIR = TRAINING_DIR / "S2S_Precip" / "Met_ML_Training" / "_DATASET_NEW" / "_DATA_GCM_S2S" / "PROCESSED"

# Pekalongan 1km Spatial Domain
LAT_BOUNDS = (-7.27, -6.78)
LON_BOUNDS = (109.41, 109.90)
GRID_SHAPE = (50, 50)
LEAD_STEPS = 34
DEFAULT_GCMS = ["KMA", "JMA", "ECMWF"]

# Operational Latency (Day lag between forecast reference time and current run)
DEFAULT_LATENCY_DAYS = 3
