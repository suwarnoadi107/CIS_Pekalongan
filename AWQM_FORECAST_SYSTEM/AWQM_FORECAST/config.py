"""
Configuration module for AWQM_FORECAST operational subsystem.
Automated Daily Water Quality Forecasting System (10-Day Ahead Horizon).
"""

import os
from pathlib import Path

# Base Paths
FILE_DIR = Path(__file__).resolve().parent
ROOT_DIR = FILE_DIR.parent
CIS_ROOT = ROOT_DIR.parent

# Operational Subdirectories
forecast_model = str(FILE_DIR / "FORECAST_MODEL")
correction_model = str(FILE_DIR / "CORRECTION_MODEL")
forecast_output = str(CIS_ROOT / "Output" / "WaterQuality_Forecast")
root_forecast_output = str(CIS_ROOT / "Output" / "WaterQuality_Forecast")
archive_forecast_output = str(FILE_DIR / "_archive")

# Clean dataset from Stage 1 QC
clean_dataset_dir = str(ROOT_DIR / "AWQM_MODEL_TRAINING_AUTOMATIC" / "_1_DATA_QC" / "CLEAN_DATASET")

# Forecast lead times: 1 to 10 days
FORECAST_LEAD_DAYS = 10
active_lead_times = list(range(1, 11))

# Station configurations
STATION_PAIRS = {
    "AWQ1": {"aws": "AWS2", "marine": "MARINE_AWQ1_AWQ2.csv"},
    "AWQ2": {"aws": "AWS2", "marine": "MARINE_AWQ1_AWQ2.csv"},
    "AWQ3": {"aws": "AWS1", "marine": "MARINE_AWQ3.csv"}
}

awq1_variables = [
    "Pasang Surut (cm)",
    "Suhu Air (C)",
    "pH",
    "DO (mg/L)",
    "BOD5 (mg/L)",
    "COD (mg/L)",
    "Salinitas (ppt)",
    "TDS (ppm)",
    "EC (µS/cm)"
]

awq2_variables = [
    "Suhu Air (C)",
    "pH",
    "DO (mg/L)",
    "BOD5 (mg/L)",
    "COD (mg/L)",
    "Salinitas (ppt)",
    "TDS (ppm)",
    "EC (µS/cm)",
    "Turbidity (NTU)"
]

awq3_variables = [
    "Pasang Surut (cm)",
    "Suhu Air (C)",
    "pH",
    "DO (mg/L)",
    "BOD5 (mg/L)",
    "COD (mg/L)",
    "Salinitas (ppt)",
    "TDS (ppm)",
    "EC (µS/cm)",
    "Turbidity (NTU)"
]

weather_cols = [
    "Temp (C)",
    "RH (%)",
    "Rain (mm)",
    "Wind Speed (m/s)",
    "Wind Dir (deg)",
    "Solar Rad (W/m2)",
    "Air Press (hPa)"
]

marine_cols = [
    "salinitas",
    "do",
    "tide_avg",
    "sea_water_temp",
    "ph"
]

# Physical bounds for post-processing sanity clipping
PHYSICAL_BOUNDS = {
    "pH": (4.0, 11.5),
    "Suhu Air (C)": (20.0, 40.0),
    "DO (mg/L)": (0.0, 20.0),
    "BOD5 (mg/L)": (0.0, 100.0),
    "COD (mg/L)": (0.0, 500.0),
    "Salinitas (ppt)": (0.0, 45.0),
    "TDS (ppm)": (0.0, 1000.0),  # Sensor hardware saturation limit
    "EC (µS/cm)": (0.0, 80000.0),
    "Turbidity (NTU)": (0.0, 5000.0),
    "Pasang Surut (cm)": (-200.0, 200.0)
}

# Ensure folders exist
for p in [forecast_model, correction_model, forecast_output, root_forecast_output, archive_forecast_output]:
    os.makedirs(p, exist_ok=True)
