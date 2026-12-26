"""
Root configuration module for AWQM_FORECAST_SYSTEM.
Automated Daily Water Quality & Coastal Meteorological Forecasting System (10-Day Horizon).
"""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
CIS_ROOT = ROOT_DIR.parent

# Directory Paths
DIR_TRAINING = ROOT_DIR / "AWQM_MODEL_TRAINING_AUTOMATIC"
DIR_SELECTION = ROOT_DIR / "AWQM_MODEL_SELECTION"
DIR_FORECAST = ROOT_DIR / "AWQM_FORECAST"
DIR_POSTPROCESSING = ROOT_DIR / "AWQM_POSTPROCESSING"
DIR_FORECAST_OUTPUT = CIS_ROOT / "Output" / "WaterQuality_Forecast"
DIR_LOGS = ROOT_DIR / "logs"

# Operational Horizon
FORECAST_LEAD_DAYS = 10
active_lead_times = list(range(1, FORECAST_LEAD_DAYS + 1))

# Re-export station configurations from AWQM_FORECAST
from AWQM_FORECAST.config import (
    STATION_PAIRS,
    awq1_variables,
    awq2_variables,
    awq3_variables,
    weather_cols,
    marine_cols,
    PHYSICAL_BOUNDS
)

# Ensure essential output directories exist
for p in [DIR_FORECAST_OUTPUT, DIR_LOGS]:
    os.makedirs(p, exist_ok=True)
