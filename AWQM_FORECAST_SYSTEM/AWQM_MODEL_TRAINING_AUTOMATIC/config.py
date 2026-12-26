"""
Configuration module for the AWQM Daily Forecast system.

This module defines directory paths, station mappings, target variables for each
monitoring station, and weather predictor column definitions used across daily data retrieval,
preparation, preprocessing, imputation, and daily forecasting tasks.
"""

import os

# Folder Path definitions
file_dir = os.path.dirname(os.path.abspath(__file__))
clean_dataset = os.path.join(file_dir, '_1_DATA_QC/CLEAN_DATASET')
"""str: Path to directory for cleaned AWQ and AWS observation records post quality-control."""

paths = [clean_dataset]
for path in paths:
    os.makedirs(path, exist_ok=True)

# Variables To Be Forecasted per Station
srgi_variables = ['Pasang Surut (cm)']
"""list of str: Target variables for SRGI water level station."""

awq1_variables = [
    'Pasang Surut (cm)', 'Suhu Air (C)', 'pH', 'DO (mg/L)', 'BOD5 (mg/L)', 
    'COD (mg/L)', 'Salinitas (ppt)', 'TDS (ppm)', 'EC (µS/cm)'
] # 'Turbidity (NTU)'
"""list of str: Target water quality variables for AWQ1 daily forecasting."""

awq2_variables = [
    'Suhu Air (C)', 'pH', 'DO (mg/L)', 'BOD5 (mg/L)', 
    'COD (mg/L)', 'Salinitas (ppt)', 'TDS (ppm)', 'EC (µS/cm)', 'Turbidity (NTU)'
]
"""list of str: Target water quality variables for AWQ2 daily forecasting."""

awq3_variables = [
    'Pasang Surut (cm)', 'Suhu Air (C)', 'pH', 'DO (mg/L)', 'BOD5 (mg/L)', 
    'COD (mg/L)', 'Salinitas (ppt)', 'TDS (ppm)', 'EC (µS/cm)', 'Turbidity (NTU)'
] 
"""list of str: Target water quality variables for AWQ3 daily forecasting."""

# Daily Weather Predictor Columns
weather_cols = [
    'Suhu Udara (C)', 'Kelembapan (%)', 'Curah Hujan (mm/hari)', 
    'Radiasi Matahari (MJ/m2/day)', 'Kecepatan Angin (m/s)'
]
"""list of str: Meteorological predictor feature columns derived from daily AWS stations."""

# Daily Copernicus Marine Model Predictor Columns
marine_cols = [
    'salinitas', 'do', 'tide_min', 'tide_avg', 'tide_max', 'sea_water_temp', 'ph'
]
"""list of str: Oceanographic predictor feature columns derived from Copernicus Marine Service (CMEMS)."""

# Operational Forecast Horizon: 10 Hari ke Depan (t+1 .. t+10)
FORECAST_LEAD_DAYS = 10
active_lead_times = list(range(1, FORECAST_LEAD_DAYS + 1))
"""list of int: Active daily lead time horizons for 10-day daily forecasting."""
