"""
Configuration module for the AWQM NOWCAST system.

This module defines directory paths, station mappings, target variables for each
monitoring station, and weather predictor column definitions used across data retrieval,
preparation, preprocessing, imputation, and nowcasting tasks.

Attributes:
    observation_raw_1 (str): Directory storing initial raw CSV downloads directly from the ZCRA server.
    observation_raw_2 (str): Directory storing standardized, interpolated observation data with 25-hour cutoff windows.
    observation_raw_3 (str): Directory storing observation data post-imputation (missing values replaced with forecasts).
    nowcast_model (str): Directory containing trained ML model ensembles and selection summaries.
    forecast_output (str): Directory where 24-hour lead time forecast output CSV files are exported.
    paths (list of str): Directory paths to automatically ensure exist on module import.
    awsq_list (list of str): Descriptive ZCRA parameter strings for scraping target AWS and AWQ stations.
    awsq_name_list (list of str): Abbreviated station identifier names corresponding to awsq_list.
    temporary_time_nowcast (int): Default file retention window threshold in hours (6 hours).
    srgi_variables (list of str): Target variables measured at the SRGI water level station.
    awq1_variables (list of str): Target water quality variables for nowcasting at AWQ1 station.
    awq2_variables (list of str): Target water quality variables for nowcasting at AWQ2 station.
    awq3_variables (list of str): Target water quality variables for nowcasting at AWQ3 station.
    weather_cols (list of str): Predictor weather variable names extracted from AWS station data.
"""

import os
from pathlib import Path

_FILE_DIR = Path(__file__).resolve().parent
_CIS_ROOT = _FILE_DIR.parents[1]

# Folder Path definitions
observation_raw_1 = 'obs_raw_1'
"""str: Path to directory for raw CSV downloads directly from ZCRA server."""

observation_raw_2 = 'obs_raw_2'
"""str: Path to directory for cleaned and time-interpolated observation records."""

observation_raw_3 = 'obs_raw_3'
"""str: Path to directory for post-imputation observation records."""

nowcast_model = 'NOWCAST_MODEL'
"""str: Path to directory storing pre-trained machine learning model pickle artifacts."""

forecast_output = str(_CIS_ROOT / 'Output' / 'WaterQuality_Nowcast')
"""str: Centralized production directory where 24-hour water quality nowcast & EWS outputs are stored."""

imputation_cache_dir = str(_FILE_DIR / '_imputation_cache')
"""str: Internal rolling 24h timestamped prediction cache used by data_matching.py for missing-sensor imputation."""

paths = [observation_raw_1, observation_raw_2, observation_raw_3, nowcast_model, forecast_output, imputation_cache_dir]
for path in paths:
    os.makedirs(path, exist_ok=True)

# Data Retrieval settings
awsq_list = [
    "AWS ZCRA-1 - Kelurahan Krapyak, Pekalongan",
    "AWS ZCRA-2 - B. Desa Jeruksari, Pekalongan",
    "AWS ZCRA-3 - B. Desa Jolotigo, Pekalongan",
    "AWS ZCRA-4 - B. Desa Simego, Pekalongan",
    "AWQ ZCRA-1 - Kualitas Air Jeruksari Utara, Pekalongan",
    "AWQ ZCRA-2 - Kualitas Air Jeruksari Selatan, Pekalongan",
    "AWQ ZCRA-3 - Kualitas Air Degayu, Pekalongan",
]
"""list of str: ZCRA web portal parameter labels for query requests."""

awsq_name_list = ['AWS1', 'AWS2', 'AWS3', 'AWS4', 'AWQ1', 'AWQ2', 'AWQ3']
"""list of str: Short identifiers corresponding to each station query in awsq_list."""

temporary_time_nowcast = 6
"""int: Default retention interval in hours for cleaning up outdated raw files."""

# Variables To Be Nowcasted per Station
srgi_variables = ['Pasang Surut (cm)']
"""list of str: Target variables for SRGI station."""

awq1_variables = [
    'Pasang Surut (cm)', 'Suhu Air (C)', 'pH', 'DO (mg/L)', 'BOD5 (mg/L)', 
    'COD (mg/L)', 'Salinitas (ppt)', 'TDS (ppm)', 'EC (µS/cm)'
    ] # 'Turbidity (NTU)'
"""list of str: Target water quality variables for AWQ1 nowcasting."""

awq2_variables = [
    'Suhu Air (C)', 'pH', 'DO (mg/L)', 'BOD5 (mg/L)', 
    'COD (mg/L)', 'Salinitas (ppt)', 'TDS (ppm)', 'EC (µS/cm)'
    ] # 'Turbidity (NTU)'
"""list of str: Target water quality variables for AWQ2 nowcasting."""

awq3_variables = [
    'Pasang Surut (cm)', 'Suhu Air (C)', 'pH', 'DO (mg/L)', 'BOD5 (mg/L)', 
    'COD (mg/L)', 'Salinitas (ppt)', 'TDS (ppm)', 'EC (µS/cm)'
    ] 
"""list of str: Target water quality variables for AWQ3 nowcasting."""

# Predictor Columns
weather_cols = ['Suhu Udara (C)','Kelembapan (%)', 'Curah Hujan (mm/jam)','Radiasi Matahari (W/m2)', 'Kecapatan Angin (m/s)']
"""list of str: Meteorological predictor feature columns derived from AWS stations."""

# Watershed Multi-Site AWS Weights & Empirical Constants (from ANALYZE_CH_AWQ)
WATERSHED_AWS_WEIGHTS = {
    'AWQ1': {'AWS2': 0.35, 'AWS3': 0.30, 'AWS4': 0.20, 'AWS1': 0.15},
    'AWQ2': {'AWS2': 0.35, 'AWS3': 0.30, 'AWS4': 0.20, 'AWS1': 0.15},
    'AWQ3': {'AWS1': 0.35, 'AWS4': 0.25, 'AWS3': 0.25, 'AWS2': 0.15},
}

PHYSICAL_BOUNDS = {
    'pH': (4.0, 11.5),
    'Suhu Air (C)': (18.0, 40.0),
    'DO (mg/L)': (0.0, 20.0),
    'BOD5 (mg/L)': (0.0, 100.0),
    'COD (mg/L)': (0.0, 500.0),
    'Salinitas (ppt)': (0.0, 45.0),
    'TDS (ppm)': (0.0, 1000.0),
    'EC (µS/cm)': (0.0, 80000.0),
    'Turbidity (NTU)': (0.0, 5000.0),
    'Pasang Surut (cm)': (-200.0, 200.0),
}

PEKALONGAN_COD_BOD_RATIO = 6.73
PEKALONGAN_SAL_EC_FACTOR = 0.00064