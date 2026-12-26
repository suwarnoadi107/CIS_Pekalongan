"""
Configuration module for the AWQM NOWCAST system.

This module defines directory paths, station mappings, target variables for each
monitoring station, and weather predictor column definitions used across data retrieval,
preparation, preprocessing, imputation, and nowcasting tasks.

Attributes:
    clean_dataset (str): Directory storing cleaned quality-controlled dataset for AWQ and AWS stations.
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

# Folder Path definitions
file_dir = os.path.dirname(os.path.abspath(__file__))
clean_dataset = os.path.join(file_dir, '_1_DATA_QC/CLEAN_DATASET')
"""str: Path to directory for cleaned AWQ and AWS observation records post quality-control."""

paths = [clean_dataset]
for path in paths:
    os.makedirs(path, exist_ok=True)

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
