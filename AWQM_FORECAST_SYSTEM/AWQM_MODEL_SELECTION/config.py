"""
Configuration module for AWQM_MODEL_SELECTION in AWQM_FORECAST_SYSTEM.

Modul ini menentukan lokasi direktori pelatihan (asal) dan direktori produksi (target),
serta metrik utama & sekunder yang digunakan untuk perbandingan performa model ramalan 10-hari.
"""

import os
from pathlib import Path

# Base directory setup
FILE_DIR = Path(__file__).resolve().parent
BASE_DIR = FILE_DIR.parent

# Folder Path definitions
TRAIN_OUTPUT_DIR = str(BASE_DIR / 'AWQM_MODEL_TRAINING_AUTOMATIC' / '_3_MODEL_TRAIN')
PRODUCTION_MODEL_DIR = str(BASE_DIR / 'AWQM_FORECAST' / 'FORECAST_MODEL')

# Evaluation Metrics Configuration (Pilar 3: Overfitting-Penalized Score)
PRIMARY_METRIC = 'selection_score'
SECONDARY_METRIC = 'test_RMSE'

# Lead times: 1 to 10 days
LEAD_TIMES = list(range(1, 11))

# Ensure paths exist
for path in [TRAIN_OUTPUT_DIR, PRODUCTION_MODEL_DIR]:
    os.makedirs(path, exist_ok=True)
