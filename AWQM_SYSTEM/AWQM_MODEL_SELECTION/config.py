"""
Configuration module for AWQM_MODEL_SELECTION system.

Modul ini menentukan lokasi direktori pelatihan (asal) dan direktori produksi (target),
serta metrik utama & sekunder yang digunakan untuk perbandingan performa model.

Attributes:
    BASE_DIR (str): Direktori utama proyek AWQM_SYSTEM (diselesaikan dinamis dari __file__).
    TRAIN_OUTPUT_DIR (str): Path ke folder _3_MODEL_TRAIN tempat model baru diproduksi (NOWCAST_MODEL*).
    PRODUCTION_MODEL_DIR (str): Path ke folder produksi tempat model aktif disimpan (AWQM_NOWCAST/NOWCAST_MODEL).
    PRIMARY_METRIC (str): Metrik evaluasi utama (default: 'test_R2').
    SECONDARY_METRIC (str): Metrik evaluasi sekunder (default: 'test_RMSE').
"""

import os

# Base directory setup (dinamis berbasis lokasi file)
FILE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(FILE_DIR)

# Folder Path definitions
TRAIN_OUTPUT_DIR = os.path.join(BASE_DIR, 'AWQM_MODEL_TRAINING_AUTOMATIC', '_3_MODEL_TRAIN')
"""str: Direktori asal yang memuat hasil pelatihan model (folder NOWCAST_MODEL*)."""

PRODUCTION_MODEL_DIR = os.path.join(BASE_DIR, 'AWQM_NOWCAST', 'NOWCAST_MODEL')
"""str: Direktori target produksi tempat model aktif digunakan."""

# Evaluation Metrics Configuration (Pilar 3: Overfitting-Penalized Score)
PRIMARY_METRIC = 'selection_score'
"""str: Metrik utama evaluasi (nilai lebih besar = skill lebih baik)."""

SECONDARY_METRIC = 'test_RMSE'
"""str: Metrik sekunder evaluasi jika nilai metrik utama sama/seimbang (nilai lebih kecil = skill lebih baik)."""

# Ensure paths exist
for path in [TRAIN_OUTPUT_DIR, PRODUCTION_MODEL_DIR]:
    os.makedirs(path, exist_ok=True)
