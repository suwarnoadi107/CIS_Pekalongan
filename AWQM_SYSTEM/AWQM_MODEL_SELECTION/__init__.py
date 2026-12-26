"""
Package AWQM_MODEL_SELECTION

Modul ini bertanggung jawab untuk:
1. Menentukan lokasi direktori pelatihan asal dan produksi target (`config.py`).
2. Memilih folder `NOWCAST_MODEL*` terbaru hasil pelatihan di `_3_MODEL_TRAIN`.
3. Membandingkan evaluasi model (test_R2 & test_RMSE) per lead time terhadap model aktif di `AWQM_NOWCAST/NOWCAST_MODEL`.
4. Melakukan auto copy untuk variabel baru dan auto renewal untuk file evaluasi, parameter JSON, serta ringkasan model terbaik.
"""

from .config import (
    TRAIN_OUTPUT_DIR,
    PRODUCTION_MODEL_DIR,
    PRIMARY_METRIC,
    SECONDARY_METRIC,
)
from .best_model_selection import (
    BestModelSelection,
    run_best_model_selection,
)

__all__ = [
    "TRAIN_OUTPUT_DIR",
    "PRODUCTION_MODEL_DIR",
    "PRIMARY_METRIC",
    "SECONDARY_METRIC",
    "BestModelSelection",
    "run_best_model_selection",
]
