"""Configuration parameters for GCM S2S product generation module (Tmin).
Centralized inside S2S_Operational/Predict/Tmin.
"""

from .modul import *
from pathlib import Path
import os

parent_path = Path(__file__).resolve().parent
current_path = parent_path.parent
predict_dir = current_path.parent
operational_root = predict_dir.parent

# Centralized Input & Output (Flat, non-layered)
PATH_INPUT = str(operational_root / "Output" / "Tmin")
PRODUCT_PATH = str(operational_root / "Output" / "Tmin")
os.makedirs(PRODUCT_PATH, exist_ok=True)

LOGS_PATH = str(parent_path / "logs")
os.makedirs(LOGS_PATH, exist_ok=True)
LOCAL_EXTRACTION = str(parent_path / "aws_pekal.csv")

THRESHOLD_PROB = [18, 20, 22, 24, 26]
RETENTION_DAYS = 90
LATENCY_PULLING_DAYS = 3

VAR_NAME = "Tmin"
VAR_KEY = "mn2t"
IS_PRECIP = False
