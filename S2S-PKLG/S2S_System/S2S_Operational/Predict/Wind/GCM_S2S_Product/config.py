"""Configuration parameters for GCM S2S product generation module (Wind).
Centralized inside S2S_Operational/Predict/Wind.
"""

from .modul import *
from pathlib import Path
import os

parent_path = Path(__file__).resolve().parent
current_path = parent_path.parent
predict_dir = current_path.parent
operational_root = predict_dir.parent

# Centralized Input & Output (Flat, non-layered)
PATH_INPUT = str(operational_root / "Output" / "Wind")
PRODUCT_PATH = str(operational_root / "Output" / "Wind")
os.makedirs(PRODUCT_PATH, exist_ok=True)

LOGS_PATH = str(parent_path / "logs")
os.makedirs(LOGS_PATH, exist_ok=True)
LOCAL_EXTRACTION = str(parent_path / "aws_pekal.csv")

THRESHOLD_PROB = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
RETENTION_DAYS = 90
LATENCY_PULLING_DAYS = 3

VAR_NAME = "Wind"
VAR_KEY = "wind"
IS_PRECIP = False
