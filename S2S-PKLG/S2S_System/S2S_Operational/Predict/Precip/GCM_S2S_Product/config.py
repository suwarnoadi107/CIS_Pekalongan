"""Configuration parameters for GCM S2S product generation module (Precip).
Centralized inside S2S_Operational/Predict/Precip.
"""

from .modul import *
from pathlib import Path
import os

parent_path = Path(__file__).resolve().parent
current_path = parent_path.parent
predict_dir = current_path.parent
operational_root = predict_dir.parent

# Centralized Input & Output (Flat, non-layered)
PATH_INPUT = str(operational_root / "Output" / "Precip")
PRODUCT_PATH = str(operational_root / "Output" / "Precip")
os.makedirs(PRODUCT_PATH, exist_ok=True)

LOGS_PATH = str(parent_path / "logs")
os.makedirs(LOGS_PATH, exist_ok=True)
LOCAL_EXTRACTION = str(parent_path / "aws_pekal.csv")

THRESHOLD_PROB = [0, 1, 2.5, 10, 20, 50, 100]
RETENTION_DAYS = 90
LATENCY_PULLING_DAYS = 3

VAR_NAME = "Precip"
VAR_KEY = "precip"
IS_PRECIP = True
