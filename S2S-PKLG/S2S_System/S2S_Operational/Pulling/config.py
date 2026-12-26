"""Configuration settings for GCM S2S data pulling module via ECMWF CDS API.

This module defines CDS API endpoint credentials, model codes ('ecmwf', 'jma', 'kma', 'ncep'),
ensemble member counts, maximum lead time steps, spatial bounding boxes, target variable names,
directory paths, and retention durations.
"""

import os
from pathlib import Path

# Load environment variables from local, S2S_System, or root CIS_Pekalongan .env
def _load_env():
    here = Path(__file__).resolve()
    candidates = [
        here.parent / ".env",
        here.parent.parent / ".env",
        here.parents[2] / ".env",      # S2S_System/.env
        here.parents[3] / ".env",      # S2S-PKLG/.env
        here.parents[4] / ".env",      # CIS_Pekalongan/.env
        Path.cwd() / ".env",
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            k, v = k.strip(), v.strip().strip("'\"")
                            if k and k not in os.environ:
                                os.environ[k] = v
            except Exception:
                pass

_load_env()

# ECMWF API FOR PULLING GCM S2S DATASET (100% dynamically loaded from .env)
EMAIL_API = os.getenv("CDS_API_EMAIL", os.getenv("EMAIL_API", ""))
API_URL = os.getenv("CDS_API_URL", os.getenv("API_URL", "https://ecds.ecmwf.int/api"))
KEY_API = os.getenv("CDS_API_KEY", os.getenv("KEY_API", ""))


# GCM S2S KEY
CONTROL_TYPE, PERTURBED_TYPE = 'control_forecast', 'perturbed_forecast'
ECMWF_CODE, JMA_CODE, KMA_CODE, NCEP_CODE = 'ecmwf', 'jma', 'kma', 'ncep' 
ECMWF_MEMBERS, JMA_MEMBERS, KMA_MEMBERS, NCEP_MEMBERS = 100, 4, 7, 15
ECMWF_STEPS, JMA_STEPS, KMA_STEPS, NCEP_STEPS = 1104, 816, 1440, 1056
AREA = [20, 85, -20, 150] # Just for initial download

PRECIP_VAR_CODE = 'total_precipitation'; LEVEL_VAR_SURFACE = 'single_level'
T2M_VAR_CODE, D2M_VAR_CODE, SRDS_VAR_CODE = '2_m_temperature', '2_m_dewpoint_temperature', 'surface_solar_radiation_downwards'

# DIRECTORY FOR SAVE THE DATA
parent_path = Path(__file__).resolve().parent
current_path = Path(__file__).resolve().parent.parent

RAW_DIR = str(parent_path / "RAW")
PROC_DIR = str(parent_path / "PROCESSED")
LOGS_PATH = str(parent_path / "logs")

# DURATION DATABASE
RETENTION_DAYS = 10
LATENCY_PULLING_DAYS = 3