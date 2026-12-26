"""
config_s2s.py
-------------
Central configuration for AWQM_S2S_SYSTEM (Subsystem 7 of CIS_Pekalongan):
Sub-Seasonal Water Quality Outlook & Probabilistic Early Warning System
(Horizon: 1-34 Days | Weekly W1-W5 & Dasarian D1-D3 | Per AWQ Station).
"""

from pathlib import Path
from typing import Dict, List, Tuple, Any

# ==============================================================================
# 1. BASE & UPSTREAM PATHS (READ-ONLY UPSTREAM CONNECTIONS)
# ==============================================================================
S2S_AWQ_ROOT = Path(__file__).resolve().parent
CIS_ROOT = S2S_AWQ_ROOT.parent

# Upstream: AWQM 10-Day Forecast System (Centralized Output)
FORECAST10D_ROOT = CIS_ROOT / "AWQM_FORECAST_SYSTEM"
CLEAN_DATASET_DIR = FORECAST10D_ROOT / "AWQM_MODEL_TRAINING_AUTOMATIC" / "_1_DATA_QC" / "CLEAN_DATASET"
FORECAST10D_OUTPUT_DIR = CIS_ROOT / "Output" / "WaterQuality_Forecast"
FORECAST10D_CORRECTION_SUMMARY = (
    FORECAST10D_ROOT / "AWQM_FORECAST" / "CORRECTION_MODEL" / "comparison_summary_by_variable.csv"
)

# Upstream: S2S Climate 1 km Operational Output (Centralized Output)
S2S_CLIMATE_OUTPUT_DIR = CIS_ROOT / "Output" / "Weather_S2S"

# Local Directories
MODELS_DIR = S2S_AWQ_ROOT / "models"
CALIBRATORS_DIR = MODELS_DIR / "calibrators"
RESPONSE_MODELS_DIR = MODELS_DIR / "response_models"
TIDAL_MODELS_DIR = MODELS_DIR / "tidal_harmonics"
SKILL_REGISTRY_PATH = MODELS_DIR / "model_skill_registry.json"

OUTPUT_DIR = CIS_ROOT / "Output" / "WaterQuality_S2S"
ARCHIVE_DIR = S2S_AWQ_ROOT / "_archive"
LOGS_DIR = S2S_AWQ_ROOT / "logs"

for _d in [MODELS_DIR, CALIBRATORS_DIR, RESPONSE_MODELS_DIR, TIDAL_MODELS_DIR, OUTPUT_DIR, ARCHIVE_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 2. HORIZON, PERIOD BINS & SEAMLESS BLENDING SCHEDULE
# ==============================================================================
HORIZON_DAYS = 34
GCM_MODELS = ["ECMWF", "JMA", "KMA"]
ALL_GCM_LABELS = ["ECMWF", "JMA", "KMA", "ALL"]

# Weekly aggregation bins (inclusive Lead_Day ranges)
WEEKLY_BINS: List[Tuple[str, int, int]] = [
    ("W1", 1, 7),
    ("W2", 8, 14),
    ("W3", 15, 21),
    ("W4", 22, 28),
    ("W5", 29, 34),
]

# Dasarian (10-day) aggregation bins (inclusive Lead_Day ranges)
DASARIAN_BINS: List[Tuple[str, int, int]] = [
    ("D1", 1, 10),
    ("D2", 11, 20),
    ("D3", 21, 34),
]

# Seamless blending weight for S2S model (0.0 = pure 10D forecast, 1.0 = pure S2S model)
def get_s2s_blend_weight(lead_day: int) -> Tuple[float, str]:
    if lead_day <= 7:
        return 0.0, "10D_Forecast"
    if lead_day == 8:
        return 0.25, "Blended"
    if lead_day == 9:
        return 0.50, "Blended"
    if lead_day == 10:
        return 0.75, "Blended"
    return 1.0, "S2S_Model"


def map_lead_day_to_week(lead_day: int) -> str:
    for label, d_start, d_end in WEEKLY_BINS:
        if d_start <= lead_day <= d_end:
            return label
    return "W5"


def map_lead_day_to_dasarian(lead_day: int) -> str:
    for label, d_start, d_end in DASARIAN_BINS:
        if d_start <= lead_day <= d_end:
            return label
    return "D3"


# ==============================================================================
# 3. STATION MAPPING & WATERSHED WEIGHTS (VERIFIED AGAINST CODEBASE)
# ==============================================================================
AWS_TO_S2S_LOC: Dict[str, str] = {
    "AWS1": "Krapyak",    # Pesisir Timur (+5m)
    "AWS2": "Jeruksari",  # Pesisir Barat (+3m)
    "AWS3": "Jolotigo",   # Hulu Tengah (+776m)
    "AWS4": "Simego",     # Hulu Atas (+1563m)
}
S2S_LOC_TO_AWS: Dict[str, str] = {v: k for k, v in AWS_TO_S2S_LOC.items()}

STATION_CONFIG: Dict[str, Dict[str, Any]] = {
    "AWQ1": {
        "aws": "AWS2",
        "s2s_loc": "Jeruksari",
        "marine": "MARINE_AWQ1_AWQ2.csv",
        "watershed_side": "west",
        "sector_role": "Akuakultur Tambak Pesisir Barat / Muara",
        "lat": -6.87,
        "lon": 109.66,
    },
    "AWQ2": {
        "aws": "AWS2",
        "s2s_loc": "Jeruksari",
        "marine": "MARINE_AWQ1_AWQ2.csv",
        "watershed_side": "west",
        "sector_role": "Estuari & Irigasi Pertanian Padi Pesisir Barat",
        "lat": -6.87,
        "lon": 109.66,
    },
    "AWQ3": {
        "aws": "AWS1",
        "s2s_loc": "Krapyak",
        "marine": "MARINE_AWQ3.csv",
        "watershed_side": "east",
        "sector_role": "Sungai Hilir Timur & Zona Industri Batik",
        "lat": -6.87,
        "lon": 109.69,
    },
}

WATERSHED_WEIGHTS_WEST: Dict[str, float] = {
    "Jeruksari": 0.35,  # AWS2
    "Jolotigo": 0.30,   # AWS3
    "Simego": 0.20,     # AWS4
    "Krapyak": 0.15,    # AWS1
}

WATERSHED_WEIGHTS_EAST: Dict[str, float] = {
    "Krapyak": 0.35,    # AWS1
    "Simego": 0.25,     # AWS4
    "Jolotigo": 0.25,   # AWS3
    "Jeruksari": 0.15,  # AWS2
}

# ==============================================================================
# 4. S2S CLIMATE VARIABLES & UNIT CONVERSION
# ==============================================================================
S2S_CLIMATE_VARS: Dict[str, Dict[str, Any]] = {
    "Precip": {"folder": "Precip", "csv": "s2s_precip_stations.csv", "scale": 1.0, "unit": "mm/hari", "clip": (0.0, 400.0)},
    "Tavg":   {"folder": "Tavg",   "csv": "s2s_tavg_stations.csv",   "scale": 1.0, "unit": "C",       "clip": (10.0, 45.0)},
    "Tmin":   {"folder": "Tmin",   "csv": "s2s_tmin_stations.csv",   "scale": 1.0, "unit": "C",       "clip": (8.0, 40.0)},
    "Tmax":   {"folder": "Tmax",   "csv": "s2s_tmax_stations.csv",   "scale": 1.0, "unit": "C",       "clip": (15.0, 48.0)},
    "D2M":    {"folder": "D2M",    "csv": "s2s_d2m_stations.csv",    "scale": 1.0, "unit": "C",       "clip": (5.0, 35.0)},
    "RH":     {"folder": "RH",     "csv": "s2s_rh_stations.csv",     "scale": 1.0, "unit": "%",       "clip": (20.0, 100.0)},
    "SSRD":   {"folder": "SSRD",   "csv": "s2s_ssrd_stations.csv",   "scale": 0.0864, "unit": "MJ/m2/day", "clip": (0.0, 35.0)},
    "Wind":   {"folder": "Wind",   "csv": "s2s_wind_stations.csv",   "scale": 1.0, "unit": "m/s",     "clip": (0.0, 25.0)},
}


# ==============================================================================
# 5. AWQ VARIABLES, PREDICTABILITY TIERS, PHYSICAL BOUNDS & EWS THRESHOLDS
# ==============================================================================
STATION_VARIABLES: Dict[str, List[str]] = {
    "AWQ1": [
        "Pasang Surut (cm)",
        "Suhu Air (C)",
        "pH",
        "DO (mg/L)",
        "BOD5 (mg/L)",
        "COD (mg/L)",
        "Salinitas (ppt)",
        "TDS (ppm)",
        "EC (µS/cm)",
    ],
    "AWQ2": [
        "Suhu Air (C)",
        "pH",
        "DO (mg/L)",
        "BOD5 (mg/L)",
        "COD (mg/L)",
        "Salinitas (ppt)",
        "TDS (ppm)",
        "EC (µS/cm)",
        "Turbidity (NTU)",
    ],
    "AWQ3": [
        "Pasang Surut (cm)",
        "Suhu Air (C)",
        "pH",
        "DO (mg/L)",
        "BOD5 (mg/L)",
        "COD (mg/L)",
        "Salinitas (ppt)",
        "TDS (ppm)",
        "EC (µS/cm)",
        "Turbidity (NTU)",
    ],
}

VARIABLE_META: Dict[str, Dict[str, Any]] = {
    "Pasang Surut (cm)": {
        "unit": "cm",
        "tier": "Tier_1_Numeric",
        "extreme_type": "max",
        "bounds": (-200.0, 200.0),
        "threshold_mode": "high_bad",
        "thresholds": {"waspada": 25.0, "siaga": 40.0, "kritis": 55.0},
    },
    "Suhu Air (C)": {
        "unit": "C",
        "tier": "Tier_1_Numeric",
        "extreme_type": "max",
        "bounds": (20.0, 40.0),
        "threshold_mode": "band_bad",
        "thresholds": {
            "waspada_low": 26.0, "waspada_high": 32.0,
            "siaga_low": 24.5,   "siaga_high": 33.5,
            "kritis_low": 23.0,  "kritis_high": 35.0,
        },
    },
    "Salinitas (ppt)": {
        "unit": "ppt",
        "tier": "Tier_1_Numeric",
        "extreme_type": "min",
        "bounds": (0.0, 45.0),
        "threshold_mode": "low_bad",
        "thresholds": {"waspada": 10.0, "siaga": 5.0, "kritis": 2.0},
    },
    "EC (µS/cm)": {
        "unit": "µS/cm",
        "tier": "Tier_1_Numeric",
        "extreme_type": "max",
        "bounds": (0.0, 80000.0),
        "threshold_mode": "high_bad",
        "thresholds": {"waspada": 1500.0, "siaga": 2500.0, "kritis": 4000.0},
    },
    "DO (mg/L)": {
        "unit": "mg/L",
        "tier": "Tier_1_Numeric",
        "extreme_type": "min",
        "bounds": (0.0, 20.0),
        "threshold_mode": "low_bad",
        "thresholds": {"waspada": 4.5, "siaga": 3.5, "kritis": 2.5},
    },
    "pH": {
        "unit": "pH",
        "tier": "Tier_2_Range",
        "extreme_type": "min",
        "bounds": (4.0, 11.5),
        "threshold_mode": "band_bad",
        "thresholds": {
            "waspada_low": 7.5, "waspada_high": 8.8,
            "siaga_low": 7.2,   "siaga_high": 9.2,
            "kritis_low": 6.8,  "kritis_high": 9.6,
        },
    },
    "Turbidity (NTU)": {
        "unit": "NTU",
        "tier": "Tier_2_Range",
        "extreme_type": "max",
        "bounds": (0.0, 5000.0),
        "threshold_mode": "high_bad",
        "thresholds": {"waspada": 100.0, "siaga": 300.0, "kritis": 700.0},
    },
    "TDS (ppm)": {
        "unit": "ppm",
        "tier": "Tier_2_Range",
        "extreme_type": "max",
        "bounds": (0.0, 1000.0),  # Hardware saturation limit
        "threshold_mode": "high_bad",
        "thresholds": {"waspada": 700.0, "siaga": 850.0, "kritis": 950.0},
    },
    "BOD5 (mg/L)": {
        "unit": "mg/L",
        "tier": "Tier_3_RiskIndex",
        "extreme_type": "max",
        "bounds": (0.0, 100.0),
        "threshold_mode": "high_bad",
        "thresholds": {"waspada": 10.0, "siaga": 15.0, "kritis": 25.0},
    },
    "COD (mg/L)": {
        "unit": "mg/L",
        "tier": "Tier_3_RiskIndex",
        "extreme_type": "max",
        "bounds": (0.0, 500.0),
        "threshold_mode": "high_bad",
        "thresholds": {"waspada": 50.0, "siaga": 85.0, "kritis": 110.0},
    },
}

# Station-specific threshold overrides (e.g., AWQ1 brackish pond vs AWQ2 paddy irrigation)
STATION_THRESHOLD_OVERRIDES: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("AWQ1", "EC (µS/cm)"): {
        "threshold_mode": "band_bad",
        "thresholds": {
            "waspada_low": 15000.0, "waspada_high": 48000.0,
            "siaga_low": 10000.0,   "siaga_high": 55000.0,
            "kritis_low": 5000.0,   "kritis_high": 65000.0,
        },
    },
    ("AWQ3", "Salinitas (ppt)"): {
        "threshold_mode": "high_bad",
        "thresholds": {"waspada": 5.0, "siaga": 12.0, "kritis": 20.0},
    },
    ("AWQ2", "Salinitas (ppt)"): {
        "threshold_mode": "high_bad",
        "thresholds": {"waspada": 2.0, "siaga": 4.0, "kritis": 8.0},
    },
}

STATUS_RANK = {"NORMAL": 0, "WASPADA": 1, "SIAGA": 2, "AWAS / KRITIS": 3}
STATUS_COLOR = {"NORMAL": "HIJAU", "WASPADA": "KUNING", "SIAGA": "ORANYE", "AWAS / KRITIS": "MERAH"}

# Initial-state persistence decay constants (days) per variable
PERSISTENCE_TAU_DAYS: Dict[str, float] = {
    "Pasang Surut (cm)": 2.5,
    "Suhu Air (C)": 4.0,
    "pH": 5.0,
    "DO (mg/L)": 3.5,
    "Salinitas (ppt)": 6.5,
    "EC (µS/cm)": 6.5,
    "TDS (ppm)": 6.0,
    "Turbidity (NTU)": 3.0,
    "BOD5 (mg/L)": 5.5,
    "COD (mg/L)": 5.5,
}


def get_threshold_spec(station: str, variable: str) -> Dict[str, Any]:
    if (station, variable) in STATION_THRESHOLD_OVERRIDES:
        return STATION_THRESHOLD_OVERRIDES[(station, variable)]
    meta = VARIABLE_META[variable]
    return {"threshold_mode": meta["threshold_mode"], "thresholds": meta["thresholds"]}
