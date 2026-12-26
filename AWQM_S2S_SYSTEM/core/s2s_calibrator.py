"""
s2s_calibrator.py
-----------------
Distribution alignment (Bias-Variance / Quantile Shift Calibration) between
S2S climate operational drivers and historical AWS observations.

Addresses two known S2S artifacts observed in CIS_Pekalongan:
1. Systematic offset between 1km SRDRN grid mean and point AWS sensor
   (e.g., S2S Jeruksari Tavg ~26.1C vs AWS2 ~28.5C).
2. Under-dispersion (smoothed ensemble variance) in S2S daily series at long leads.
"""

import json
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import pandas as pd

from config_s2s import CALIBRATORS_DIR, S2S_CLIMATE_VARS, AWS_TO_S2S_LOC


class S2SClimateCalibrator:
    def __init__(self):
        self.params: Dict[str, Dict[str, float]] = {}

    def fit(self, aws_df: pd.DataFrame, s2s_central_df: pd.DataFrame) -> "S2SClimateCalibrator":
        """
        Fits per-(Location, ClimateVar) calibration parameters comparing historical
        AWS observations against operational S2S climate series (matched by month
        when possible, with fallback to overall distribution).
        """
        s2s_months = pd.to_datetime(s2s_central_df["Valid_Date"]).dt.month.unique().tolist()
        aws_months = pd.to_datetime(aws_df["Waktu"]).dt.month

        aws_sub = aws_df[aws_months.isin(s2s_months)]
        if len(aws_sub) < 20:
            aws_sub = aws_df

        self.params = {}
        for loc in AWS_TO_S2S_LOC.values():
            for var_name, spec in S2S_CLIMATE_VARS.items():
                col = f"{loc}_{var_name}"
                if col not in aws_sub.columns or col not in s2s_central_df.columns:
                    continue
                obs = pd.to_numeric(aws_sub[col], errors="coerce").dropna()
                sim = pd.to_numeric(s2s_central_df[col], errors="coerce").dropna()
                if len(obs) < 10 or len(sim) < 5:
                    continue

                obs_mean = float(obs.mean())
                sim_mean = float(sim.mean())
                obs_std = float(max(obs.std(ddof=1), 1e-4))
                sim_std = float(max(sim.std(ddof=1), 1e-4))

                if var_name == "Precip":
                    # Bounded multiplicative scaling to preserve zero/wet-day structure
                    ratio = obs_mean / max(sim_mean, 0.25)
                    scale_factor = float(np.clip(ratio, 0.5, 2.5))
                    self.params[col] = {
                        "mode": "precip_scale",
                        "obs_mean": obs_mean,
                        "sim_mean": sim_mean,
                        "scale_factor": scale_factor,
                        "clip_lo": float(spec["clip"][0]),
                        "clip_hi": float(spec["clip"][1]),
                    }
                else:
                    # Damped mean-variance alignment (prevents runaway inflation when sim_std ~ 0.005)
                    raw_gain = obs_std / max(sim_std, 0.15 * obs_std)
                    gain = float(np.clip(raw_gain, 0.5, 2.0))
                    # Limit mean shift to physically plausible station-grid bias
                    max_shift = 4.0 if var_name in ("Tavg", "Tmin", "Tmax", "D2M") else (
                        15.0 if var_name == "RH" else (8.0 if var_name == "SSRD" else 2.0)
                    )
                    shift = float(np.clip(obs_mean - sim_mean, -max_shift, max_shift))
                    self.params[col] = {
                        "mode": "affine",
                        "obs_mean": obs_mean,
                        "sim_mean": sim_mean,
                        "shift": shift,
                        "gain": gain,
                        "clip_lo": float(spec["clip"][0]),
                        "clip_hi": float(spec["clip"][1]),
                    }

        return self

    def transform(self, s2s_df: pd.DataFrame) -> pd.DataFrame:
        """Applies calibrated shift/scaling to a S2S driver DataFrame and recomputes watershed metrics."""
        out = s2s_df.copy()
        for col, p in self.params.items():
            if col not in out.columns:
                continue
            vals = pd.to_numeric(out[col], errors="coerce")
            if p["mode"] == "precip_scale":
                adj = vals * p["scale_factor"]
            else:
                adj = (p["sim_mean"] + p["shift"]) + p["gain"] * (vals - p["sim_mean"])
            out[col] = adj.clip(p["clip_lo"], p["clip_hi"])

        # Recompute watershed aggregates with calibrated precipitation & meteorology
        from connectors.s2s_climate_connector import S2SClimateConnector
        out = S2SClimateConnector._append_watershed_aggregates(out)
        return out

    def save(self, directory: Optional[Path] = None) -> Path:
        out_dir = Path(directory) if directory else CALIBRATORS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "s2s_aws_calibrator.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.params, f, indent=2)
        return path

    @classmethod
    def load(cls, directory: Optional[Path] = None) -> Optional["S2SClimateCalibrator"]:
        out_dir = Path(directory) if directory else CALIBRATORS_DIR
        path = out_dir / "s2s_aws_calibrator.json"
        if not path.exists():
            return None
        cal = cls()
        with open(path, "r", encoding="utf-8") as f:
            cal.params = json.load(f)
        return cal
