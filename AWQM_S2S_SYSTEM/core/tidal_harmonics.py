"""
tidal_harmonics.py
------------------
Astronomical long-period tidal harmonic regression & 34+ day extrapolation
for AWQ stations (replacing Copernicus Marine tide beyond Day 10).

Constituents modeled:
- Msf (14.765294 days): Lunisolar synodic fortnightly (Spring-Neap cycle)
- Mm  (27.554550 days): Lunar monthly (anomalistic)
- Ssa (182.62110 days): Solar semiannual
- Sa  (365.24220 days): Solar annual (monsoonal sea-level cycle)
"""

import json
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import pandas as pd

from config_s2s import TIDAL_MODELS_DIR

EPOCH_REF = pd.Timestamp("2025-01-01")
CONSTITUENTS_DAYS = {
    "Msf": 14.765294,
    "Mm": 27.554550,
    "Ssa": 182.62110,
    "Sa": 365.24220,
}


class TidalHarmonicModel:
    def __init__(self, station: str):
        self.station = station
        self.weights: Optional[np.ndarray] = None
        self.residual_std: float = 10.0
        self.mean_level: float = 0.0
        self.constituents = list(CONSTITUENTS_DAYS.keys())
        self.fitted: bool = False

    @staticmethod
    def _design_matrix(dates: pd.Series) -> np.ndarray:
        dt = pd.to_datetime(dates)
        elapsed = (dt - EPOCH_REF).dt.total_seconds().to_numpy(dtype=float) / 86400.0
        cols = [np.ones_like(elapsed)]
        for period in CONSTITUENTS_DAYS.values():
            omega = 2.0 * np.pi / period
            cols.append(np.sin(omega * elapsed))
            cols.append(np.cos(omega * elapsed))
        return np.column_stack(cols)

    def fit(self, dates: pd.Series, tide_cm: pd.Series, ridge_alpha: float = 1.0) -> "TidalHarmonicModel":
        df = pd.DataFrame({"date": pd.to_datetime(dates), "y": pd.to_numeric(tide_cm, errors="coerce")}).dropna()
        if len(df) < 20:
            self.mean_level = float(df["y"].mean()) if len(df) > 0 else 0.0
            self.weights = np.zeros(1 + 2 * len(CONSTITUENTS_DAYS), dtype=float)
            self.weights[0] = self.mean_level
            self.residual_std = float(df["y"].std()) if len(df) > 2 else 10.0
            self.fitted = True
            return self

        X = self._design_matrix(df["date"])
        y = df["y"].to_numpy(dtype=float)

        # Ridge regularization on harmonic coefficients (not intercept)
        reg = np.eye(X.shape[1]) * ridge_alpha
        reg[0, 0] = 0.0
        # Stronger regularization on annual/semi-annual when series < 250 days
        if len(df) < 250:
            reg[-4:, -4:] *= 25.0

        self.weights = np.linalg.solve(X.T @ X + reg, X.T @ y)
        preds = X @ self.weights
        resid = y - preds
        self.mean_level = float(self.weights[0])
        self.residual_std = float(max(np.std(resid, ddof=1), 1.0))
        self.fitted = True
        return self

    def predict(self, dates: pd.Series) -> pd.DataFrame:
        dt = pd.to_datetime(dates)
        elapsed = (dt - EPOCH_REF).dt.total_seconds().to_numpy(dtype=float) / 86400.0
        X = self._design_matrix(dt)
        if self.weights is not None:
            tide_pred = X @ self.weights
        else:
            tide_pred = np.full(len(dt), self.mean_level, dtype=float)

        msf_sin = np.sin(2.0 * np.pi * elapsed / CONSTITUENTS_DAYS["Msf"])
        msf_cos = np.cos(2.0 * np.pi * elapsed / CONSTITUENTS_DAYS["Msf"])
        mm_sin = np.sin(2.0 * np.pi * elapsed / CONSTITUENTS_DAYS["Mm"])
        mm_cos = np.cos(2.0 * np.pi * elapsed / CONSTITUENTS_DAYS["Mm"])

        # Spring tide index in [-1, 1] normalized from fortnightly+monthly harmonic component
        if self.weights is not None:
            fortnightly_comp = X[:, 1:5] @ self.weights[1:5]
            scale = max(float(np.max(np.abs(fortnightly_comp))), 1.0)
            spring_idx = np.clip(fortnightly_comp / scale, -1.0, 1.0)
        else:
            spring_idx = msf_cos

        return pd.DataFrame({
            "tide_harmonic_cm": tide_pred,
            "tide_Msf_sin": msf_sin,
            "tide_Msf_cos": msf_cos,
            "tide_Mm_sin": mm_sin,
            "tide_Mm_cos": mm_cos,
            "spring_tide_idx": spring_idx,
        })

    def save(self, directory: Optional[Path] = None) -> Path:
        out_dir = Path(directory) if directory else TIDAL_MODELS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"tidal_harmonic_{self.station}.json"
        payload = {
            "station": self.station,
            "weights": self.weights.tolist() if self.weights is not None else [],
            "residual_std": self.residual_std,
            "mean_level": self.mean_level,
            "constituents": self.constituents,
            "fitted": self.fitted,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return path

    @classmethod
    def load(cls, station: str, directory: Optional[Path] = None) -> Optional["TidalHarmonicModel"]:
        out_dir = Path(directory) if directory else TIDAL_MODELS_DIR
        path = out_dir / f"tidal_harmonic_{station}.json"
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        model = cls(station=station)
        model.weights = np.array(data["weights"], dtype=float) if data.get("weights") else None
        model.residual_std = float(data.get("residual_std", 10.0))
        model.mean_level = float(data.get("mean_level", 0.0))
        model.fitted = bool(data.get("fitted", False))
        return model
