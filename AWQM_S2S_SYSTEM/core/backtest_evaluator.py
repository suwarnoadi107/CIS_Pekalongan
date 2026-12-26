"""
backtest_evaluator.py
---------------------
Chronological rolling-origin / holdout backtest evaluator for AWQM_S2S_SYSTEM.
Computes S2S probabilistic & multi-day aggregation metrics for BOTH:
- Weekly-Mean Skill Score vs Climatology (7-day windows)
- Dasarian-Mean Skill Score vs Climatology (10-day windows)
- Pinball/CRPS proxy across (P10, P50, P90)
- Brier Skill Score (BSS) for exceeding WASPADA threshold
- Empirical [P10, P90] Conformal Coverage (target ~80%)

Outputs objective `Skill_Confidence` ('High', 'Medium', 'Low') into
`models/model_skill_registry.json`.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from config_s2s import SKILL_REGISTRY_PATH, VARIABLE_META, get_threshold_spec
from core.response_model import QuantileWQResponseModel


def _pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def _exceeds_waspada(vals: np.ndarray, station: str, variable: str) -> np.ndarray:
    spec = get_threshold_spec(station, variable)
    mode = spec["threshold_mode"]
    th = spec["thresholds"]
    if mode == "low_bad":
        return (vals < th["waspada"]).astype(float)
    if mode == "high_bad":
        return (vals >= th["waspada"]).astype(float)
    return ((vals < th["waspada_low"]) | (vals > th["waspada_high"])).astype(float)


def _prob_exceeds_waspada_from_quantiles(p10: np.ndarray, p50: np.ndarray, p90: np.ndarray, station: str, variable: str) -> np.ndarray:
    probs = np.zeros(len(p50), dtype=float)
    qs = np.array([0.05, 0.10, 0.50, 0.90, 0.95])
    grid = np.linspace(0.05, 0.95, 21)
    for i in range(len(p50)):
        lo = p10[i] - 0.35 * max(p50[i] - p10[i], 1e-6)
        hi = p90[i] + 0.35 * max(p90[i] - p50[i], 1e-6)
        vals = np.maximum.accumulate(np.array([lo, p10[i], p50[i], p90[i], hi], dtype=float))
        draws = np.interp(grid, qs, vals)
        probs[i] = float(np.mean(_exceeds_waspada(draws, station, variable)))
    return probs


def _window_mean_mae(y_true: np.ndarray, y_pred: np.ndarray, window: int) -> float:
    if len(y_true) < window:
        return float(np.mean(np.abs(y_true - y_pred)))
    s_true = pd.Series(y_true).rolling(window).mean().dropna().to_numpy()
    s_pred = pd.Series(y_pred).rolling(window).mean().dropna().to_numpy()
    return float(np.mean(np.abs(s_true - s_pred)))


class S2SBacktestEvaluator:
    def evaluate_station_variable(
        self,
        station: str,
        variable: str,
        X: pd.DataFrame,
        y: pd.Series,
        feature_cols: List[str],
        pooled_frames: Optional[List[Tuple[str, pd.DataFrame, pd.Series]]] = None,
    ) -> Dict[str, object]:
        """Evaluates chronological holdout (last 25% of observations) against climatology."""
        valid_mask = y.notna()
        Xv = X.loc[valid_mask].reset_index(drop=True)
        yv = pd.to_numeric(y.loc[valid_mask], errors="coerce").reset_index(drop=True)
        n = len(yv)
        tier = VARIABLE_META[variable]["tier"]

        if n < 40 or float(yv.std(ddof=1)) < 1e-4:
            return {
                "station": station,
                "variable": variable,
                "n_obs": int(n),
                "tier": tier,
                "daily_mae_model": 0.0,
                "daily_mae_clim": 0.0,
                "weekly_mae_skill": 0.0,
                "dasarian_mae_skill": 0.0,
                "crps_proxy": 0.0,
                "brier_skill_score": 0.0,
                "coverage_p10_p90": 1.0,
                "skill_confidence": "Low" if n < 180 else "Medium",
                "note": "Constant or insufficient variance/samples",
            }

        split = int(round(n * 0.75))
        X_tr, y_tr = Xv.iloc[:split].reset_index(drop=True), yv.iloc[:split].reset_index(drop=True)
        X_te, y_te = Xv.iloc[split:].reset_index(drop=True), yv.iloc[split:].reset_index(drop=True)

        model = QuantileWQResponseModel(station, variable)
        if n < 240 and pooled_frames is not None:
            # Train pooled without peeking into test tail of target station
            tr_pooled = []
            for stn_id, pf_X, pf_y in pooled_frames:
                if stn_id == station:
                    m_valid = pf_y.notna()
                    idx_tr = pf_y.loc[m_valid].index[:split]
                    tr_pooled.append((stn_id, pf_X.loc[idx_tr], pf_y.loc[idx_tr]))
                else:
                    tr_pooled.append((stn_id, pf_X, pf_y))
            model.fit_pooled_transfer(tr_pooled, target_station=station, feature_cols=feature_cols)
        else:
            model.fit(X_tr, y_tr, feature_cols=feature_cols)

        preds = model.predict_quantiles(X_te)
        y_true = y_te.to_numpy(dtype=float)
        p10, p50, p90 = preds["p10"], preds["p50"], preds["p90"]

        # Climatology baseline (training mean)
        clim_val = float(y_tr.mean())
        clim_pred = np.full_like(y_true, clim_val)

        daily_mae_m = float(np.mean(np.abs(y_true - p50)))
        daily_mae_c = float(max(np.mean(np.abs(y_true - clim_pred)), 1e-6))

        w_mae_m = _window_mean_mae(y_true, p50, 7)
        w_mae_c = max(_window_mean_mae(y_true, clim_pred, 7), 1e-6)
        weekly_ss = float(1.0 - (w_mae_m / w_mae_c))

        d_mae_m = _window_mean_mae(y_true, p50, 10)
        d_mae_c = max(_window_mean_mae(y_true, clim_pred, 10), 1e-6)
        dasarian_ss = float(1.0 - (d_mae_m / d_mae_c))

        crps_proxy = float(
            (_pinball_loss(y_true, p10, 0.10) + _pinball_loss(y_true, p50, 0.50) + _pinball_loss(y_true, p90, 0.90)) / 3.0
        )
        coverage = float(np.mean((y_true >= p10) & (y_true <= p90)))

        # Brier Skill Score for WASPADA exceedance
        obs_event = _exceeds_waspada(y_true, station, variable)
        prob_m = _prob_exceeds_waspada_from_quantiles(p10, p50, p90, station, variable)
        clim_rate = float(np.mean(_exceeds_waspada(y_tr.to_numpy(dtype=float), station, variable)))
        bs_model = float(np.mean((prob_m - obs_event) ** 2))
        bs_clim = float(np.mean((clim_rate - obs_event) ** 2))
        bss = float(1.0 - (bs_model / bs_clim)) if bs_clim > 1e-5 else 0.0

        # Objective Skill_Confidence assignment
        if n < 200 or tier == "Tier_3_RiskIndex":
            conf = "Low"
        elif weekly_ss >= 0.10 and coverage >= 0.65 and tier == "Tier_1_Numeric":
            conf = "High"
        elif weekly_ss >= -0.05 and coverage >= 0.55:
            conf = "Medium"
        else:
            conf = "Low"

        return {
            "station": station,
            "variable": variable,
            "n_obs": int(n),
            "n_test": int(len(y_true)),
            "tier": tier,
            "engine": model.engine_name,
            "daily_mae_model": round(daily_mae_m, 4),
            "daily_mae_clim": round(daily_mae_c, 4),
            "weekly_mae_model": round(w_mae_m, 4),
            "weekly_mae_clim": round(w_mae_c, 4),
            "weekly_mae_skill": round(weekly_ss, 4),
            "dasarian_mae_model": round(d_mae_m, 4),
            "dasarian_mae_clim": round(d_mae_c, 4),
            "dasarian_mae_skill": round(dasarian_ss, 4),
            "crps_proxy": round(crps_proxy, 4),
            "brier_skill_score": round(bss, 4),
            "coverage_p10_p90": round(coverage, 4),
            "skill_confidence": conf,
        }

    @staticmethod
    def save_registry(registry: Dict[str, Dict[str, object]], path: Optional[Path] = None) -> Path:
        out_path = Path(path) if path else SKILL_REGISTRY_PATH
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "metrics": registry,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return out_path

    @staticmethod
    def load_registry(path: Optional[Path] = None) -> Dict[str, Dict[str, object]]:
        in_path = Path(path) if path else SKILL_REGISTRY_PATH
        if not in_path.exists():
            return {}
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("metrics", {})
