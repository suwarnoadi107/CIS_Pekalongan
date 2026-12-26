"""
response_model.py
-----------------
Exogenous Climate-to-WQ Quantile Response Models (P10, P50, P90) with:
- LightGBM quantile regression (graceful fallback to sklearn GradientBoostingRegressor)
- Split Conformal Prediction calibration on chronological validation tail
- Station-Pooled Transfer Learning for short-history stations (e.g., AWQ3 with 133 days)
- Physical bounds enforcement & monotonic quantile sorting
"""

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import joblib
import numpy as np
import pandas as pd

from config_s2s import RESPONSE_MODELS_DIR, VARIABLE_META, PERSISTENCE_TAU_DAYS

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge


def _build_quantile_estimator(alpha: float, n_samples: int, random_state: int = 42):
    """Creates a regularized quantile regressor calibrated for 100-500 daily samples."""
    min_child = max(8, min(20, n_samples // 15))
    if HAS_LGBM:
        return lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=120,
            learning_rate=0.04,
            num_leaves=11,
            max_depth=4,
            min_child_samples=min_child,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=random_state,
            verbose=-1,
            n_jobs=1,
        )
    return GradientBoostingRegressor(
        loss="quantile",
        alpha=alpha,
        n_estimators=100,
        learning_rate=0.04,
        max_depth=3,
        min_samples_leaf=min_child,
        subsample=0.8,
        random_state=random_state,
    )


class QuantileWQResponseModel:
    """
    Exogenous quantile regression bundle (P10, P50, P90) + Split Conformal
    margin for one (Station, Variable) pair.
    """

    def __init__(self, station: str, variable: str):
        self.station = station
        self.variable = variable
        self.feature_cols: List[str] = []
        self.models: Dict[str, Any] = {}
        self.conformal_q: float = 0.0
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.n_train: int = 0
        self.is_pooled: bool = False
        self.station_offset: float = 0.0
        self.station_scale: float = 1.0
        self.engine_name: str = "LightGBM_Quantile" if HAS_LGBM else "Sklearn_GBDT_Quantile"
        self.is_constant: bool = False
        self.constant_value: float = 0.0

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        feature_cols: List[str],
        val_fraction: float = 0.20,
    ) -> "QuantileWQResponseModel":
        self.feature_cols = list(feature_cols)
        valid_mask = y.notna()
        Xv = X.loc[valid_mask, self.feature_cols].fillna(0.0).reset_index(drop=True)
        yv = pd.to_numeric(y.loc[valid_mask], errors="coerce").reset_index(drop=True)

        self.n_train = int(len(yv))
        if self.n_train == 0:
            self.is_constant = True
            self.constant_value = 0.0
            return self

        self.y_mean = float(yv.mean())
        self.y_std = float(yv.std(ddof=1)) if self.n_train > 1 else 0.0

        # Handle near-constant or saturated sensor series (e.g., Turbidity=0 or TDS=1000)
        if self.n_train < 25 or self.y_std < 1e-4:
            self.is_constant = True
            self.constant_value = float(yv.median())
            self.conformal_q = float(max(self.y_std, 1e-3))
            return self

        # Block out-of-fold conformal calibration across seasons (avoids single-season tail bias)
        n_blocks = 4 if self.n_train >= 120 else 3
        block_size = self.n_train // n_blocks
        oof_scores = []
        for b in range(n_blocks):
            val_start = b * block_size
            val_end = self.n_train if b == n_blocks - 1 else (b + 1) * block_size
            val_idx = np.arange(val_start, val_end)
            tr_idx = np.concatenate([np.arange(0, val_start), np.arange(val_end, self.n_train)])
            if len(tr_idx) < 25 or len(val_idx) < 5:
                continue
            X_tr_b, y_tr_b = Xv.iloc[tr_idx], yv.iloc[tr_idx]
            X_va_b, y_va_b = Xv.iloc[val_idx], yv.iloc[val_idx].to_numpy(dtype=float)

            est10 = _build_quantile_estimator(alpha=0.10, n_samples=len(y_tr_b)).fit(X_tr_b, y_tr_b)
            est90 = _build_quantile_estimator(alpha=0.90, n_samples=len(y_tr_b)).fit(X_tr_b, y_tr_b)
            p10_b = est10.predict(X_va_b)
            p90_b = est90.predict(X_va_b)
            lo_b_arr = np.minimum(p10_b, p90_b)
            hi_b_arr = np.maximum(p10_b, p90_b)
            oof_scores.append(np.maximum(lo_b_arr - y_va_b, y_va_b - hi_b_arr))

        if oof_scores:
            all_scores = np.concatenate(oof_scores)
            raw_q = float(max(0.0, np.quantile(all_scores, 0.78)))
            # Cap conformal margin at 0.85 * y_std so seasonal regime shifts do not over-inflate bands
            self.conformal_q = float(min(raw_q, 0.85 * self.y_std))
        else:
            self.conformal_q = float(0.25 * self.y_std)

        # Refit final quantile models on 100% of historical observations for production
        for q_label, alpha in [("p10", 0.10), ("p50", 0.50), ("p90", 0.90)]:
            est_full = _build_quantile_estimator(alpha=alpha, n_samples=len(yv))
            est_full.fit(Xv, yv)
            self.models[q_label] = est_full

        return self

    def fit_pooled_transfer(
        self,
        pooled_frames: List[Tuple[str, pd.DataFrame, pd.Series]],
        target_station: str,
        feature_cols: List[str],
    ) -> "QuantileWQResponseModel":
        """
        Station-pooled transfer training for short-history stations (e.g., AWQ3 < 240 days).
        Normalizes each station's target to z-score, fits a shared climate-response quantile
        model across all stations, then rescales back using target station's mean/std.
        """
        self.is_pooled = True
        self.engine_name = f"Pooled_{self.engine_name}"
        self.feature_cols = list(feature_cols) + ["stn_is_awq1", "stn_is_awq2", "stn_is_awq3"]

        X_parts = []
        z_parts = []
        target_y_vals = None

        for stn_id, X_df, y_ser in pooled_frames:
            mask = y_ser.notna()
            if mask.sum() < 15:
                continue
            ys = pd.to_numeric(y_ser.loc[mask], errors="coerce").dropna()
            if len(ys) < 15:
                continue
            Xs = X_df.loc[ys.index, feature_cols].fillna(0.0).copy()
            Xs["stn_is_awq1"] = 1.0 if stn_id == "AWQ1" else 0.0
            Xs["stn_is_awq2"] = 1.0 if stn_id == "AWQ2" else 0.0
            Xs["stn_is_awq3"] = 1.0 if stn_id == "AWQ3" else 0.0

            m_val = float(ys.mean())
            s_val = float(max(ys.std(ddof=1), 1e-4))
            if stn_id == target_station:
                self.station_offset = m_val
                self.station_scale = s_val
                self.y_mean = m_val
                self.y_std = s_val
                self.n_train = int(len(ys))
                target_y_vals = ys

            X_parts.append(Xs)
            z_parts.append((ys - m_val) / s_val)

        if not X_parts or target_y_vals is None:
            self.is_constant = True
            self.constant_value = self.y_mean
            return self

        X_all = pd.concat(X_parts, ignore_index=True)
        z_all = pd.concat(z_parts, ignore_index=True)

        # Out-of-fold conformal margin on target station blocks (prevents in-sample under-coverage)
        target_mask = (X_all[f"stn_is_{target_station.lower()}"] == 1.0).to_numpy()
        target_indices = np.where(target_mask)[0]
        non_target_indices = np.where(~target_mask)[0]
        oof_scores = []
        n_b = 3
        b_sz = max(1, len(target_indices) // n_b)
        for b in range(n_b):
            va_t = target_indices[b * b_sz : (len(target_indices) if b == n_b - 1 else (b + 1) * b_sz)]
            tr_t = np.setdiff1d(target_indices, va_t)
            tr_idx = np.concatenate([non_target_indices, tr_t])
            if len(va_t) < 5 or len(tr_idx) < 30:
                continue
            e10 = _build_quantile_estimator(alpha=0.10, n_samples=len(tr_idx)).fit(X_all.iloc[tr_idx], z_all.iloc[tr_idx])
            e90 = _build_quantile_estimator(alpha=0.90, n_samples=len(tr_idx)).fit(X_all.iloc[tr_idx], z_all.iloc[tr_idx])
            p10_v = e10.predict(X_all.iloc[va_t])
            p90_v = e90.predict(X_all.iloc[va_t])
            z_v = z_all.iloc[va_t].to_numpy(dtype=float)
            oof_scores.append(np.maximum(np.minimum(p10_v, p90_v) - z_v, z_v - np.maximum(p10_v, p90_v)))

        if oof_scores:
            raw_z_q = float(max(0.25, np.quantile(np.concatenate(oof_scores), 0.80)))
            self.conformal_q = float(min(raw_z_q, 1.05)) * self.station_scale
        else:
            self.conformal_q = 0.45 * self.station_scale

        # Refit final pooled quantile regressors on 100% of pooled samples
        for q_label, alpha in [("p10", 0.10), ("p50", 0.50), ("p90", 0.90)]:
            est = _build_quantile_estimator(alpha=alpha, n_samples=len(z_all))
            est.fit(X_all, z_all)
            self.models[q_label] = est
        return self

    def predict_quantiles(
        self,
        X: pd.DataFrame,
        lead_days: Optional[np.ndarray] = None,
        initial_anomaly: float = 0.0,
    ) -> Dict[str, np.ndarray]:
        """Predicts calibrated [p10, p50, p90] with optional initial-state decay & physical clipping."""
        n = len(X)
        lo_b, hi_b = VARIABLE_META[self.variable]["bounds"]

        if self.is_constant or not self.models:
            c = np.full(n, np.clip(self.constant_value, lo_b, hi_b), dtype=float)
            margin = max(self.conformal_q, 1e-3)
            return {
                "p10": np.clip(c - margin, lo_b, hi_b),
                "p50": c,
                "p90": np.clip(c + margin, lo_b, hi_b),
            }

        Xp = X.copy()
        if self.is_pooled:
            Xp["stn_is_awq1"] = 1.0 if self.station == "AWQ1" else 0.0
            Xp["stn_is_awq2"] = 1.0 if self.station == "AWQ2" else 0.0
            Xp["stn_is_awq3"] = 1.0 if self.station == "AWQ3" else 0.0

        Xm = Xp.reindex(columns=self.feature_cols, fill_value=0.0).fillna(0.0)
        raw_p10 = self.models["p10"].predict(Xm)
        raw_p50 = self.models["p50"].predict(Xm)
        raw_p90 = self.models["p90"].predict(Xm)

        if self.is_pooled:
            raw_p10 = self.station_offset + raw_p10 * self.station_scale
            raw_p50 = self.station_offset + raw_p50 * self.station_scale
            raw_p90 = self.station_offset + raw_p90 * self.station_scale

        # Apply Split Conformal margin symmetrically on outer quantiles
        q10 = np.minimum(raw_p10, raw_p50) - self.conformal_q
        q50 = raw_p50
        q90 = np.maximum(raw_p90, raw_p50) + self.conformal_q

        # Apply exponential initial-state persistence decay if recent obs is available
        if lead_days is not None and abs(initial_anomaly) > 1e-6:
            tau = PERSISTENCE_TAU_DAYS.get(self.variable, 5.0)
            decay = np.exp(-np.asarray(lead_days, dtype=float) / tau)
            shift = initial_anomaly * decay
            q10 = q10 + shift
            q50 = q50 + shift
            q90 = q90 + shift

        # Enforce physical bounds and strict monotonicity
        stacked = np.sort(np.vstack([q10, q50, q90]), axis=0)
        stacked = np.clip(stacked, lo_b, hi_b)

        return {
            "p10": stacked[0],
            "p50": stacked[1],
            "p90": stacked[2],
        }

    def save(self, directory: Optional[Path] = None) -> Path:
        out_dir = (Path(directory) if directory else RESPONSE_MODELS_DIR) / self.station
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_var = self.variable.replace("/", "-").replace(" ", "_").replace("µ", "u")
        path = out_dir / f"s2s_response_{self.station}_{safe_var}.joblib"
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, station: str, variable: str, directory: Optional[Path] = None) -> Optional["QuantileWQResponseModel"]:
        out_dir = (Path(directory) if directory else RESPONSE_MODELS_DIR) / station
        safe_var = variable.replace("/", "-").replace(" ", "_").replace("µ", "u")
        path = out_dir / f"s2s_response_{station}_{safe_var}.joblib"
        if not path.exists():
            return None
        return joblib.load(path)
