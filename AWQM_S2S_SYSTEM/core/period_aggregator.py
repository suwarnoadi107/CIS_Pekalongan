"""
period_aggregator.py
--------------------
Aggregates daily seamless AWQ S2S trajectories into BOTH:
1. Weekly Probabilistic Outlooks  (W1..W5: 7-day bins, W5 = 6 days)
2. Dasarian Probabilistic Outlooks (D1: H1-10, D2: H11-20, D3: H21-34)

Computes exact threshold exceedance probabilities (Prob_Normal, Prob_Waspada,
Prob_Siaga, Prob_Kritis summing strictly to 1.0), anomaly tercile category,
multi-GCM consensus (GCM_Agreement_Pct), and objective Skill_Confidence.
"""

from datetime import datetime
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from config_s2s import (
    WEEKLY_BINS,
    DASARIAN_BINS,
    GCM_MODELS,
    VARIABLE_META,
    STATUS_RANK,
    get_threshold_spec,
)


def _sample_from_five_quantiles(p10: float, p25: float, p50: float, p75: float, p90: float, n_pts: int = 41) -> np.ndarray:
    """
    Reconstructs a smooth piecewise-linear quantile distribution from
    (P10, P25, P50, P75, P90) for accurate threshold exceedance probability estimation.
    """
    qs = np.array([0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98])
    tail_lo = p10 - 0.65 * max(p25 - p10, 1e-6)
    tail_hi = p90 + 0.65 * max(p90 - p75, 1e-6)
    vals = np.array([tail_lo, p10, p25, p50, p75, p90, tail_hi], dtype=float)
    vals = np.maximum.accumulate(vals)
    grid = np.linspace(0.02, 0.98, n_pts)
    return np.interp(grid, qs, vals)


def classify_values_to_status_probs(
    samples: np.ndarray,
    station: str,
    variable: str,
) -> Dict[str, float]:
    """Computes mutually exclusive probabilities for NORMAL, WASPADA, SIAGA, AWAS / KRITIS."""
    spec = get_threshold_spec(station, variable)
    mode = spec["threshold_mode"]
    th = spec["thresholds"]
    arr = np.asarray(samples, dtype=float)
    n = max(len(arr), 1)

    if mode == "low_bad":
        is_crit = arr < th["kritis"]
        is_siaga = (~is_crit) & (arr < th["siaga"])
        is_wasp = (~is_crit) & (~is_siaga) & (arr < th["waspada"])
    elif mode == "high_bad":
        is_crit = arr >= th["kritis"]
        is_siaga = (~is_crit) & (arr >= th["siaga"])
        is_wasp = (~is_crit) & (~is_siaga) & (arr >= th["waspada"])
    else:  # band_bad
        is_crit = (arr < th["kritis_low"]) | (arr > th["kritis_high"])
        is_siaga = (~is_crit) & ((arr < th["siaga_low"]) | (arr > th["siaga_high"]))
        is_wasp = (~is_crit) & (~is_siaga) & ((arr < th["waspada_low"]) | (arr > th["waspada_high"]))

    p_crit = float(np.sum(is_crit)) / n
    p_siaga = float(np.sum(is_siaga)) / n
    p_wasp = float(np.sum(is_wasp)) / n
    p_norm = max(0.0, 1.0 - (p_crit + p_siaga + p_wasp))

    # Normalize strictly to 1.0000
    total = p_norm + p_wasp + p_siaga + p_crit
    if total <= 0:
        return {"NORMAL": 1.0, "WASPADA": 0.0, "SIAGA": 0.0, "AWAS / KRITIS": 0.0}
    return {
        "NORMAL": round(p_norm / total, 4),
        "WASPADA": round(p_wasp / total, 4),
        "SIAGA": round(p_siaga / total, 4),
        "AWAS / KRITIS": round(p_crit / total, 4),
    }


def _select_dominant_status(probs: Dict[str, float]) -> str:
    """
    Selects operational status from exceedance probabilities:
    - AWAS / KRITIS if P(Kritis) >= 0.35
    - SIAGA if P(Siaga + Kritis) >= 0.45
    - WASPADA if P(Waspada + Siaga + Kritis) >= 0.50
    - otherwise NORMAL
    """
    if probs["AWAS / KRITIS"] >= 0.35:
        return "AWAS / KRITIS"
    if (probs["SIAGA"] + probs["AWAS / KRITIS"]) >= 0.45:
        return "SIAGA"
    if (probs["WASPADA"] + probs["SIAGA"] + probs["AWAS / KRITIS"]) >= 0.50:
        return "WASPADA"
    return "NORMAL"


class PeriodAggregator:
    def __init__(
        self,
        climatology_map: Dict[Tuple[str, str], Dict[str, object]],
        skill_registry: Dict[str, Dict[str, object]],
    ):
        self.climatology_map = climatology_map
        self.skill_registry = skill_registry

    def _aggregate_for_bins(
        self,
        daily_df: pd.DataFrame,
        bin_col: str,
        bins: List[Tuple[str, int, int]],
        period_type: str,
    ) -> pd.DataFrame:
        if daily_df.empty:
            return pd.DataFrame()

        generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        df_all = daily_df[daily_df["GCM"] == "ALL"].copy()
        df_gcms = daily_df[daily_df["GCM"].isin(GCM_MODELS)].copy()

        rows = []
        for (station, variable), grp in df_all.groupby(["Station", "Variable"], sort=True):
            meta = VARIABLE_META[variable]
            clim = self.climatology_map.get((station, variable), {})
            p33 = float(clim.get("p33", 0.0))
            p67 = float(clim.get("p67", 0.0))
            skill_entry = self.skill_registry.get(f"{station}|{variable}", {})
            base_conf = str(skill_entry.get("skill_confidence", "Medium"))

            gcm_sub = df_gcms[(df_gcms["Station"] == station) & (df_gcms["Variable"] == variable)]

            for bin_label, d_start, d_end in bins:
                sub = grp[grp[bin_col] == bin_label].sort_values("Lead_Day")
                if sub.empty:
                    continue

                init_date = str(sub["Init_Date"].iloc[0])
                start_date = str(sub["Valid_Date"].iloc[0])
                end_date = str(sub["Valid_Date"].iloc[-1])

                p10 = float(sub["P10"].mean())
                p25 = float(sub["P25"].mean())
                p50 = float(sub["Median_P50"].mean())
                mean_v = float(sub["Mean"].mean())
                p75 = float(sub["P75"].mean())
                p90 = float(sub["P90"].mean())
                clim_mean = float(sub["Climatology_Mean"].mean())
                anomaly = mean_v - clim_mean

                # Period extreme risk value (tail-sensitive)
                if meta["extreme_type"] == "min":
                    extreme_val = float(sub["P25"].min())
                else:
                    extreme_val = float(sub["P75"].max())

                # Anomaly tercile classification aligned with seasonal climatology (±0.43 sigma)
                g_std = float(max(clim.get("global_std", 1.0), 1e-4))
                tercile_band = 0.43 * g_std
                if anomaly < -tercile_band:
                    anom_cat = "BELOW_NORMAL"
                elif anomaly > tercile_band:
                    anom_cat = "ABOVE_NORMAL"
                else:
                    anom_cat = "NEAR_NORMAL"

                # Build pooled distribution across all days in period for threshold probabilities
                day_samples = [
                    _sample_from_five_quantiles(r["P10"], r["P25"], r["Median_P50"], r["P75"], r["P90"])
                    for _, r in sub.iterrows()
                ]
                pooled_samples = np.concatenate(day_samples)
                probs = classify_values_to_status_probs(pooled_samples, station, variable)
                dom_status = _select_dominant_status(probs)

                # Fix rounding drift so 4 probabilities sum strictly to 1.0000
                p_norm = probs["NORMAL"]
                p_wasp = probs["WASPADA"]
                p_siaga = probs["SIAGA"]
                p_crit = probs["AWAS / KRITIS"]
                drift = round(1.0 - (p_norm + p_wasp + p_siaga + p_crit), 4)
                p_norm = round(max(0.0, p_norm + drift), 4)

                # Multi-GCM anomaly direction consensus (ECMWF, JMA, KMA)
                gcm_bin = gcm_sub[gcm_sub[bin_col] == bin_label]
                if not gcm_bin.empty:
                    gcm_anoms = []
                    for g in GCM_MODELS:
                        gg = gcm_bin[gcm_bin["GCM"] == g]
                        if not gg.empty:
                            ga = float(gg["Mean"].mean() - gg["Climatology_Mean"].mean())
                            gcm_anoms.append(1 if ga >= 0 else -1)
                    if gcm_anoms:
                        pos_cnt = sum(1 for x in gcm_anoms if x > 0)
                        neg_cnt = len(gcm_anoms) - pos_cnt
                        gcm_agree = round(100.0 * max(pos_cnt, neg_cnt) / len(gcm_anoms), 1)
                    else:
                        gcm_agree = 100.0
                else:
                    gcm_agree = 100.0

                # Lead-degraded confidence: downgrade 1 step in W4-W5 / D3 if not Tier 1
                conf = base_conf
                if d_start >= 21 and meta["tier"] == "Tier_3_RiskIndex":
                    conf = "Low"
                elif d_start >= 22 and base_conf == "High" and meta["tier"] != "Tier_1_Numeric":
                    conf = "Medium"

                row = {
                    "Init_Date": init_date,
                    "Generated_At": generated_at,
                    "Period_Type": period_type,
                    "Period_Bin": bin_label,
                    "Lead_Start": d_start,
                    "Lead_End": d_end,
                    "Start_Date": start_date,
                    "End_Date": end_date,
                    "Station": station,
                    "Variable": variable,
                    "Unit": meta["unit"],
                    "Predictability_Tier": meta["tier"],
                    "P10": round(p10, 4),
                    "P25": round(p25, 4),
                    "Median_P50": round(p50, 4),
                    "Mean": round(mean_v, 4),
                    "P75": round(p75, 4),
                    "P90": round(p90, 4),
                    "Period_Extreme_Risk_Val": round(extreme_val, 4),
                    "Climatology_Mean": round(clim_mean, 4),
                    "Anomaly": round(anomaly, 4),
                    "Anomaly_Category": anom_cat,
                    "Prob_Normal": p_norm,
                    "Prob_Waspada": p_wasp,
                    "Prob_Siaga": p_siaga,
                    "Prob_Kritis": p_crit,
                    "Dominant_Status": dom_status,
                    "GCM_Agreement_Pct": gcm_agree,
                    "Skill_Confidence": conf,
                }
                rows.append(row)

        return pd.DataFrame(rows)

    def aggregate_weekly(self, daily_df: pd.DataFrame) -> pd.DataFrame:
        return self._aggregate_for_bins(daily_df, bin_col="Week_Bin", bins=WEEKLY_BINS, period_type="WEEKLY")

    def aggregate_dasarian(self, daily_df: pd.DataFrame) -> pd.DataFrame:
        return self._aggregate_for_bins(daily_df, bin_col="Dasarian_Bin", bins=DASARIAN_BINS, period_type="DASARIAN")
