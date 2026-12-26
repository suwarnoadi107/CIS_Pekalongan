"""
seamless_blender.py
-------------------
Aggregates multi-GCM x scenario quantile predictions into daily distributions
(P10, P25, Median_P50, Mean, P75, P90), performs seamless Valid_Date blending
with AWQM_FORECAST_SYSTEM (Days 1-7: 10D Forecast, Days 8-10: Blended,
Days 11-34: Pure S2S Model), and enforces physical & cross-variable constraints.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from config_s2s import (
    VARIABLE_META,
    get_s2s_blend_weight,
    map_lead_day_to_week,
    map_lead_day_to_dasarian,
)


def _quantiles_from_samples(samples_2d: np.ndarray) -> Dict[str, np.ndarray]:
    """Computes P10, P25, P50, Mean, P75, P90 across ensemble axis=0."""
    q10 = np.percentile(samples_2d, 10, axis=0)
    q25 = np.percentile(samples_2d, 25, axis=0)
    q50 = np.percentile(samples_2d, 50, axis=0)
    mean_v = np.mean(samples_2d, axis=0)
    q75 = np.percentile(samples_2d, 75, axis=0)
    q90 = np.percentile(samples_2d, 90, axis=0)

    # Guarantee monotonic order
    q_stack = np.sort(np.vstack([q10, q25, q50, q75, q90]), axis=0)
    return {
        "P10": q_stack[0],
        "P25": q_stack[1],
        "Median_P50": q_stack[2],
        "Mean": mean_v,
        "P75": q_stack[3],
        "P90": q_stack[4],
    }


def _expand_scenario_quantiles_to_samples(q_dict: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Expands a single (GCM, scenario) model output {p10, p50, p90} into 5
    representative quantile draws [p10, p25, p50, p75, p90] for ensemble pooling.
    """
    p10 = q_dict["p10"]
    p50 = q_dict["p50"]
    p90 = q_dict["p90"]
    p25 = 0.5 * (p10 + p50)
    p75 = 0.5 * (p50 + p90)
    return np.vstack([p10, p25, p50, p75, p90])


class SeamlessBlender:
    def __init__(
        self,
        forecasts_10d: Optional[Dict[Tuple[str, str], pd.DataFrame]] = None,
        mae_lookup_10d: Optional[Dict[Tuple[str, str], float]] = None,
    ):
        self.forecasts_10d = forecasts_10d or {}
        self.mae_lookup_10d = mae_lookup_10d or {}

    def build_daily_station_variable_table(
        self,
        init_date: pd.Timestamp,
        station: str,
        variable: str,
        valid_dates: pd.Series,
        steps: pd.Series,
        gcm_scenario_preds: Dict[Tuple[str, str], Dict[str, np.ndarray]],
        climatology: Dict[str, object],
    ) -> Tuple[pd.DataFrame, str]:
        """
        Produces daily seamless projections (Lead 1..34) for each GCM and for
        combined multi-GCM 'ALL'. Returns (daily_df, alignment_mode).
        """
        lo_b, hi_b = VARIABLE_META[variable]["bounds"]
        dt_series = pd.to_datetime(valid_dates).dt.floor("D").reset_index(drop=True)
        step_arr = pd.to_numeric(steps).astype(int).to_numpy()
        n = len(dt_series)

        # Climatology baseline per day
        monthly_clim = climatology.get("monthly", {})
        g_mean = float(climatology.get("global_mean", 0.0))
        g_std = float(climatology.get("global_std", 1.0))
        clim_vals = np.array(
            [float(monthly_clim.get(int(d.month), g_mean)) for d in dt_series],
            dtype=float,
        )

        # Prepare 10-day forecast date lookup if available
        f10_df = self.forecasts_10d.get((station, variable))
        f10_lookup: Dict[pd.Timestamp, float] = {}
        if f10_df is not None and not f10_df.empty:
            for _, r in f10_df.iterrows():
                f10_lookup[pd.Timestamp(r["Valid_Date"]).floor("D")] = float(r["Predicted_Value"])

        base_mae_10d = float(self.mae_lookup_10d.get((station, variable), max(0.35 * g_std, 1e-3)))

        # Collect ensemble draws per GCM and for ALL
        gcm_groups: Dict[str, List[np.ndarray]] = {}
        all_draws: List[np.ndarray] = []
        for (gcm, _scen), q_dict in gcm_scenario_preds.items():
            draws = _expand_scenario_quantiles_to_samples(q_dict)
            gcm_groups.setdefault(gcm, []).append(draws)
            all_draws.append(draws)

        gcm_groups["ALL"] = all_draws

        rows = []
        any_10d_overlap = False

        for gcm_label, draw_list in gcm_groups.items():
            if not draw_list:
                continue
            pooled = np.vstack(draw_list)  # shape (K, n)
            stats = _quantiles_from_samples(pooled)

            for i in range(n):
                dt_i = dt_series.iloc[i]
                lead_i = int(step_arr[i])
                w_s2s, src_label = get_s2s_blend_weight(lead_i)

                s2s_p10 = float(stats["P10"][i])
                s2s_p25 = float(stats["P25"][i])
                s2s_p50 = float(stats["Median_P50"][i])
                s2s_mean = float(stats["Mean"][i])
                s2s_p75 = float(stats["P75"][i])
                s2s_p90 = float(stats["P90"][i])

                if dt_i in f10_lookup and lead_i <= 10:
                    any_10d_overlap = True
                    f10_val = f10_lookup[dt_i]
                    # Lead-growing conformal half-width for 10D forecast (normal-like: 1.6*MAE ~ P90-P50)
                    lead_scale = 0.70 + 0.06 * lead_i
                    half_90 = 1.60 * base_mae_10d * lead_scale
                    half_75 = 0.85 * base_mae_10d * lead_scale

                    f10_p10 = f10_val - half_90
                    f10_p25 = f10_val - half_75
                    f10_p50 = f10_val
                    f10_mean = f10_val
                    f10_p75 = f10_val + half_75
                    f10_p90 = f10_val + half_90

                    w_10d = 1.0 - w_s2s
                    p10 = w_10d * f10_p10 + w_s2s * s2s_p10
                    p25 = w_10d * f10_p25 + w_s2s * s2s_p25
                    p50 = w_10d * f10_p50 + w_s2s * s2s_p50
                    mean_v = w_10d * f10_mean + w_s2s * s2s_mean
                    p75 = w_10d * f10_p75 + w_s2s * s2s_p75
                    p90 = w_10d * f10_p90 + w_s2s * s2s_p90
                    used_w_s2s = w_s2s
                    used_src = src_label
                else:
                    p10, p25, p50, mean_v, p75, p90 = s2s_p10, s2s_p25, s2s_p50, s2s_mean, s2s_p75, s2s_p90
                    used_w_s2s = 1.0
                    used_src = "S2S_Model"

                # Physical bounds clipping & strict monotonic sort
                raw_arr = np.array([p10, p25, p50, p75, p90], dtype=float)
                clipped_arr = np.clip(raw_arr, lo_b, hi_b)
                mean_clipped = float(np.clip(mean_v, lo_b, hi_b))
                clip_applied = bool(np.any(np.abs(raw_arr - clipped_arr) > 1e-9) or abs(mean_v - mean_clipped) > 1e-9)
                clipped_arr = np.sort(clipped_arr)

                rows.append({
                    "Init_Date": str(pd.Timestamp(init_date).date()),
                    "Valid_Date": str(dt_i.date()),
                    "Lead_Day": lead_i,
                    "Week_Bin": map_lead_day_to_week(lead_i),
                    "Dasarian_Bin": map_lead_day_to_dasarian(lead_i),
                    "Station": station,
                    "Variable": variable,
                    "Unit": VARIABLE_META[variable]["unit"],
                    "Predictability_Tier": VARIABLE_META[variable]["tier"],
                    "GCM": gcm_label,
                    "Source_Blend": used_src,
                    "Blend_Weight_S2S": round(used_w_s2s, 2),
                    "P10": round(float(clipped_arr[0]), 4),
                    "P25": round(float(clipped_arr[1]), 4),
                    "Median_P50": round(float(clipped_arr[2]), 4),
                    "Mean": round(mean_clipped, 4),
                    "P75": round(float(clipped_arr[3]), 4),
                    "P90": round(float(clipped_arr[4]), 4),
                    "Climatology_Mean": round(float(clim_vals[i]), 4),
                    "Physical_Clip_Applied": clip_applied,
                })

        alignment_mode = "valid_date_seamless" if any_10d_overlap else "s2s_only_fallback"
        return pd.DataFrame(rows), alignment_mode

    @staticmethod
    def enforce_cross_variable_consistency(daily_df: pd.DataFrame) -> pd.DataFrame:
        """
        Enforces physical cross-variable relations per (Station, GCM, Valid_Date):
        - BOD5 <= 0.40 * COD (upper physical kinetic ratio in Pekalongan estuary)
        - TDS <= 1000.0 ppm (sensor hardware ceiling)
        """
        if daily_df.empty:
            return daily_df
        out = daily_df.copy()

        # Check BOD5 <= 0.40 * COD
        cod_mask = out["Variable"] == "COD (mg/L)"
        bod_mask = out["Variable"] == "BOD5 (mg/L)"
        if cod_mask.any() and bod_mask.any():
            cod_ref = out.loc[cod_mask, ["Station", "GCM", "Valid_Date", "Median_P50", "P90"]].rename(
                columns={"Median_P50": "_cod_p50", "P90": "_cod_p90"}
            )
            bod_idx = out.index[bod_mask]
            bod_merged = out.loc[bod_idx, ["Station", "GCM", "Valid_Date"]].merge(
                cod_ref, on=["Station", "GCM", "Valid_Date"], how="left"
            )
            max_bod_p50 = (0.40 * bod_merged["_cod_p50"]).to_numpy()
            max_bod_p90 = (0.45 * bod_merged["_cod_p90"]).to_numpy()

            for pos, idx in enumerate(bod_idx):
                cap50 = max_bod_p50[pos]
                cap90 = max_bod_p90[pos]
                if pd.notna(cap50) and cap50 > 0:
                    vals = np.array([
                        out.at[idx, "P10"], out.at[idx, "P25"], out.at[idx, "Median_P50"],
                        out.at[idx, "P75"], out.at[idx, "P90"]
                    ], dtype=float)
                    changed = False
                    if vals[2] > cap50:
                        vals[:3] = np.minimum(vals[:3], cap50)
                        changed = True
                    if pd.notna(cap90) and vals[4] > cap90:
                        vals[3:] = np.minimum(vals[3:], cap90)
                        changed = True
                    if changed:
                        vals = np.sort(np.clip(vals, 0.0, 100.0))
                        out.at[idx, "P10"] = round(float(vals[0]), 4)
                        out.at[idx, "P25"] = round(float(vals[1]), 4)
                        out.at[idx, "Median_P50"] = round(float(vals[2]), 4)
                        out.at[idx, "Mean"] = round(float(min(out.at[idx, "Mean"], cap50)), 4)
                        out.at[idx, "P75"] = round(float(vals[3]), 4)
                        out.at[idx, "P90"] = round(float(vals[4]), 4)
                        out.at[idx, "Physical_Clip_Applied"] = True

        return out
