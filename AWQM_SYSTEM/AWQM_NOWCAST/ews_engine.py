"""
ews_engine.py
-------------
Stage 7: Realtime & Weather-Physics Multi-Sector Early Warning System (EWS) Decision Engine
for AWQM_SYSTEM (Schema v3.0.0).

Architecture (Decoupled from AWQ ML Nowcast by default):
1. Real-Time Ground Truth First (5-min `Output/WaterQuality_RealTime` & `Output/Weather_RealTime`,
   with automatic freshness comparison against hourly `obs_raw_2`):
   - Strict automated QA/QC guard: staleness check (`max_obs_staleness_hours`), sentinel `-9999`
     removal, physical range bounds, hardware boundary clamp detection (e.g., TDS=1000), and
     6-hour zero-variance flatline detection (computed on hourly-resampled series).
   - Rate-of-Change (RoC) early detection (`dDO_3h`, `dSal_6h`, `dT_6h`, `dpH_6h`) from clean
     real-time observations.
   - Explicit `SENSOR_FAULT` / `STALE_OFFLINE` telemetry health reporting (never silently falls
     back to inaccurate AWQ ML predictions or reports `NORMAL` on corrupted probes).
2. Validated Empirical Physics — Model C (4-in-1 Collaborative Oxygen-Balance Model:
   R2=0.778, RMSE=0.977 mg/L, POD=91.2%, FNR=8.8%) driven by QA-valid pre-24h DO (or validated
   AWQ1->AWQ2 hydrodynamic proxy when AWQ2 probe is faulty), watershed rainfall load
   (`Phi_multi * L_multi`), rain duration (`D_rain >= 4h` tipping point), and sunshine hours (`D_sun`).
3. Weather-Forced Lead Time (default `use_weather_forecast=True`):
   - Combines live AWS observations (`AWS1..4`) with 24h Wunderground weather forecasts
     (`IPEKAL5..8`) to retain 8–24h proactive lead time for upstream/coastal storms, THI heat
     stress, and compound flooding without relying on low-skill AWQ ML trajectories.
   - Supports strict `--realtime-only` mode (`use_weather_forecast=False`) and optional legacy
     `--use-awq-ml` mode (`use_awq_ml=True`) for benchmarking.
4. Composite Multi-Hazard Early Warning Index (MHEWI, 0-100) with dynamic weight renormalization
   when specific AWQ sensors are faulty, harmonized 4-tier status scale
   (`NORMAL / WASPADA / SIAGA / AWAS / KRITIS`), and persistent post-storm t+18h hysteresis lock.

Outputs (100% backward-compatible with CIS_Pekalongan/Output/WaterQuality_Nowcast):
- `Output/WaterQuality_Nowcast/EWS_REALTIME_DECISION_MATRIX_latest.csv`
- `Output/WaterQuality_Nowcast/EWS_REALTIME_ALERT_latest.json`
- `AWQM_NOWCAST/_imputation_cache/EWS_HYSTERESIS_STATE.json`
"""

import argparse
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from wunderground_connector import (
        AWS_TO_WU_MAP,
        STATION_BASE_LAG_HOURS,
        WATERSHED_WEIGHTS_EAST,
        WATERSHED_WEIGHTS_WEST,
        WundergroundConnector,
    )
except ImportError:
    from .wunderground_connector import (
        AWS_TO_WU_MAP,
        STATION_BASE_LAG_HOURS,
        WATERSHED_WEIGHTS_EAST,
        WATERSHED_WEIGHTS_WEST,
        WundergroundConnector,
    )


FILE_DIR = Path(__file__).resolve().parent
ROOT_DIR = FILE_DIR.parent
CIS_ROOT = ROOT_DIR.parent

# Harmonized 4-tier status taxonomy matching ANALYZE_CH_AWQ Bab X, 10-Day, & S2S EWS
STATUS_RANK: Dict[str, int] = {
    "NORMAL": 0,
    "WASPADA": 1,
    "SIAGA": 2,
    "AWAS / KRITIS": 3,
}

STATUS_COLOR: Dict[str, str] = {
    "NORMAL": "HIJAU",
    "WASPADA": "KUNING",
    "SIAGA": "ORANYE",
    "AWAS / KRITIS": "MERAH",
}

STATUS_LEGACY_MAP: Dict[str, str] = {
    "NORMAL": "NORMAL",
    "WASPADA": "WASPADA",
    "SIAGA": "WASPADA",
    "AWAS / KRITIS": "SIAGA DARURAT",
}

# Station susceptibility kappa & basin mapping (ANALYZE_CH_AWQ Bab VIII & IX)
STATION_KAPPA: Dict[str, float] = {
    "AWQ1": 0.70,  # Coastal Sea / Estuary Mouth (West Basin)
    "AWQ2": 1.25,  # Coastal Aquaculture Pond Jeruksari (West Basin - most sensitive)
    "AWQ3": 0.55,  # East Estuary / River Mouth (East Basin)
}

STATION_BASIN: Dict[str, str] = {
    "AWQ1": "west",
    "AWQ2": "west",
    "AWQ3": "east",
}

STATION_THI_AWS: Dict[str, str] = {
    "AWQ1": "IPEKAL6",
    "AWQ2": "IPEKAL6",
    "AWQ3": "IPEKAL5",
}

# Climatological fallback DO baseline (mg/L) used ONLY for weather-forcing Model C
# when both the station probe and hydrodynamic proxy are offline/faulty.
STATION_CLIM_DO_BASELINE: Dict[str, float] = {
    "AWQ1": 5.2,
    "AWQ2": 4.5,
    "AWQ3": 4.2,
}

STATION_CLIM_SAL_BASELINE: Dict[str, float] = {
    "AWQ1": 22.0,
    "AWQ2": 15.0,
    "AWQ3": 12.0,
}

# Physical QA/QC bounds from ANALYZE_CH_AWQ Bab I
QA_BOUNDS: Dict[str, Tuple[float, float]] = {
    "DO": (0.0, 14.5),
    "pH": (3.0, 11.0),
    "Salinitas": (0.0, 45.0),
    "EC": (0.0, 70000.0),
    "Pasang_Surut": (-100.0, 150.0),
    "COD": (0.0, 250.0),
    "BOD5": (0.0, 40.0),
    "Suhu_Air": (15.0, 40.0),
    "TDS": (0.0, 50000.0),
}

# Column aliases supporting both `Output/WaterQuality_RealTime/*.csv` (5-min) and `obs_raw_2/*.csv` (hourly)
OBS_COL_ALIASES: Dict[str, List[str]] = {
    "DO": ["DO (mg/L)"],
    "BOD5": ["BOD5 (mg/L)"],
    "COD": ["COD (mg/L)"],
    "Salinitas": ["Salinitas (ppt)"],
    "EC": ["EC (µS/cm)", "EC (uS/cm)"],
    "pH": ["pH"],
    "Suhu_Air": ["Suhu Air (°C)", "Suhu Air (C)"],
    "Pasang_Surut": ["Pasang Surut (cm)"],
    "TDS": ["TDS (ppm)"],
}

TIME_COL_ALIASES = ["Waktu (WIB)", "Time", "Waktu", "timestamp"]

# Variables where flatline over >=6h strongly indicates sensor clamp / stuck probe
FLATLINE_CHECK_VARS = {"DO", "pH", "Salinitas", "EC", "COD", "BOD5", "Suhu_Air", "TDS"}

MHEWI_BASE_WEIGHTS: Dict[str, float] = {
    "DO": 0.30,
    "Salinitas": 0.25,
    "COD": 0.20,
    "THI": 0.15,
    "Tide": 0.10,
}

HYSTERESIS_LOCK_HOURS = 18.0
DEFAULT_MAX_STALENESS_HOURS = 6.0


def _max_status(*statuses: str) -> str:
    valid = [s for s in statuses if s in STATUS_RANK]
    if not valid:
        return "NORMAL"
    return max(valid, key=lambda s: STATUS_RANK[s])


def _mhewi_to_status(score: float) -> Tuple[str, str]:
    """Maps MHEWI score (0-100) to harmonized 4-tier status & color (ANALYZE_CH_AWQ Bab X)."""
    if score > 80.0:
        return "AWAS / KRITIS", "MERAH"
    if score > 60.0:
        return "SIAGA", "ORANYE"
    if score > 35.0:
        return "WASPADA", "KUNING"
    return "NORMAL", "HIJAU"


def _find_col(df: pd.DataFrame, aliases: List[str]) -> Optional[str]:
    for col in aliases:
        if col in df.columns:
            return col
    return None


def _max_consecutive_hours(series: pd.Series, threshold: float = 1.0) -> int:
    if series.empty:
        return 0
    flags = (series.fillna(0.0) >= threshold).astype(int).values
    max_run = 0
    curr = 0
    for v in flags:
        if v == 1:
            curr += 1
            if curr > max_run:
                max_run = curr
        else:
            curr = 0
    return int(max_run)


class RealtimeEWSEngine:
    """
    Executes the Multi-Sector Early Warning System (Aquaculture, Rice Farming,
    Coastal Livestock, and Batik Wastewater Monitoring) across AWQ1..3 and AWS1..4.

    By default (`use_awq_ml=False`, `use_weather_forecast=True`), alerts are driven strictly
    by QA/QC-audited real-time AWQ/AWS observations + weather forecasts + empirical Model C
    physics, avoiding inaccurate AWQ ML nowcast predictions.
    """

    def __init__(
        self,
        nowcast_output_dir: Optional[str] = None,
        obs_raw_2_dir: Optional[str] = None,
        root_output_dir: Optional[str] = None,
        state_file: Optional[str] = None,
        realtime_awq_dir: Optional[str] = None,
        realtime_aws_dir: Optional[str] = None,
        use_awq_ml: bool = False,
        use_weather_forecast: bool = True,
        max_obs_staleness_hours: float = DEFAULT_MAX_STALENESS_HOURS,
    ):
        central_out = CIS_ROOT / "Output" / "WaterQuality_Nowcast"
        self.nowcast_output_dir = (
            Path(nowcast_output_dir) if nowcast_output_dir else central_out
        )
        self.obs_raw_2_dir = (
            Path(obs_raw_2_dir) if obs_raw_2_dir else (FILE_DIR / "obs_raw_2")
        )
        self.root_output_dir = (
            Path(root_output_dir) if root_output_dir else central_out
        )
        self.realtime_awq_dir = (
            Path(realtime_awq_dir)
            if realtime_awq_dir
            else (CIS_ROOT / "Output" / "WaterQuality_RealTime")
        )
        self.realtime_aws_dir = (
            Path(realtime_aws_dir)
            if realtime_aws_dir
            else (CIS_ROOT / "Output" / "Weather_RealTime")
        )
        self.use_awq_ml = bool(use_awq_ml)
        self.use_weather_forecast = bool(use_weather_forecast)
        self.max_obs_staleness_hours = float(max_obs_staleness_hours)

        internal_cache = FILE_DIR / "_imputation_cache"
        internal_cache.mkdir(parents=True, exist_ok=True)
        self.state_file = (
            Path(state_file)
            if state_file
            else (internal_cache / "EWS_HYSTERESIS_STATE.json")
        )
        self.wu_connector = WundergroundConnector()

    # -------------------------------------------------------------------------
    # QA/QC AUDIT, FRESHNESS GUARD, AND HOURLY RESAMPLING FOR REAL-TIME AWQ
    # -------------------------------------------------------------------------
    def _load_freshest_awq_dataframe(
        self, station: str
    ) -> Tuple[pd.DataFrame, str, Optional[pd.Timestamp]]:
        """
        Compares 5-minute `Output/WaterQuality_RealTime/{station}.csv` against hourly
        `obs_raw_2/{station}.csv` and returns the freshest non-empty dataframe with a
        standardized DatetimeIndex (resampled to hourly medians for consistent 24h QA).
        """
        candidates: List[Tuple[Path, str]] = [
            (self.realtime_awq_dir / f"{station}.csv", "Output/WaterQuality_RealTime"),
            (self.obs_raw_2_dir / f"{station}.csv", "obs_raw_2"),
        ]

        best_df = pd.DataFrame()
        best_source = "MISSING"
        best_ts: Optional[pd.Timestamp] = None

        for fpath, src_label in candidates:
            if not fpath.exists():
                continue
            try:
                raw_df = pd.read_csv(fpath)
                if raw_df.empty:
                    continue
                tcol = _find_col(raw_df, TIME_COL_ALIASES)
                if tcol is None:
                    continue
                raw_df["_dt"] = pd.to_datetime(raw_df[tcol], errors="coerce")
                raw_df = raw_df.dropna(subset=["_dt"]).sort_values("_dt")
                if raw_df.empty:
                    continue
                latest_ts = pd.Timestamp(raw_df["_dt"].iloc[-1])
                if best_ts is None or latest_ts > best_ts:
                    best_df = raw_df
                    best_source = src_label
                    best_ts = latest_ts
            except Exception:
                continue

        return best_df, best_source, best_ts

    @staticmethod
    def _audit_hourly_obs_series(
        station: str,
        var_name: str,
        raw_df: pd.DataFrame,
        col_name: Optional[str],
        is_station_stale: bool,
        age_hours: Optional[float],
    ) -> Dict[str, Any]:
        """
        Audits a 24-hour real-time variable series (resampled to hourly medians after removing
        -9999 sentinels) for staleness, missingness, physical out-of-range values, boundary
        clamps (TDS=1000), and 6-hour zero-variance flatlines. Also computes 3h/6h rate-of-change.
        """
        empty_res = {
            "valid": False,
            "flag": "MISSING",
            "raw_latest": None,
            "clean_latest": None,
            "pre24_mean": None,
            "pre24_min": None,
            "pre24_max": None,
            "valid_count": 0,
            "delta_3h": None,
            "delta_6h": None,
            "clean_series": pd.Series(dtype=float),
        }

        if is_station_stale:
            res = dict(empty_res)
            res["flag"] = f"STALE_OFFLINE(age={age_hours:.1f}h)" if age_hours is not None else "STALE_OFFLINE"
            return res

        if raw_df.empty or col_name is None or col_name not in raw_df.columns:
            return empty_res

        s_raw = pd.to_numeric(raw_df[col_name], errors="coerce")
        # Treat ZCRA sentinel values (-9999, -999) as missing
        s_raw = s_raw.mask(s_raw <= -900.0)
        df_tmp = pd.DataFrame({"_dt": raw_df["_dt"], "val": s_raw}).dropna(subset=["val"])
        if df_tmp.empty:
            return empty_res

        raw_latest = float(df_tmp["val"].iloc[-1])

        # Resample to hourly medians over the last 24 hours so single 5-min glitch spikes
        # are attenuated and tail(6) always represents 6 actual hours.
        hourly = (
            df_tmp.set_index("_dt")["val"]
            .resample("1h")
            .median()
            .dropna()
            .tail(24)
        )
        if hourly.empty:
            return empty_res

        hourly_latest = float(hourly.iloc[-1])
        lo, hi = QA_BOUNDS.get(var_name, (-1e9, 1e9))
        in_range = hourly[(hourly >= lo) & (hourly <= hi)]

        if not (lo <= hourly_latest <= hi):
            return {
                "valid": False,
                "flag": f"OUT_OF_RANGE({hourly_latest:.2f} not in [{lo},{hi}])",
                "raw_latest": round(raw_latest, 3),
                "clean_latest": None,
                "pre24_mean": round(float(in_range.mean()), 3) if not in_range.empty else None,
                "pre24_min": round(float(in_range.min()), 3) if not in_range.empty else None,
                "pre24_max": round(float(in_range.max()), 3) if not in_range.empty else None,
                "valid_count": int(len(in_range)),
                "delta_3h": None,
                "delta_6h": None,
                "clean_series": in_range,
            }

        recent = in_range.tail(12)
        if var_name in FLATLINE_CHECK_VARS and len(recent) >= 4:
            tail6 = recent.tail(min(6, len(recent)))
            span6 = float(tail6.max() - tail6.min())
            std12 = float(recent.std(ddof=0)) if len(recent) >= 4 else 1.0

            # Hard boundary clamp (e.g., AWQ1 TDS capped at 1000.0 ppm hardware ceiling)
            if var_name == "TDS" and float((tail6 >= 999.9).mean()) >= 0.8:
                res = dict(empty_res)
                res["flag"] = "SENSOR_CLAMP_BOUNDARY(TDS=1000)"
                res["raw_latest"] = round(raw_latest, 3)
                return res

            # Zero-variance flatline clamp (includes stuck 0.0 on BOD5/COD and brackish salinity <=0.20)
            is_flatline = span6 <= 1e-4 or (
                var_name in {"BOD5", "COD"} and float(tail6.max()) <= 0.15 and span6 <= 0.05
            ) or (
                var_name == "Salinitas"
                and station in {"AWQ1", "AWQ2"}
                and float(tail6.max()) <= 0.20
                and std12 <= 0.015
            )
            if is_flatline:
                res = dict(empty_res)
                res["flag"] = f"SENSOR_CLAMP_FLATLINE(val={hourly_latest:.3f}, span6h={span6:.4f})"
                res["raw_latest"] = round(raw_latest, 3)
                return res

        # Rate-of-Change (latest minus value 3h / 6h earlier)
        delta_3h = (
            round(float(in_range.iloc[-1] - in_range.iloc[-4]), 3)
            if len(in_range) >= 4
            else None
        )
        delta_6h = (
            round(float(in_range.iloc[-1] - in_range.iloc[-7]), 3)
            if len(in_range) >= 7
            else None
        )

        return {
            "valid": True,
            "flag": "OK",
            "raw_latest": round(raw_latest, 3),
            "clean_latest": round(hourly_latest, 3),
            "pre24_mean": round(float(in_range.mean()), 3),
            "pre24_min": round(float(in_range.min()), 3),
            "pre24_max": round(float(in_range.max()), 3),
            "valid_count": int(len(in_range)),
            "delta_3h": delta_3h,
            "delta_6h": delta_6h,
            "clean_series": in_range,
        }

    def _load_station_data(self, station: str, now_dt: datetime) -> Dict[str, Any]:
        """
        Loads QA/QC-audited real-time AWQ observations for a station.
        Only loads ML nowcast trajectories if `self.use_awq_ml` is explicitly True.
        """
        summary: Dict[str, Any] = {
            "station": station,
            "obs_source": "MISSING",
            "latest_timestamp": None,
            "age_hours": None,
            "is_stale": True,
            "variables": {},  # Only populated if use_awq_ml=True
            "obs_t0": {},
            "obs_pre24": {},
            "obs_roc": {},
            "qa_flags": {},
        }

        # Optional legacy ML nowcast loading (disabled by default)
        if self.use_awq_ml:
            var_map = {
                "DO": "DO_mg-L",
                "BOD5": "BOD5_mg-L",
                "COD": "COD_mg-L",
                "Salinitas": "Salinitas_ppt",
                "EC": "EC_uS-cm",
                "pH": "pH",
                "Suhu_Air": "Suhu_Air_C",
                "Pasang_Surut": "Pasang_Surut_cm",
                "TDS": "TDS_ppm",
            }
            for short_name, file_token in var_map.items():
                f_path = self.nowcast_output_dir / f"NOWCAST_{station}_{file_token}_latest.csv"
                if f_path.exists():
                    try:
                        df = pd.read_csv(f_path)
                        val_col = [
                            c
                            for c in df.columns
                            if c not in ["Waktu", "Correction_Approach"]
                            and not c.endswith("_raw")
                            and not c.endswith("_delta")
                        ]
                        if val_col:
                            s = pd.to_numeric(df[val_col[0]], errors="coerce").dropna()
                            if not s.empty:
                                lo, hi = QA_BOUNDS.get(short_name, (-1e9, 1e9))
                                s_clipped = s.clip(lower=lo, upper=hi)
                                diff6_abs = s_clipped.diff(6).abs().dropna()
                                max_6h_swing = (
                                    float(diff6_abs.max())
                                    if not diff6_abs.empty
                                    else float(s_clipped.max() - s_clipped.min())
                                )
                                summary["variables"][short_name] = {
                                    "t1": round(float(s_clipped.iloc[0]), 3),
                                    "min_24h": round(float(s_clipped.min()), 3),
                                    "max_24h": round(float(s_clipped.max()), 3),
                                    "mean_24h": round(float(s_clipped.mean()), 3),
                                    "delta_max_drop": round(float(max(0.0, s_clipped.iloc[0] - s_clipped.min())), 3),
                                    "max_6h_change": round(max_6h_swing, 3),
                                    "hours_below_2": int((s_clipped < 2.0).sum()) if short_name == "DO" else 0,
                                    "hours_below_0_5": int((s_clipped < 0.5).sum()) if short_name == "DO" else 0,
                                    "hours_above_10cm": int((s_clipped > 10.0).sum()) if short_name == "Pasang_Surut" else 0,
                                    "hours_ec_gt_3000": int((s_clipped > 3000.0).sum()) if short_name == "EC" else 0,
                                }
                    except Exception:
                        pass

        # Load freshest real-time AWQ observations
        raw_df, obs_source, latest_ts = self._load_freshest_awq_dataframe(station)
        summary["obs_source"] = obs_source

        if latest_ts is not None:
            age_h = (pd.Timestamp(now_dt) - latest_ts).total_seconds() / 3600.0
            summary["latest_timestamp"] = latest_ts.strftime("%Y-%m-%d %H:%M:%S")
            summary["age_hours"] = round(age_h, 2)
            # Negative age (slight clock skew up to 1h) is treated as fresh
            summary["is_stale"] = bool(age_h > self.max_obs_staleness_hours)
            summary["obs_t0"]["Time"] = summary["latest_timestamp"]
        else:
            summary["is_stale"] = True
            summary["obs_t0"]["Time"] = ""

        for short_name, aliases in OBS_COL_ALIASES.items():
            col_name = _find_col(raw_df, aliases) if not raw_df.empty else None
            audit = self._audit_hourly_obs_series(
                station=station,
                var_name=short_name,
                raw_df=raw_df,
                col_name=col_name,
                is_station_stale=summary["is_stale"],
                age_hours=summary["age_hours"],
            )

            if audit["valid"]:
                qa_status = "OK"
                fallback_used = False
            elif self.use_awq_ml and short_name in summary["variables"]:
                qa_status = "FALLBACK_TO_NOWCAST"
                fallback_used = True
            elif summary["is_stale"]:
                qa_status = "STALE_OFFLINE"
                fallback_used = False
            else:
                qa_status = "SENSOR_FAULT"
                fallback_used = False

            summary["qa_flags"][short_name] = {
                "status": qa_status,
                "flag": audit["flag"],
                "raw_latest": audit["raw_latest"],
                "fallback_used": fallback_used,
            }

            if audit["valid"]:
                summary["obs_t0"][short_name] = audit["clean_latest"]
                cs = audit["clean_series"]
                pre_info: Dict[str, Any] = {
                    "mean": audit["pre24_mean"],
                    "min": audit["pre24_min"],
                    "max": audit["pre24_max"],
                    "valid_hours": audit["valid_count"],
                }
                if short_name == "DO" and not cs.empty:
                    pre_info["hyp_pre_hours"] = round(float((cs < 2.0).mean() * 24.0), 2)
                    pre_info["anox_pre_hours"] = round(float((cs < 0.5).mean() * 24.0), 2)
                elif short_name == "Pasang_Surut" and not cs.empty:
                    pre_info["hours_above_10cm"] = int((cs > 10.0).sum())
                elif short_name == "EC" and not cs.empty:
                    pre_info["hours_ec_gt_3000"] = int((cs > 3000.0).sum())
                elif short_name == "Salinitas" and not cs.empty:
                    recent6 = cs.tail(min(7, len(cs)))
                    pre_info["recent_6h_drop"] = round(float(max(0.0, recent6.max() - recent6.iloc[-1])), 3)
                    pre_info["recent_6h_swing"] = round(float(recent6.max() - recent6.min()), 3)
                elif short_name == "Suhu_Air" and not cs.empty:
                    recent6 = cs.tail(min(7, len(cs)))
                    pre_info["recent_6h_drop"] = round(float(max(0.0, recent6.max() - recent6.iloc[-1])), 3)
                elif short_name == "pH" and not cs.empty:
                    recent6 = cs.tail(min(7, len(cs)))
                    pre_info["recent_6h_min"] = round(float(recent6.min()), 3)

                summary["obs_pre24"][short_name] = pre_info
                summary["obs_roc"][short_name] = {
                    "delta_3h": audit["delta_3h"],
                    "delta_6h": audit["delta_6h"],
                }
            else:
                summary["obs_t0"][short_name] = None

        return summary

    # -------------------------------------------------------------------------
    # REAL-TIME AWS TELEMETRY & WEATHER INTELLIGENCE (LIVE AWS + OPTIONAL WU)
    # -------------------------------------------------------------------------
    def _load_realtime_aws_station(
        self, aws_id: str, now_dt: datetime
    ) -> Dict[str, Any]:
        """
        Loads live 5-minute AWS data from `Output/Weather_RealTime/{aws_id}.csv`
        (falling back to hourly `obs_raw_2/{aws_id}.csv`) and computes observed 24h
        rain, radiation, and livestock THI metrics.
        """
        rt_path = self.realtime_aws_dir / f"{aws_id}.csv"
        obs2_path = self.obs_raw_2_dir / f"{aws_id}.csv"

        df = pd.DataFrame()
        source = "MISSING"
        is_5min = False

        for path, label, five_min in [
            (rt_path, "Output/Weather_RealTime", True),
            (obs2_path, "obs_raw_2", False),
        ]:
            if not path.exists():
                continue
            try:
                cand = pd.read_csv(path)
                if cand.empty:
                    continue
                tcol = _find_col(cand, TIME_COL_ALIASES)
                if tcol is None:
                    continue
                cand["_dt"] = pd.to_datetime(cand[tcol], errors="coerce")
                cand = cand.dropna(subset=["_dt"]).sort_values("_dt")
                if cand.empty:
                    continue
                if df.empty or cand["_dt"].iloc[-1] > df["_dt"].iloc[-1]:
                    df = cand
                    source = label
                    is_5min = five_min
            except Exception:
                continue

        if df.empty:
            return {"online": False, "source": "MISSING", "age_hours": None}

        latest_ts = pd.Timestamp(df["_dt"].iloc[-1])
        age_h = (pd.Timestamp(now_dt) - latest_ts).total_seconds() / 3600.0
        if age_h > self.max_obs_staleness_hours:
            return {
                "online": False,
                "source": source,
                "latest_timestamp": latest_ts.strftime("%Y-%m-%d %H:%M:%S"),
                "age_hours": round(age_h, 2),
            }

        rain_col = _find_col(
            df, ["Intensitas Hujan (mm/5 menit)", "Curah Hujan (mm/jam)", "Curah Hujan (mm)"]
        )
        temp_col = _find_col(df, ["Suhu Udara (°C)", "Suhu Udara (C)"])
        rh_col = _find_col(df, ["Kelembapan Udara (%)", "Kelembapan (%)"])
        rad_col = _find_col(df, ["Radiasi Matahari (W/m²)", "Radiasi Matahari (W/m2)"])

        idx_df = df.set_index("_dt")
        if rain_col:
            r_raw = pd.to_numeric(idx_df[rain_col], errors="coerce").mask(lambda x: x < 0.0).fillna(0.0)
            r_hourly = r_raw.resample("1h").sum().tail(24) if is_5min else r_raw.resample("1h").mean().tail(24)
        else:
            r_hourly = pd.Series(dtype=float)

        t_hourly = (
            pd.to_numeric(idx_df[temp_col], errors="coerce").mask(lambda x: (x < 5) | (x > 50)).resample("1h").mean().dropna().tail(24)
            if temp_col
            else pd.Series(dtype=float)
        )
        rh_hourly = (
            pd.to_numeric(idx_df[rh_col], errors="coerce").mask(lambda x: (x < 0) | (x > 100)).resample("1h").mean().dropna().tail(24)
            if rh_col
            else pd.Series(dtype=float)
        )
        rad_hourly = (
            pd.to_numeric(idx_df[rad_col], errors="coerce").mask(lambda x: x < 0).resample("1h").mean().dropna().tail(24)
            if rad_col
            else pd.Series(dtype=float)
        )

        i_peak_obs = float(r_hourly.tail(12).max()) if not r_hourly.empty else 0.0
        r_tot_obs_12h = float(r_hourly.tail(12).sum()) if not r_hourly.empty else 0.0
        r_tot_obs_24h = float(r_hourly.sum()) if not r_hourly.empty else 0.0
        d_rain_obs = _max_consecutive_hours(r_hourly.tail(12), threshold=1.0) if not r_hourly.empty else 0

        if not rad_hourly.empty:
            day_mask = (rad_hourly.index.hour >= 6) & (rad_hourly.index.hour <= 17)
            d_sun_obs = float(((rad_hourly > 120.0) & day_mask).sum())
        else:
            d_sun_obs = 6.0

        if not t_hourly.empty and not rh_hourly.empty:
            joined = pd.DataFrame({"t": t_hourly, "rh": rh_hourly}).dropna()
            if not joined.empty:
                thi_s = 0.8 * joined["t"] + (joined["rh"] / 100.0) * (joined["t"] - 14.4) + 46.4
                thi_max_obs = float(thi_s.max())
                thi_mean_obs = float(thi_s.mean())
                thi_hrs_ge80_obs = int((thi_s >= 80.0).sum())
                dhl_obs = float(np.maximum(0.0, thi_s - 79.0).sum())
            else:
                thi_max_obs, thi_mean_obs, thi_hrs_ge80_obs, dhl_obs = 78.0, 75.0, 0, 0.0
        else:
            thi_max_obs, thi_mean_obs, thi_hrs_ge80_obs, dhl_obs = 78.0, 75.0, 0, 0.0

        return {
            "online": True,
            "source": source,
            "latest_timestamp": latest_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "age_hours": round(age_h, 2),
            "I_peak_obs": round(i_peak_obs, 2),
            "R_tot_obs_12h": round(r_tot_obs_12h, 2),
            "R_tot_obs_24h": round(r_tot_obs_24h, 2),
            "D_rain_obs": int(d_rain_obs),
            "D_sun_obs": round(d_sun_obs, 1),
            "THI_max_obs": round(thi_max_obs, 2),
            "THI_mean_obs": round(thi_mean_obs, 2),
            "THI_hours_ge80_obs": int(thi_hrs_ge80_obs),
            "DHL_24h_obs": round(dhl_obs, 2),
        }

    def _build_weather_intelligence(
        self, now_dt: datetime
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
        """
        Builds unified 24h watershed weather intelligence by combining live real-time AWS
        observations with optional 24h Wunderground weather forecasts (`use_weather_forecast`).
        """
        rt_aws = {
            aws_id: self._load_realtime_aws_station(aws_id, now_dt)
            for aws_id in ["AWS1", "AWS2", "AWS3", "AWS4"]
        }
        offline_aws = [aws_id for aws_id, info in rt_aws.items() if not info.get("online")]
        aws_health = {
            "offline_aws_stations": offline_aws,
            "aws_failover_recommended": len(offline_aws) >= 2,
            "per_station": {
                aws_id: {
                    "online": info.get("online", False),
                    "source": info.get("source"),
                    "latest_timestamp": info.get("latest_timestamp"),
                    "age_hours": info.get("age_hours"),
                }
                for aws_id, info in rt_aws.items()
            },
        }

        if self.use_weather_forecast:
            wu_intel = self.wu_connector.get_watershed_forecast_intelligence(
                reference_time=pd.Timestamp(now_dt),
                horizon_hours=24,
                obs_raw_2_dir=str(self.obs_raw_2_dir),
            )
            fc_stations = wu_intel["stations"]
        else:
            fc_stations = {}

        st_weather: Dict[str, Dict[str, Any]] = {}
        for aws_id, wu_id in AWS_TO_WU_MAP.items():
            obs = rt_aws[aws_id]
            fc = fc_stations.get(wu_id, {})

            obs_i = float(obs.get("I_peak_obs", 0.0)) if obs.get("online") else 0.0
            obs_r = float(obs.get("R_tot_obs_24h", 0.0)) if obs.get("online") else 0.0
            obs_d = int(obs.get("D_rain_obs", 0)) if obs.get("online") else 0
            obs_sun = float(obs.get("D_sun_obs", 6.0)) if obs.get("online") else 6.0
            obs_thi_max = float(obs.get("THI_max_obs", 78.0)) if obs.get("online") else 78.0
            obs_thi_mean = float(obs.get("THI_mean_obs", 75.0)) if obs.get("online") else 75.0
            obs_thi_hrs = int(obs.get("THI_hours_ge80_obs", 0)) if obs.get("online") else 0
            obs_dhl = float(obs.get("DHL_24h_obs", 0.0)) if obs.get("online") else 0.0

            if self.use_weather_forecast and fc:
                fc_i = float(fc.get("I_peak_forecast_mm_h", 0.0))
                fc_r = float(fc.get("R_tot_forecast_mm", 0.0))
                fc_d = int(fc.get("D_rain_hours", 0))
                fc_sun = float(fc.get("D_sun_hours", 6.0))
                eff_i = max(obs_i, fc_i)
                eff_r = max(obs_r, fc_r)
                eff_d = max(obs_d, fc_d)
                eff_sun = min(obs_sun, fc_sun) if obs.get("online") else fc_sun
                eff_thi_max = max(obs_thi_max, float(fc.get("THI_max", 78.0)))
                eff_thi_mean = max(obs_thi_mean, float(fc.get("THI_mean", 75.0)))
                eff_thi_hrs = max(obs_thi_hrs, int(fc.get("THI_hours_ge80", 0)))
                eff_dhl = max(obs_dhl, float(fc.get("DHL_24h", 0.0)))
                pop_max = float(fc.get("max_precip_chance_pct", 0.0))
                peak_offset = int(fc.get("peak_rain_hour_offset", 0))
                peak_ts = fc.get("peak_rain_timestamp")
            else:
                fc_i, fc_r = 0.0, 0.0
                eff_i, eff_r, eff_d, eff_sun = obs_i, obs_r, obs_d, obs_sun
                eff_thi_max, eff_thi_mean, eff_thi_hrs, eff_dhl = (
                    obs_thi_max,
                    obs_thi_mean,
                    obs_thi_hrs,
                    obs_dhl,
                )
                pop_max = 100.0 if obs_i >= 1.0 else 0.0
                peak_offset = 0
                peak_ts = obs.get("latest_timestamp") if obs_i >= 1.0 else None

            load_k = 0.045 * eff_i + 0.015 * eff_r
            t_base = STATION_BASE_LAG_HOURS[wu_id]
            t_ews_h = max(2.0, round(t_base - 0.26 * float(np.sqrt(max(0.0, eff_i))) - 2.0, 2))

            st_weather[wu_id] = {
                "aws_id": aws_id,
                "wu_id": wu_id,
                "I_peak_mm_h": round(eff_i, 2),
                "I_peak_forecast_mm_h": round(fc_i, 2),
                "I_peak_observed_mm_h": round(obs_i, 2),
                "R_tot_24h_mm": round(eff_r, 2),
                "R_tot_forecast_mm": round(fc_r, 2),
                "R_tot_observed_24h_mm": round(obs_r, 2),
                "D_rain_hours": int(eff_d),
                "D_sun_hours": round(eff_sun, 1),
                "photosynthetic_blackout": bool(eff_sun < 5.0),
                "max_precip_chance_pct": round(pop_max, 1),
                "peak_rain_hour_offset": peak_offset,
                "peak_rain_timestamp": peak_ts,
                "load_index_L": round(load_k, 4),
                "T_base_hours": t_base,
                "T_EWS_arrival_hours": t_ews_h,
                "THI_max": round(eff_thi_max, 2),
                "THI_mean": round(eff_thi_mean, 2),
                "THI_hours_ge80": int(eff_thi_hrs),
                "DHL_24h": round(eff_dhl, 2),
                "is_rain_active": bool(eff_i >= 2.0 or eff_r >= 10.0),
            }

        # Multi-site superposition (ANALYZE_CH_AWQ Section V.10)
        active_sites = [wu_id for wu_id, m in st_weather.items() if m["is_rain_active"]]
        n_site = len(active_sites)
        upstream_active = any(s in active_sites for s in ["IPEKAL7", "IPEKAL8"])
        coastal_active = any(s in active_sites for s in ["IPEKAL5", "IPEKAL6"])

        if n_site == 0:
            phi_multi = 0.0
        elif (upstream_active and coastal_active) or n_site >= 3:
            phi_multi = 1.65
        elif n_site == 2:
            phi_multi = 1.15
        else:
            phi_multi = 0.75

        l_west = sum(
            WATERSHED_WEIGHTS_WEST[wu_id] * st_weather[wu_id]["load_index_L"]
            for wu_id in WATERSHED_WEIGHTS_WEST
        )
        l_east = sum(
            WATERSHED_WEIGHTS_EAST[wu_id] * st_weather[wu_id]["load_index_L"]
            for wu_id in WATERSHED_WEIGHTS_EAST
        )
        max_d_rain = max(m["D_rain_hours"] for m in st_weather.values())
        min_d_sun = min(m["D_sun_hours"] for m in st_weather.values())
        w1_candidates = [
            st_weather[s]["T_EWS_arrival_hours"]
            for s in ["IPEKAL5", "IPEKAL6"]
            if st_weather[s]["is_rain_active"]
        ]
        w2_candidates = [
            st_weather[s]["T_EWS_arrival_hours"]
            for s in ["IPEKAL7", "IPEKAL8"]
            if st_weather[s]["is_rain_active"]
        ]

        superpos = {
            "n_active_sites": n_site,
            "active_station_ids": active_sites,
            "upstream_active": upstream_active,
            "coastal_active": coastal_active,
            "bimodal_superposition": bool(upstream_active and coastal_active),
            "Phi_multi": round(phi_multi, 2),
            "L_multi_west_AWQ1_AWQ2": round(l_west, 4),
            "L_multi_east_AWQ3": round(l_east, 4),
            "effective_shock_west": round(phi_multi * l_west, 4),
            "effective_shock_east": round(phi_multi * l_east, 4),
            "max_D_rain_hours": int(max_d_rain),
            "rain_duration_penalty_DO": round(0.45 * max(0, max_d_rain - 3), 2),
            "min_D_sun_hours": round(min_d_sun, 1),
            "photosynthetic_blackout": bool(min_d_sun < 5.0),
            "T_EWS_wave1_coastal_h": min(w1_candidates) if w1_candidates else None,
            "T_EWS_wave2_upstream_h": min(w2_candidates) if w2_candidates else None,
        }

        return st_weather, superpos, aws_health

    # -------------------------------------------------------------------------
    # MODEL C (4-IN-1) + REAL-TIME RATE-OF-CHANGE + DYNAMIC MHEWI PER STATION
    # -------------------------------------------------------------------------
    def _evaluate_station_4in1_and_mhewi(
        self,
        station: str,
        stn_summary: Dict[str, Any],
        awq1_summary: Dict[str, Any],
        superpos: Dict[str, Any],
        st_weather: Dict[str, Dict[str, Any]],
        r_max_any: float,
        i_max_any: float,
        tide_max_awq1: Optional[float],
    ) -> Dict[str, Any]:
        """
        Evaluates Model C (4-in-1 Collaborative Oxygen-Balance Model) and MHEWI (0-100)
        for a single AWQ station using QA-valid real-time observations + weather physics.
        Never uses ML AWQ nowcast unless `self.use_awq_ml=True`.
        """
        svars = stn_summary.get("variables", {}) if self.use_awq_ml else {}
        sobs = stn_summary.get("obs_t0", {})
        spre = stn_summary.get("obs_pre24", {})
        sroc = stn_summary.get("obs_roc", {})
        qa_flags = stn_summary.get("qa_flags", {})

        valid_vars = [k for k, v in qa_flags.items() if v.get("status") == "OK"]
        faulty_vars = [k for k, v in qa_flags.items() if v.get("status") != "OK"]
        if len(valid_vars) >= 7:
            sensor_health = "ONLINE"
        elif len(valid_vars) >= 1:
            sensor_health = "DEGRADED"
        elif stn_summary.get("is_stale"):
            sensor_health = "STALE_OFFLINE"
        else:
            sensor_health = "SENSOR_FAULT"

        # 1. Baseline DO (Priority: QA-valid obs_pre24 -> AWQ1 hydrodynamic proxy for AWQ2 -> ML if enabled -> climatology)
        do_ml_min = svars.get("DO", {}).get("min_24h")
        do_ml_hyp = float(svars.get("DO", {}).get("hours_below_2", 0.0))
        do_ml_anox = float(svars.get("DO", {}).get("hours_below_0_5", 0.0))

        if "DO" in spre and spre["DO"].get("valid_hours", 0) >= 3:
            do_base_mean = float(spre["DO"]["mean"])
            do_base_min = float(spre["DO"]["min"])
            do_now = float(sobs["DO"])
            hyp_pre = float(spre["DO"].get("hyp_pre_hours", 0.0))
            anox_pre = float(spre["DO"].get("anox_pre_hours", 0.0))
            do_baseline_source = "obs_pre24_qa_valid"
        elif (
            station == "AWQ2"
            and awq1_summary.get("obs_t0", {}).get("DO") is not None
            and "DO" in awq1_summary.get("obs_pre24", {})
        ):
            # Validated hydrodynamic transmission AWQ1 -> AWQ2 (+3h): DO_awq2 = 1.12 * DO_awq1 - 1.35
            awq1_do_mean = float(awq1_summary["obs_pre24"]["DO"]["mean"])
            awq1_do_min = float(awq1_summary["obs_pre24"]["DO"]["min"])
            awq1_do_now = float(awq1_summary["obs_t0"]["DO"])
            do_base_mean = float(np.clip(1.12 * awq1_do_mean - 1.35, 0.5, 10.0))
            do_base_min = float(np.clip(1.12 * awq1_do_min - 1.35, 0.5, 10.0))
            do_now = float(np.clip(1.12 * awq1_do_now - 1.35, 0.5, 10.0))
            hyp_pre = 0.0 if do_base_min >= 2.0 else 4.0
            anox_pre = 0.0 if do_base_min >= 0.5 else 2.0
            do_baseline_source = "awq1_hydrodynamic_proxy"
        elif self.use_awq_ml and "DO" in svars:
            do_base_mean = float(svars["DO"]["mean_24h"])
            do_base_min = float(min(svars["DO"]["t1"], svars["DO"]["min_24h"]))
            do_now = float(svars["DO"]["t1"])
            hyp_pre = do_ml_hyp
            anox_pre = do_ml_anox
            do_baseline_source = "nowcast_ml_fallback"
        else:
            clim_do = STATION_CLIM_DO_BASELINE[station]
            do_base_mean = clim_do
            do_base_min = clim_do
            do_now = clim_do
            hyp_pre = 0.0
            anox_pre = 0.0
            do_baseline_source = "climatology_weather_physics_only"

        # 2. Validated Model C (4-in-1 Oxygen-Balance Model)
        kappa = STATION_KAPPA[station]
        basin = STATION_BASIN[station]
        eff_shock = (
            float(superpos["effective_shock_west"])
            if basin == "west"
            else float(superpos["effective_shock_east"])
        )
        d_rain = float(superpos["max_D_rain_hours"])
        d_sun = float(np.clip(superpos["min_D_sun_hours"], 0.0, 12.0))
        rain_active = (superpos["n_active_sites"] > 0) or (r_max_any >= 5.0)

        do_ref = round(0.12 * do_base_mean + 0.88 * do_base_min, 3)
        rain_load_term = round(0.22 * kappa * eff_shock, 3)
        dur_penalty_4in1 = round(0.16 * max(0.0, d_rain - 3.0), 3)
        sun_term_4in1 = round(0.10 * (6.0 - d_sun), 3)

        # Real-time rapid-drop rate-of-change penalty (if live DO fell > 1.0 mg/L in last 3h)
        d_do_3h = sroc.get("DO", {}).get("delta_3h")
        roc_do_penalty = round(max(0.0, -0.45 * d_do_3h) if (d_do_3h is not None and d_do_3h <= -1.0) else 0.0, 3)

        do_min_model_c = round(
            float(
                np.clip(
                    do_ref + 0.18 - rain_load_term - dur_penalty_4in1 - sun_term_4in1 - roc_do_penalty,
                    0.0,
                    12.0,
                )
            ),
            2,
        )

        # Effective DO minimum (without AWQ ML unless explicitly enabled)
        if self.use_awq_ml and do_ml_min is not None:
            do_min_eff = round(min(float(do_ml_min), do_min_model_c), 2) if rain_active else round(float(do_ml_min), 2)
        else:
            do_min_eff = round(min(do_now, do_min_model_c), 2) if do_baseline_source == "obs_pre24_qa_valid" else do_min_model_c

        if rain_active or do_min_eff < 3.0:
            hyp_model_c = float(
                np.clip(
                    0.82 * hyp_pre
                    + (0.90 if rain_active else 0.0)
                    + 0.025 * r_max_any
                    + 0.28 * d_rain
                    + 0.22 * max(0.0, 6.0 - d_sun),
                    0.0,
                    24.0,
                )
            )
            anox_model_c = float(
                np.clip(
                    0.75 * anox_pre
                    + (0.15 if rain_active else 0.0)
                    + 0.018 * r_max_any
                    + 0.25 * max(0.0, d_rain - 2.0)
                    + 0.20 * max(0.0, 6.0 - d_sun),
                    0.0,
                    24.0,
                )
            )
            d_hypoxia = round(max(do_ml_hyp, hyp_model_c) if self.use_awq_ml else hyp_model_c, 1)
            d_anoxia = round(
                min(d_hypoxia, max(do_ml_anox, anox_model_c) if self.use_awq_ml else anox_model_c), 1
            )
            if do_min_eff >= 3.0 and hyp_pre == 0.0 and (not self.use_awq_ml or do_ml_hyp == 0.0):
                d_hypoxia = 0.0
            if do_min_eff >= 1.5 and anox_pre == 0.0 and (not self.use_awq_ml or do_ml_anox == 0.0):
                d_anoxia = 0.0
            d_anoxia = min(d_anoxia, d_hypoxia)
        else:
            d_hypoxia = round(hyp_pre, 1)
            d_anoxia = round(min(d_hypoxia, anox_pre), 1)

        # 3. Salinity (QA-valid obs + physical exponential dilution + observed 6h swing)
        sal_obs = sobs.get("Salinitas")
        if sal_obs is not None:
            sal_base = float(sal_obs)
            sal_source = "obs_qa_valid"
        elif self.use_awq_ml and "Salinitas" in svars:
            sal_base = float(svars["Salinitas"]["t1"])
            sal_source = "nowcast_ml_fallback"
        else:
            sal_base = STATION_CLIM_SAL_BASELINE[station]
            sal_source = "climatology_weather_only"

        sal_obs_6h_drop = float(spre.get("Salinitas", {}).get("recent_6h_drop", 0.0))
        sal_obs_6h_swing = float(spre.get("Salinitas", {}).get("recent_6h_swing", 0.0))
        sal_drop_ml = float(svars.get("Salinitas", {}).get("delta_max_drop", 0.0)) if self.use_awq_ml else 0.0
        d_eff = max(1.0, d_rain)
        sal_drop_formula = sal_base * (1.0 - float(np.exp(-0.018 * (i_max_any / d_eff))))
        sal_drop_eff = round(max(sal_obs_6h_drop, sal_drop_formula, sal_drop_ml), 2)
        sal_swing_eff = round(max(sal_drop_eff, sal_obs_6h_swing), 2)

        # 4. BOD5 & COD (STRICT: never fabricate from bad ML when sensor is faulty!)
        bod_obs = sobs.get("BOD5")
        cod_obs = sobs.get("COD")
        bod_max_obs = spre.get("BOD5", {}).get("max")
        cod_max_obs = spre.get("COD", {}).get("max")

        if cod_obs is not None or bod_obs is not None:
            bod_max_val: Optional[float] = round(float(bod_max_obs), 2) if bod_max_obs is not None else None
            cod_candidates = []
            if cod_max_obs is not None:
                cod_candidates.append(float(cod_max_obs))
            if bod_max_obs is not None:
                cod_candidates.append(6.73 * float(bod_max_obs))
            cod_est: Optional[float] = round(max(cod_candidates), 2)
            cod_source = "obs_qa_valid"
        elif self.use_awq_ml and ("COD" in svars or "BOD5" in svars):
            bod_max_val = round(float(svars.get("BOD5", {}).get("max_24h", 0.0)), 2)
            cod_est = round(max(float(svars.get("COD", {}).get("max_24h", 0.0)), 6.73 * bod_max_val), 2)
            cod_source = "nowcast_ml_fallback"
        else:
            bod_max_val = None
            cod_est = None
            cod_source = "sensor_fault_unavailable"

        # 5. pH (QA-valid recent 6h obs + minor rain acidification estimate)
        ph_obs = sobs.get("pH")
        if ph_obs is not None:
            ph_base = min(float(ph_obs), float(spre["pH"].get("recent_6h_min", ph_obs)))
            ph_rain_drop = 0.08 * max(0.0, d_rain - 2.0) if rain_active else 0.0
            ph_min_eff: Optional[float] = round(max(4.5, ph_base - ph_rain_drop), 2)
        elif self.use_awq_ml and "pH" in svars:
            ph_min_eff = round(float(svars["pH"]["min_24h"]), 2)
        else:
            ph_min_eff = None

        # 6. EC (QA-valid obs)
        ec_obs = sobs.get("EC")
        if ec_obs is not None:
            ec_max_eff: Optional[float] = round(max(float(ec_obs), float(spre["EC"]["max"])), 1)
            ec_hours_gt_3000 = int(spre["EC"].get("hours_ec_gt_3000", 0))
        elif self.use_awq_ml and "EC" in svars:
            ec_max_eff = round(float(svars["EC"]["max_24h"]), 1)
            ec_hours_gt_3000 = int(svars["EC"].get("hours_ec_gt_3000", 0))
        else:
            ec_max_eff = None
            ec_hours_gt_3000 = 0

        # 7. Water temperature drop (QA-valid active 6h drop + rain cooling physics)
        temp_drop_obs = float(spre.get("Suhu_Air", {}).get("recent_6h_drop", 0.0))
        temp_drop_ml = float(svars.get("Suhu_Air", {}).get("delta_max_drop", 0.0)) if self.use_awq_ml else 0.0
        dt_water = round(max(temp_drop_obs, temp_drop_ml, 0.04 * i_max_any), 2)

        # 8. Dynamic MHEWI (0-100): re-normalizes weights over available components so missing
        #    COD/Tide probes do not silently drag the index toward 0 or inject fake ML scores.
        thi_aws_id = STATION_THI_AWS[station]
        thi_val = float(st_weather.get(thi_aws_id, {}).get("THI_max", 78.0))

        raw_sub: Dict[str, Optional[float]] = {
            "DO": float(np.clip((4.0 - do_min_eff) / 4.0 * 100.0, 0.0, 100.0)),
            "Salinitas": float(np.clip(sal_swing_eff / 10.0 * 100.0, 0.0, 100.0)),
            "COD": float(np.clip(cod_est / 150.0 * 100.0, 0.0, 100.0)) if cod_est is not None else None,
            "THI": float(np.clip((thi_val - 75.0) / 15.0 * 100.0, 0.0, 100.0)),
            "Tide": float(np.clip(tide_max_awq1 / 80.0 * 100.0, 0.0, 100.0)) if tide_max_awq1 is not None else None,
        }

        avail_weight = sum(MHEWI_BASE_WEIGHTS[k] for k, v in raw_sub.items() if v is not None)
        weighted_parts: Dict[str, float] = {}
        for k, base_w in MHEWI_BASE_WEIGHTS.items():
            val = raw_sub[k]
            if val is not None and avail_weight > 0:
                norm_w = base_w / avail_weight
                weighted_parts[k] = round(norm_w * val, 2)
            else:
                weighted_parts[k] = 0.0

        mhewi_score = round(sum(weighted_parts.values()), 1)
        mhewi_status, mhewi_color = _mhewi_to_status(mhewi_score)
        dominant_driver = max(weighted_parts.items(), key=lambda kv: kv[1])[0]

        return {
            "station": station,
            "basin": basin,
            "kappa": kappa,
            "sensor_health": sensor_health,
            "obs_source": stn_summary.get("obs_source"),
            "latest_timestamp": stn_summary.get("latest_timestamp"),
            "obs_age_hours": stn_summary.get("age_hours"),
            "valid_variable_count": len(valid_vars),
            "total_variable_count": len(OBS_COL_ALIASES),
            "do_baseline_source": do_baseline_source,
            "DO_ref_mg_L": do_ref,
            "DO_min_ml_mg_L": round(float(do_ml_min), 2) if (self.use_awq_ml and do_ml_min is not None) else None,
            "DO_min_model_c_4in1_mg_L": do_min_model_c,
            "DO_min_hybrid_mg_L": do_min_eff,
            "model_c_components": {
                "rain_load_penalty": rain_load_term,
                "rain_duration_penalty": dur_penalty_4in1,
                "solar_term": sun_term_4in1,
                "realtime_roc_penalty": roc_do_penalty,
            },
            "D_hypoxia_hours": d_hypoxia,
            "D_anoxia_hours": d_anoxia,
            "Sal_source": sal_source,
            "Sal_base_ppt": round(sal_base, 2),
            "Sal_drop_est_ppt": sal_drop_eff,
            "COD_source": cod_source,
            "BOD5_max_mg_L": bod_max_val,
            "COD_max_est_mg_L": cod_est,
            "pH_min": ph_min_eff,
            "EC_max_uS_cm": ec_max_eff,
            "EC_hours_gt_3000": ec_hours_gt_3000,
            "dT_water_drop_C": dt_water,
            "rate_of_change": sroc,
            "MHEWI": {
                "score": mhewi_score,
                "status": mhewi_status,
                "color_code": mhewi_color,
                "dominant_driver": dominant_driver,
                "active_weight_coverage_pct": round(avail_weight * 100.0, 1),
                "sub_scores_raw": {
                    "S_DO": round(raw_sub["DO"], 1) if raw_sub["DO"] is not None else None,
                    "S_Salinitas": round(raw_sub["Salinitas"], 1) if raw_sub["Salinitas"] is not None else None,
                    "S_COD": round(raw_sub["COD"], 1) if raw_sub["COD"] is not None else None,
                    "S_THI": round(raw_sub["THI"], 1) if raw_sub["THI"] is not None else None,
                    "S_Tide": round(raw_sub["Tide"], 1) if raw_sub["Tide"] is not None else None,
                },
                "sub_scores_weighted": weighted_parts,
            },
            "qa_fallback_variables": faulty_vars,
            "qa_details": qa_flags,
        }

    # -------------------------------------------------------------------------
    # POST-STORM t+18h HYSTERESIS / RECOVERY LOCK STATE
    # -------------------------------------------------------------------------
    def _update_hysteresis_state(
        self,
        now_dt: datetime,
        storm_trigger: bool,
        peak_status: str,
        peak_mhewi: float,
    ) -> Dict[str, Any]:
        prev_state: Dict[str, Any] = {}
        if self.state_file.exists():
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    prev_state = json.load(f)
            except Exception:
                prev_state = {}

        lock_until_dt: Optional[datetime] = None
        if prev_state.get("gate_lock_until"):
            try:
                lock_until_dt = datetime.strptime(prev_state["gate_lock_until"], "%Y-%m-%d %H:%M:%S")
            except Exception:
                lock_until_dt = None

        if storm_trigger:
            new_lock = now_dt + timedelta(hours=HYSTERESIS_LOCK_HOURS)
            if lock_until_dt is None or new_lock > lock_until_dt:
                lock_until_dt = new_lock
            state_out = {
                "last_storm_timestamp": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "last_peak_status": peak_status,
                "last_peak_mhewi": round(peak_mhewi, 1),
                "gate_lock_until": lock_until_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "updated_at": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            }
        else:
            state_out = {
                "last_storm_timestamp": prev_state.get("last_storm_timestamp"),
                "last_peak_status": prev_state.get("last_peak_status", peak_status),
                "last_peak_mhewi": prev_state.get("last_peak_mhewi", round(peak_mhewi, 1)),
                "gate_lock_until": lock_until_dt.strftime("%Y-%m-%d %H:%M:%S") if lock_until_dt else None,
                "updated_at": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            }

        os.makedirs(self.state_file.parent, exist_ok=True)
        try:
            with open(self.state_file, "w", encoding="utf-8") as f:
                json.dump(state_out, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

        lock_active = bool(lock_until_dt is not None and now_dt < lock_until_dt)
        hours_remaining = (
            round(max(0.0, (lock_until_dt - now_dt).total_seconds() / 3600.0), 1)
            if lock_active and lock_until_dt is not None
            else 0.0
        )

        return {
            "hysteresis_window_hours": HYSTERESIS_LOCK_HOURS,
            "storm_trigger_now": storm_trigger,
            "recovery_lock_active": lock_active,
            "hours_remaining": hours_remaining,
            "last_storm_timestamp": state_out["last_storm_timestamp"],
            "gate_reopen_safe_after": state_out["gate_lock_until"],
            "advisory": (
                f"KUNCI PEMULIHAN HISTERESIS AKTIF ({hours_remaining:.1f} jam tersisa hingga {state_out['gate_lock_until']}): "
                "Retensi BOD5/COD pasca hujan berlangsung >18 jam (Kd > Ka). Jangan buka pintu intake penuh atau matikan aerasi sebelum masa pemulihan selesai."
                if lock_active
                else "Tidak ada kunci pemulihan histeresis aktif; kualitas air dalam fase baseline normal."
            ),
        }

    # -------------------------------------------------------------------------
    # MAIN EVALUATION PIPELINE
    # -------------------------------------------------------------------------
    def evaluate_all_scenarios(
        self, reference_time: Optional[datetime] = None
    ) -> Dict[str, Any]:
        """
        Evaluates all 11 Multi-Sector EWS scenarios + Model C (4-in-1) + MHEWI (0-100)
        across AWQ1..3 and AWS1..4, exporting structured CSV and JSON artifacts.
        """
        now_dt = reference_time if reference_time is not None else datetime.now()
        st_weather, superpos, aws_health = self._build_weather_intelligence(now_dt)

        awq_summaries = {
            stn: self._load_station_data(stn, now_dt)
            for stn in ["AWQ1", "AWQ2", "AWQ3"]
        }

        awq1_obs = awq_summaries["AWQ1"]["obs_t0"]
        awq1_pre = awq_summaries["AWQ1"]["obs_pre24"]
        awq3_obs = awq_summaries["AWQ3"]["obs_t0"]

        # Tide from QA-valid AWQ1 observation (never fabricated from bad ML when decoupled)
        tide_obs_awq1 = awq1_obs.get("Pasang_Surut")
        if tide_obs_awq1 is not None:
            tide_max_awq1: Optional[float] = round(
                max(float(tide_obs_awq1), float(awq1_pre["Pasang_Surut"]["max"])), 1
            )
            d_rob_hours = max(0, int(awq1_pre["Pasang_Surut"].get("hours_above_10cm", 0)))
            tide_source = "obs_awq1_qa_valid"
        elif self.use_awq_ml and "Pasang_Surut" in awq_summaries["AWQ1"]["variables"]:
            tide_max_awq1 = float(awq_summaries["AWQ1"]["variables"]["Pasang_Surut"]["max_24h"])
            d_rob_hours = int(awq_summaries["AWQ1"]["variables"]["Pasang_Surut"].get("hours_above_10cm", 6))
            tide_source = "nowcast_ml_fallback"
        else:
            # Astronomical spring-neap proxy (safe conservative estimate when AWQ1 tide sensor is offline)
            doy = now_dt.timetuple().tm_yday
            spring_idx = float(np.cos(2 * np.pi * doy / 14.765))
            tide_max_awq1 = round(25.0 + 25.0 * max(0.0, spring_idx), 1)
            d_rob_hours = 6 if tide_max_awq1 > 10.0 else 0
            tide_source = "astronomical_proxy_sensor_offline"

        s5 = st_weather["IPEKAL5"]
        s6 = st_weather["IPEKAL6"]
        s7 = st_weather["IPEKAL7"]
        s8 = st_weather["IPEKAL8"]

        i_up = max(float(s7["I_peak_mm_h"]), float(s8["I_peak_mm_h"]))
        r_up = max(float(s7["R_tot_24h_mm"]), float(s8["R_tot_24h_mm"]))
        i_coast = max(float(s5["I_peak_mm_h"]), float(s6["I_peak_mm_h"]))
        r_coast = max(float(s5["R_tot_24h_mm"]), float(s6["R_tot_24h_mm"]))
        r_max_any = max(r_up, r_coast)
        i_max_any = max(i_up, i_coast)

        # Evaluate Model C (4-in-1) & Dynamic MHEWI for ALL 3 AWQ stations
        station_assessments: Dict[str, Dict[str, Any]] = {
            stn: self._evaluate_station_4in1_and_mhewi(
                station=stn,
                stn_summary=awq_summaries[stn],
                awq1_summary=awq_summaries["AWQ1"],
                superpos=superpos,
                st_weather=st_weather,
                r_max_any=r_max_any,
                i_max_any=i_max_any,
                tide_max_awq1=tide_max_awq1,
            )
            for stn in ["AWQ1", "AWQ2", "AWQ3"]
        }

        st1 = station_assessments["AWQ1"]
        st2 = station_assessments["AWQ2"]
        st3 = station_assessments["AWQ3"]

        awq_telemetry_health = {
            stn: {
                "health": station_assessments[stn]["sensor_health"],
                "obs_source": station_assessments[stn]["obs_source"],
                "latest_timestamp": station_assessments[stn]["latest_timestamp"],
                "age_hours": station_assessments[stn]["obs_age_hours"],
                "valid_variables": f"{station_assessments[stn]['valid_variable_count']}/{station_assessments[stn]['total_variable_count']}",
                "faulty_variables": station_assessments[stn]["qa_fallback_variables"],
            }
            for stn in ["AWQ1", "AWQ2", "AWQ3"]
        }

        do_min_awq2 = st2["DO_min_hybrid_mg_L"]
        do_min_4in1_awq2 = st2["DO_min_model_c_4in1_mg_L"]
        do_min_awq3 = st3["DO_min_hybrid_mg_L"]
        d_hypoxia_awq2 = st2["D_hypoxia_hours"]
        d_anoxia_awq2 = st2["D_anoxia_hours"]
        sal_base_awq2 = st2["Sal_base_ppt"]
        sal_drop_awq2 = st2["Sal_drop_est_ppt"]
        cod_est_awq2 = st2["COD_max_est_mg_L"]
        cod_est_awq3 = st3["COD_max_est_mg_L"]
        ph_min_awq2 = st2["pH_min"]
        dt_water_awq2 = st2["dT_water_drop_C"]

        d_rain_max = int(superpos["max_D_rain_hours"])
        d_sun_min = float(superpos["min_D_sun_hours"])
        dur_penalty_4in1 = st2["model_c_components"]["rain_duration_penalty"]

        scenarios_list: List[Dict[str, Any]] = []

        def add_scenario(
            scenario_id: str,
            unified_key: str,
            scenario_name: str,
            sector: str,
            status: str,
            trigger_metric: str,
            lead_time_h: float,
            predicted_impact: str,
            recommended_action: str,
        ) -> None:
            scenarios_list.append(
                {
                    "Scenario_ID": scenario_id,
                    "Unified_Scenario_Key": unified_key,
                    "Scenario_Name": scenario_name,
                    "Sector": sector,
                    "Status": status,
                    "Color_Code": STATUS_COLOR[status],
                    "Trigger_Metric": trigger_metric,
                    "Lead_Time_EWS_Hours": round(float(lead_time_h), 2),
                    "Predicted_Impact": predicted_impact,
                    "Recommended_Action": recommended_action,
                }
            )

        # SKENARIO 1: Badai Hujan Hulu (IPEKAL7 Jolotigo / IPEKAL8 Simego)
        t_ews_up = min(float(s7["T_EWS_arrival_hours"]), float(s8["T_EWS_arrival_hours"]))
        gate_close_up = round(max(1.0, t_ews_up - 2.0), 1)
        if i_up >= 30.0 or r_up >= 50.0 or (r_up >= 30.0 and do_min_awq2 < 1.0):
            scen1_status = "AWAS / KRITIS"
        elif i_up >= 20.0 or r_up >= 35.0 or (r_up >= 15.0 and do_min_awq2 < 2.0):
            scen1_status = "SIAGA"
        elif i_up >= 10.0 or r_up >= 15.0:
            scen1_status = "WASPADA"
        else:
            scen1_status = "NORMAL"
        add_scenario(
            "SKENARIO_1",
            "S1_DO_Hypoxia",
            "Badai Hujan Hulu (IPEKAL7 Jolotigo / IPEKAL8 Simego)",
            "Akuakultur Tambak & Muara (AWQ2/AWQ3)",
            scen1_status,
            f"I_peak={i_up:.1f} mm/h, R_tot={r_up:.1f} mm",
            t_ews_up,
            f"Gelombang limpasan hulu tiba dlm {t_ews_up:.1f} jam; DO_min Model-C AWQ2={do_min_awq2:.2f} mg/L ({st2['do_baseline_source']}), AWQ3={do_min_awq3:.2f} mg/L ({st3['do_baseline_source']})",
            (
                f"Tutup pintu intake tambak maksimal jam ke-{gate_close_up:.1f}; nyalakan kincir penuh mulai jam ke-{max(1.0, t_ews_up-1.0):.1f}."
                if scen1_status != "NORMAL"
                else "Pantau curah hujan hulu AWS3/AWS4 secara berkala; operasi tambak normal."
            ),
        )

        # SKENARIO 2: Badai Hujan Lokal Pesisir (IPEKAL5 Krapyak / IPEKAL6 Jeruksari)
        t_ews_coast = min(float(s5["T_EWS_arrival_hours"]), float(s6["T_EWS_arrival_hours"]))
        gate_close_coast = round(max(1.0, 0.5 * t_ews_coast), 1)
        if i_coast >= 25.0 or r_coast >= 40.0:
            scen2_status = "AWAS / KRITIS"
        elif i_coast >= 15.0 or r_coast >= 25.0:
            scen2_status = "SIAGA"
        elif i_coast >= 5.0 or r_coast >= 10.0:
            scen2_status = "WASPADA"
        else:
            scen2_status = "NORMAL"
        add_scenario(
            "SKENARIO_2",
            "S1_DO_Hypoxia",
            "Badai Hujan Lokal Pesisir & Urban First-Flush (IPEKAL5/IPEKAL6)",
            "Akuakultur Tambak & Estuari (AWQ1/AWQ2/AWQ3)",
            scen2_status,
            f"I_peak={i_coast:.1f} mm/h, R_tot={r_coast:.1f} mm",
            t_ews_coast,
            f"First-flush perkotaan tiba dlm {t_ews_coast:.1f} jam (limpasan langsung {gate_close_coast:.1f} jam); DO_min AWQ2={do_min_awq2:.2f} mg/L, AWQ3={do_min_awq3:.2f} mg/L",
            (
                f"Tutup pintu intake tambak segera (maks jam ke-{gate_close_coast:.1f}); lakukan skimming air hujan permukaan."
                if scen2_status != "NORMAL"
                else "Tidak ada ancaman first-flush pesisir aktif; pertahankan SOP aerasi rutin."
            ),
        )

        # SKENARIO 3: Hujan Persisten (D_rain >= 4 Jam) & Photosynthetic Blackout (Model C 4-in-1)
        diesel_liters_per_ha = round(
            (d_anoxia_awq2 * 2.2) + (max(0.0, d_hypoxia_awq2 - d_anoxia_awq2) * 1.1), 1
        )
        if (d_rain_max >= 6 and d_sun_min < 5.0) or do_min_awq2 < 0.5 or d_anoxia_awq2 >= 6.0:
            scen3_status = "AWAS / KRITIS"
        elif d_rain_max >= 4 or do_min_awq2 < 2.0 or d_hypoxia_awq2 >= 12.0:
            scen3_status = "SIAGA"
        elif d_sun_min < 5.0 or d_hypoxia_awq2 >= 6.0 or d_rain_max >= 2:
            scen3_status = "WASPADA"
        else:
            scen3_status = "NORMAL"
        add_scenario(
            "SKENARIO_3",
            "S1_DO_Hypoxia",
            "Hujan Persisten (Tipping Point >= 4 Jam) & Photosynthetic Blackout (Model C 4-in-1)",
            "Manajemen Energi & Aerasi Tambak (AWQ2/AWQ3)",
            scen3_status,
            f"D_rain={d_rain_max} jam, D_sun={d_sun_min:.1f} jam/hari, Penalti 4-in-1=-{dur_penalty_4in1:.2f} mg/L",
            3.0,
            f"Durasi Hipoksia={d_hypoxia_awq2:.1f} jam, Durasi Anoksia={d_anoxia_awq2:.1f} jam; DO_min Model-C AWQ2={do_min_4in1_awq2:.2f} mg/L",
            f"Siapkan stok solar genset {diesel_liters_per_ha:.1f} Liter/ha untuk operasi aerator tanpa putus.",
        )

        # SKENARIO 4: Banjir Majemuk (Compound Flooding: Hujan + Pasang Rob > 10 cm)
        tide_val = float(tide_max_awq1) if tide_max_awq1 is not None else 0.0
        delta_t_retention = round(d_rob_hours * (1.0 + max(0.0, tide_val) / 50.0), 2)
        t_pump_max = round(max(2.0, 24.0 - delta_t_retention), 1)
        if r_max_any >= 30.0 and tide_val >= 50.0:
            scen4_status = "AWAS / KRITIS"
        elif (r_max_any >= 20.0 and tide_val > 10.0) or tide_val >= 60.0:
            scen4_status = "SIAGA"
        elif tide_val > 10.0:
            scen4_status = "WASPADA"
        else:
            scen4_status = "NORMAL"
        tide_tag = "" if tide_source == "obs_awq1_qa_valid" else f" [{tide_source}]"
        add_scenario(
            "SKENARIO_4",
            "S9_Compound_Flooding",
            "Banjir Majemuk (Compound Flooding: Hujan + Pasang Rob > 10 cm)",
            "Pertanian Padi Sawah Pesisir & Drainase Kota",
            scen4_status,
            f"R_tot={r_max_any:.1f} mm, Pasang_Max={tide_val:.1f} cm (D_rob={d_rob_hours} jam){tide_tag}",
            6.0,
            f"Backwater lock menahan genangan salin +{delta_t_retention:.1f} jam; batas aman akar padi tersisa {t_pump_max:.1f} jam",
            f"Tutup klep flap-gate irigasi sawah; wajib operasikan pompa aksial pembuangan dalam < {t_pump_max:.1f} jam.",
        )

        # SKENARIO 5A: Syok Salinitas Mendadak (Flash Osmotic Shock) & Dosis Dolomit
        sal_drop_max = max(st1["Sal_drop_est_ppt"], sal_drop_awq2, st3["Sal_drop_est_ppt"])
        dolomit_kg_ha = (
            round(100.0 + 25.0 * max(0.0, sal_drop_max - 3.0), 1) if sal_drop_max >= 2.0 else 0.0
        )
        if sal_drop_max >= 6.0:
            scen5_status = "AWAS / KRITIS"
        elif sal_drop_max >= 4.0:
            scen5_status = "SIAGA"
        elif sal_drop_max >= 2.0:
            scen5_status = "WASPADA"
        else:
            scen5_status = "NORMAL"
        sal_qa_note = "" if st2["Sal_source"] == "obs_qa_valid" else f" [AWQ2:{st2['Sal_source']}]"
        add_scenario(
            "SKENARIO_5",
            "S2_Salinity_Halocline",
            "Syok Salinitas Mendadak (Flash Osmotic Shock)",
            "Akuakultur Udang/Bandeng (AWQ1/AWQ2/AWQ3)",
            scen5_status,
            f"AWQ1 Sal={st1['Sal_base_ppt']:.1f} (dS=-{st1['Sal_drop_est_ppt']:.2f}), AWQ2={sal_base_awq2:.1f} (dS=-{sal_drop_awq2:.2f}){sal_qa_note}",
            4.5,
            f"Penurunan salinitas -{sal_drop_max:.2f} ppt mengancam osmoregulasi & gagal ganti kulit (molting)",
            (
                f"Lakukan top-skimming drain air permukaan & tebar Kapur Dolomit {dolomit_kg_ha:.1f} kg/ha."
                if dolomit_kg_ha > 0
                else "Salinitas stabil; tidak diperlukan penebaran dolomit darurat."
            ),
        )

        # SKENARIO 5B: Intrusi Salinitas Irigasi Sawah (EC > 3,000 uS/cm pada sensor QA-valid)
        ec_awq1 = st1["EC_max_uS_cm"]
        ec_awq3 = st3["EC_max_uS_cm"]
        valid_ecs = [v for v in [ec_awq1, ec_awq3] if v is not None]
        if valid_ecs:
            ec_paddy_max = max(valid_ecs)
            ec_paddy_mscm = round(ec_paddy_max / 1000.0, 2)
            if ec_paddy_max >= 6000.0:
                scen5b_status = "AWAS / KRITIS"
            elif ec_paddy_max >= 3000.0:
                scen5b_status = "SIAGA"
            elif ec_paddy_max >= 1500.0:
                scen5b_status = "WASPADA"
            else:
                scen5b_status = "NORMAL"
            ec1_txt = f"{ec_awq1:.0f} uS/cm" if ec_awq1 is not None else "SENSOR_FAULT"
            ec3_txt = f"{ec_awq3:.0f} uS/cm" if ec_awq3 is not None else "SENSOR_FAULT"
            ec_trigger = f"EC_max AWQ1={ec1_txt}, AWQ3={ec3_txt} ({ec_paddy_mscm:.2f} mS/cm)"
            ec_impact = f"Konduktivitas air irigasi mencapai {ec_paddy_mscm:.2f} mS/cm (ambang toksik padi >3.0 mS/cm; risiko puso/sterilitas gabah)"
            ec_action = "TUTUP pintu irigasi sawah dari saluran muara AWQ1/AWQ3; alihkan suplai dari embung/irigasi hulu tawar hingga EC < 2,000 uS/cm."
        else:
            ec_paddy_max = 0.0
            scen5b_status = "WASPADA" if tide_val >= 50.0 and r_max_any < 5.0 else "NORMAL"
            ec_trigger = "EC AWQ1=SENSOR_FAULT, AWQ3=SENSOR_FAULT [Evaluasi Proksi Pasang]"
            ec_impact = "Sensor EC AWQ1/AWQ3 tidak tersedia/rusak; risiko intrusi garam dinilai dari pasang rob & minim hujan."
            ec_action = "Lakukan pengecekan salinitas manual (handheld EC-meter) sebelum membuka pintu irigasi sawah; perbaiki probe EC."
        add_scenario(
            "SKENARIO_5B_PADDY_EC",
            "S5_Paddy_Salinity",
            "Intrusi Salinitas Irigasi Padi Pesisir (EC > 3,000 uS/cm di AWQ1/AWQ3)",
            "Pertanian Padi Sawah Pesisir (AWQ1/AWQ3)",
            scen5b_status,
            ec_trigger,
            2.0,
            ec_impact,
            ec_action,
        )

        # SKENARIO 6: Limbah Kimia Batik (COD > 130 mg/L) & Gas Racun H2S
        valid_cods = [v for v in [st1["COD_max_est_mg_L"], cod_est_awq2, cod_est_awq3] if v is not None]
        ph_ref_h2s = (
            ph_min_awq2
            if ph_min_awq2 is not None
            else (st1["pH_min"] if st1["pH_min"] is not None else 7.6)
        )
        f_h2s_pct = round(100.0 / (1.0 + (10.0 ** (ph_ref_h2s - 7.0))), 1)

        if valid_cods:
            cod_peak_all = max(valid_cods)
            if (cod_peak_all > 150.0 and min(do_min_awq2, do_min_awq3) < 1.5) or cod_peak_all > 180.0:
                scen6_status = "AWAS / KRITIS"
            elif cod_peak_all > 130.0 or (cod_peak_all > 100.0 and do_min_awq2 < 2.0):
                scen6_status = "SIAGA"
            elif cod_peak_all > 80.0:
                scen6_status = "WASPADA"
            else:
                scen6_status = "NORMAL"
            cod_trigger = (
                f"COD_max={cod_peak_all:.1f} mg/L, pH_min={ph_ref_h2s:.2f}, DO_min={do_min_awq2:.2f} mg/L"
            )
            cod_impact = (
                f"Plume kimia batik terukur (COD {cod_peak_all:.1f} mg/L); fraksi gas H2S tak terionisasi {f_h2s_pct:.1f}%."
            )
            cod_action = "Blokade pintu intake tambak; jaga pH >= 7.8 dengan kapur tohor (CaO) & nyalakan kincir permukaan untuk stripping gas H2S."
        else:
            # All COD/BOD5 probes are faulty/clamped: NEVER fabricate ML COD alert; use storm first-flush proxy
            cod_peak_all = None
            if r_coast >= 35.0 or r_up >= 45.0:
                scen6_status = "SIAGA"
            elif r_coast >= 15.0 or r_up >= 25.0:
                scen6_status = "WASPADA"
            else:
                scen6_status = "NORMAL"
            cod_trigger = (
                f"Sensor COD/BOD5 AWQ1-3 FAULT/FLATLINE [Proksi First-Flush: R_coast={r_coast:.1f} mm, R_up={r_up:.1f} mm, pH={ph_ref_h2s:.2f}]"
            )
            cod_impact = (
                f"Probe COD/BOD5 sedang bermasalah (tidak memakai fallback ML); risiko penggelontoran limbah batik dievaluasi dari curah hujan first-flush (fraksi H2S={f_h2s_pct:.1f}%)."
            )
            cod_action = (
                "Waspada penggelontoran limbah saat hujan deras & uji sampel air manual; segera kalibrasi/perbaiki sensor COD/BOD5 AWQ1-3."
                if scen6_status != "NORMAL"
                else "Tidak ada pemicu first-flush hujan; segera perbaiki/kalibrasi sensor COD/BOD5 AWQ1-3 agar pemantauan limbah batik aktif kembali."
            )
        add_scenario(
            "SKENARIO_6",
            "S8_Batik_Chemical_Plume",
            "Gelombang Limbah Kimia Batik (COD/BOD5 ~ 6.73) & Toksisitas H2S",
            "Kualitas Air Tambak & Sanitasi Lingkungan (AWQ2/AWQ3)",
            scen6_status,
            cod_trigger,
            10.0,
            cod_impact,
            cod_action,
        )

        # SKENARIO 7: Syok Termal Air (dT <= -2.5 C) & Rasio Puasa Pakan (FRR%)
        dt_water_eff = max(st1["dT_water_drop_C"], dt_water_awq2)
        low_do_flag = 1.0 if do_min_awq2 < 2.5 else 0.0
        frr_pct = round(min(100.0, 25.0 * abs(dt_water_eff) + 30.0 * low_do_flag), 1)
        if frr_pct >= 80.0:
            scen7_status = "AWAS / KRITIS"
        elif frr_pct >= 55.0:
            scen7_status = "SIAGA"
        elif frr_pct >= 30.0:
            scen7_status = "WASPADA"
        else:
            scen7_status = "NORMAL"
        add_scenario(
            "SKENARIO_7",
            "S4_H2S_NH3_Toxicity",
            "Syok Termal Air & Manajemen Pakan Tambak (Feed Reduction Ratio)",
            "Manajemen Pakan Akuakultur (AWQ1/AWQ2)",
            scen7_status,
            f"|dT_water|={dt_water_eff:.2f} C, DO_min={do_min_awq2:.2f} mg/L",
            11.0,
            "Penurunan metabolisme ikan/udang; pakan tak termakan berisiko membusuk menjadi amonia (NH3)",
            (
                f"Pangkas dosis pakan sebesar FRR = {frr_pct:.0f}% selama 12-18 jam ke depan."
                if frr_pct >= 30.0
                else "Suhu air dan DO stabil; pemberian pakan dapat berjalan normal (FRR < 30%)."
            ),
        )

        # SKENARIO 8: Heat Stress Peternakan Pesisir (THI >= 80) & Kecepatan Kipas
        thi_max_coast = max(float(s5["THI_max"]), float(s6["THI_max"]))
        thi_hrs_coast = max(int(s5["THI_hours_ge80"]), int(s6["THI_hours_ge80"]))
        dhl_coast = max(float(s5["DHL_24h"]), float(s6["DHL_24h"]))
        v_fan_ms = round(1.0 + 0.25 * max(0.0, thi_max_coast - 78.0), 2)
        if thi_max_coast >= 85.0 or dhl_coast >= 40.0:
            scen8_status = "AWAS / KRITIS"
        elif thi_max_coast >= 82.0 or dhl_coast >= 20.0:
            scen8_status = "SIAGA"
        elif thi_max_coast >= 80.0:
            scen8_status = "WASPADA"
        else:
            scen8_status = "NORMAL"
        add_scenario(
            "SKENARIO_8",
            "S7_Livestock_Heat_THI",
            "Cekaman Panas Ternak Pesisir (THI & Daily Heat Load)",
            "Peternakan Sapi & Unggas Pesisir (IPEKAL5/IPEKAL6)",
            scen8_status,
            f"THI_max={thi_max_coast:.1f} ({thi_hrs_coast} jam >=80), DHL={dhl_coast:.1f} THI-jam",
            1.0,
            f"Beban panas harian {dhl_coast:.1f} THI-jam mengancam produksi susu/telur & memicu heat stroke",
            f"Set kecepatan exhaust fan kandang >= {v_fan_ms:.2f} m/s, aktifkan misting, & geser pakan ke malam hari.",
        )

        # SKENARIO 9: Propagasi Antar-AWQ (AWQ1->AWQ2 +3h & AWQ1<->AWQ3 +4h) + Telemetry Failover
        bod_awq1_now = awq1_obs.get("BOD5")
        do_awq1_now = awq1_obs.get("DO")
        sal_awq1_now = awq1_obs.get("Salinitas")
        sal_awq3_now = awq3_obs.get("Salinitas")

        bod_awq2_t3 = round(4.85 + 1.08 * float(bod_awq1_now), 2) if bod_awq1_now is not None else None
        do_awq2_t3 = round(max(0.0, 1.12 * float(do_awq1_now) - 1.35), 2) if do_awq1_now is not None else None
        sal_grad_1_3 = (
            round(float(sal_awq1_now) - float(sal_awq3_now), 2)
            if (sal_awq1_now is not None and sal_awq3_now is not None)
            else None
        )

        if (bod_awq1_now is not None and float(bod_awq1_now) > 20.0) or (do_awq2_t3 is not None and do_awq2_t3 < 1.0):
            scen9_status = "AWAS / KRITIS"
        elif (
            (bod_awq1_now is not None and float(bod_awq1_now) > 18.0)
            or (do_awq2_t3 is not None and do_awq2_t3 < 1.5)
            or (sal_grad_1_3 is not None and abs(sal_grad_1_3) > 12.0)
        ):
            scen9_status = "SIAGA"
        elif (
            (bod_awq1_now is not None and float(bod_awq1_now) > 15.0)
            or aws_health["aws_failover_recommended"]
            or st2["sensor_health"] in {"SENSOR_FAULT", "STALE_OFFLINE"}
            or st3["sensor_health"] in {"SENSOR_FAULT", "STALE_OFFLINE"}
        ):
            scen9_status = "WASPADA"
        else:
            scen9_status = "NORMAL"

        failover_tag = " [MODE FALLBACK AWS AKTIF]" if aws_health["aws_failover_recommended"] else ""
        bod1_s = f"{float(bod_awq1_now):.2f}" if bod_awq1_now is not None else "FAULT"
        do1_s = f"{float(do_awq1_now):.2f}" if do_awq1_now is not None else "FAULT"
        sal1_s = f"{float(sal_awq1_now):.1f} ppt" if sal_awq1_now is not None else "FAULT"
        sal3_s = f"{float(sal_awq3_now):.1f} ppt" if sal_awq3_now is not None else "OFFLINE"
        do2_t3_s = f"{do_awq2_t3:.2f} mg/L" if do_awq2_t3 is not None else "N/A"
        bod2_t3_s = f"{bod_awq2_t3:.2f}" if bod_awq2_t3 is not None else "N/A (BOD1 FAULT)"
        grad_s = f"{sal_grad_1_3:+.1f} ppt" if sal_grad_1_3 is not None else "N/A (AWQ3 OFFLINE)"

        add_scenario(
            "SKENARIO_9",
            "S1_DO_Hypoxia",
            f"Propagasi Hidrodinamika Antar-Stasiun (AWQ1->AWQ2 +3j & AWQ1<->AWQ3 +4j){failover_tag}",
            "Redundansi Peringatan Dini Muara-Tambak-Estuari",
            scen9_status,
            f"AWQ1: BOD5={bod1_s}, DO={do1_s}, Sal={sal1_s} | AWQ3 Sal={sal3_s}",
            3.0,
            f"Transmisi ke AWQ2 (t+3j): BOD5={bod2_t3_s}, DO={do2_t3_s} | Gradien salinitas AWQ1-AWQ3 (+4j)={grad_s}",
            "Gunakan AWQ1 sebagai acuan propagasi +3 jam menuju tambak AWQ2; jadwalkan perawatan/kalibrasi sensor AWQ2 & AWQ3.",
        )

        # SKENARIO 10: Superposisi Multi-Lokasi (Hulu + Pesisir Bimodal Knockdown)
        if superpos["bimodal_superposition"] and (r_max_any >= 25.0 or do_min_awq2 < 1.5):
            scen10_status = "AWAS / KRITIS"
        elif superpos["bimodal_superposition"] or superpos["n_active_sites"] >= 3:
            scen10_status = "SIAGA"
        elif superpos["n_active_sites"] >= 2:
            scen10_status = "WASPADA"
        else:
            scen10_status = "NORMAL"
        w1_str = f"{superpos['T_EWS_wave1_coastal_h']} jam" if superpos["T_EWS_wave1_coastal_h"] else "-"
        w2_str = f"{superpos['T_EWS_wave2_upstream_h']} jam" if superpos["T_EWS_wave2_upstream_h"] else "-"
        add_scenario(
            "SUPERPOSISI_DAS",
            "S1_DO_Hypoxia",
            "Superposisi Hujan Multi-Lokasi (Hulu + Pesisir Double-Wave)",
            "Koordinasi Terpadu Seluruh DAS Pekalongan",
            scen10_status,
            f"Lokasi Aktif={superpos['n_active_sites']}/4, Phi_multi={superpos['Phi_multi']:.2f}, L_west={superpos['L_multi_west_AWQ1_AWQ2']:.3f}, L_east={superpos['L_multi_east_AWQ3']:.3f}",
            superpos["T_EWS_wave1_coastal_h"] or 8.0,
            f"Gelombang 1 (Pesisir): {w1_str} | Gelombang 2 (Hulu): {w2_str} | DO_min AWQ2={do_min_awq2:.2f}, AWQ3={do_min_awq3:.2f} mg/L",
            (
                "DILARANG membuka pintu intake di jeda antara Gelombang 1 (Pesisir) dan Gelombang 2 (Hulu)!"
                if scen10_status != "NORMAL"
                else "Tidak terdeteksi superposisi badai ganda hulu-pesisir saat ini."
            ),
        )

        # Aggregate MHEWI & Overall Status + Post-Storm t+18h Hysteresis Lock
        watershed_mhewi_max = max(st["MHEWI"]["score"] for st in station_assessments.values())
        watershed_mhewi_station = max(
            station_assessments.keys(), key=lambda k: station_assessments[k]["MHEWI"]["score"]
        )
        mhewi_status, mhewi_color = _mhewi_to_status(watershed_mhewi_max)
        scenario_peak_status = _max_status(*(s["Status"] for s in scenarios_list))
        raw_overall_status = _max_status(scenario_peak_status, mhewi_status)

        storm_trigger = bool(
            r_max_any >= 15.0
            or i_max_any >= 10.0
            or d_rain_max >= 4
            or do_min_awq2 < 2.0
            or do_min_awq3 < 2.0
        )
        hysteresis_info = self._update_hysteresis_state(
            now_dt=now_dt,
            storm_trigger=storm_trigger,
            peak_status=raw_overall_status,
            peak_mhewi=watershed_mhewi_max,
        )

        overall_status = (
            _max_status(raw_overall_status, "WASPADA")
            if hysteresis_info["recovery_lock_active"]
            else raw_overall_status
        )
        overall_color = STATUS_COLOR[overall_status]

        if self.use_awq_ml:
            ews_mode = "LEGACY_HYBRID_WITH_AWQ_ML"
        elif self.use_weather_forecast:
            ews_mode = "REALTIME_OBS_AND_WEATHER_PHYSICS"
        else:
            ews_mode = "REALTIME_OBS_ONLY"

        df_scenarios = pd.DataFrame(scenarios_list)

        # Save outputs directly to centralized CIS_Pekalongan/Output/WaterQuality_Nowcast
        os.makedirs(self.root_output_dir, exist_ok=True)
        csv_root = self.root_output_dir / "EWS_REALTIME_DECISION_MATRIX_latest.csv"
        df_scenarios.to_csv(csv_root, index=False)
        if self.nowcast_output_dir.resolve() != self.root_output_dir.resolve():
            os.makedirs(self.nowcast_output_dir, exist_ok=True)
            df_scenarios.to_csv(
                self.nowcast_output_dir / "EWS_REALTIME_DECISION_MATRIX_latest.csv", index=False
            )

        alert_payload = {
            "schema_version": "3.0.0",
            "ews_mode": ews_mode,
            "awq_ml_used_for_alerts": self.use_awq_ml,
            "weather_forecast_used": self.use_weather_forecast,
            "methodology": (
                "Real-Time QA/QC AWQ+AWS + Weather Forecast + Validated Model C (4-in-1) "
                "+ Dynamic MHEWI (0-100) + t+18h Hysteresis (Decoupled from AWQ ML Nowcast)"
                if not self.use_awq_ml
                else "Legacy Hybrid: Real-Time QA/QC + AWQ ML Nowcast + Model C (4-in-1) + MHEWI"
            ),
            "generated_at": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "overall_status": overall_status,
            "overall_color_code": overall_color,
            "overall_status_legacy": STATUS_LEGACY_MAP[overall_status],
            "awq_telemetry_health": awq_telemetry_health,
            "watershed_mhewi": {
                "max_score": watershed_mhewi_max,
                "critical_station": watershed_mhewi_station,
                "status": mhewi_status,
                "color_code": mhewi_color,
                "per_station": {
                    stn: station_assessments[stn]["MHEWI"] for stn in ["AWQ1", "AWQ2", "AWQ3"]
                },
            },
            "hysteresis_recovery": hysteresis_info,
            "aws_telemetry_health": aws_health,
            "watershed_superposition": superpos,
            "weather_stations_24h": st_weather,
            "station_assessments": station_assessments,
            "key_mitigation_quantities": {
                "AWQ1_DO_min_hybrid_mg_L": st1["DO_min_hybrid_mg_L"],
                "AWQ2_DO_min_model_c_4in1_mg_L": do_min_4in1_awq2,
                "AWQ2_DO_min_hybrid_mg_L": do_min_awq2,
                "AWQ3_DO_min_hybrid_mg_L": do_min_awq3,
                "AWQ2_COD_max_est_mg_L": cod_est_awq2,
                "AWQ3_COD_max_est_mg_L": cod_est_awq3,
                "AWQ2_H2S_toxic_fraction_pct": f_h2s_pct,
                "paddy_EC_max_uS_cm": ec_paddy_max,
                "diesel_fuel_needed_L_per_ha": diesel_liters_per_ha,
                "dolomite_lime_dose_kg_per_ha": dolomit_kg_ha,
                "feed_reduction_ratio_FRR_pct": frr_pct,
                "paddy_pump_max_window_hours": t_pump_max,
                "livestock_fan_speed_m_s": v_fan_ms,
            },
            "scenarios": scenarios_list,
        }

        json_root = self.root_output_dir / "EWS_REALTIME_ALERT_latest.json"
        with open(json_root, "w", encoding="utf-8") as f:
            json.dump(alert_payload, f, indent=2, ensure_ascii=False)
        if self.nowcast_output_dir.resolve() != self.root_output_dir.resolve():
            with open(
                self.nowcast_output_dir / "EWS_REALTIME_ALERT_latest.json", "w", encoding="utf-8"
            ) as f:
                json.dump(alert_payload, f, indent=2, ensure_ascii=False)

        return alert_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CIS Pekalongan 24h Tactical EWS Engine")
    parser.add_argument(
        "--use-awq-ml",
        action="store_true",
        help="Re-enable legacy AWQ ML nowcast fallback (disabled by default)",
    )
    parser.add_argument(
        "--realtime-only",
        action="store_true",
        help="Disable 24h weather forecast and evaluate strictly from real-time AWS/AWQ observations",
    )
    parser.add_argument(
        "--max-staleness-hours",
        type=float,
        default=DEFAULT_MAX_STALENESS_HOURS,
        help="Maximum observation age (hours) before flagging STALE_OFFLINE (default: 6.0)",
    )
    parser.add_argument(
        "--ref-time",
        type=str,
        default=None,
        help="Optional reference timestamp 'YYYY-MM-DD HH:MM:SS' for offline replay/testing",
    )
    args = parser.parse_args()

    ref_dt = datetime.strptime(args.ref_time, "%Y-%m-%d %H:%M:%S") if args.ref_time else None
    engine = RealtimeEWSEngine(
        use_awq_ml=args.use_awq_ml,
        use_weather_forecast=not args.realtime_only,
        max_obs_staleness_hours=args.max_staleness_hours,
    )
    res = engine.evaluate_all_scenarios(reference_time=ref_dt)
    print(
        f"[✓] EWS Evaluation Complete | Mode: {res['ews_mode']} | Overall Status: {res['overall_status']} "
        f"({res['overall_color_code']}) | Peak MHEWI: {res['watershed_mhewi']['max_score']} "
        f"({res['watershed_mhewi']['critical_station']})"
    )
