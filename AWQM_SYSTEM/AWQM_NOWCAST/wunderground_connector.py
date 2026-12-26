"""
wunderground_connector.py
-------------------------
Connector module bridging `forecast_wundermap` (Weather Underground 10-Day & 240-Hour Forecast
for IPEKAL5, IPEKAL6, IPEKAL7, IPEKAL8) with `AWQM_SYSTEM` (24-Hour Hourly Nowcasting & EWS).

Capabilities:
1. Maps ZCRA AWS stations to Weather Underground PWS IDs:
   - AWS1 <-> IPEKAL5 (Krapyak, Coastal East, +5m)
   - AWS2 <-> IPEKAL6 (Jeruksari, Coastal West, +3m)
   - AWS3 <-> IPEKAL7 (Jolotigo, Mid-Upstream, +236m / +776m)
   - AWS4 <-> IPEKAL8 (Simego, Upper-Watershed, +476m / +1563m)
2. Refreshes live 240-hour & 10-day forecasts via `fetch_wunderground_forecast.py` (with offline fallback).
3. Provides automated telemetry failover/imputation for `obs_raw_2/AWS1..4.csv` when ZCRA sensors lag.
4. Extracts future hourly weather covariates (t+1 .. t+24) and watershed superposition metrics
   (I_peak, R_tot, D_rain >= 4h tipping point, D_sun < 5h photosynthetic blackout, THI/DHL,
    L_multi, and Phi_multi = 1.65) based on `ANALYZE_CH_AWQ` empirical findings.
"""

import os
import sys
import time
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import pandas as pd

FILE_DIR = Path(__file__).resolve().parent
AWQM_ROOT = FILE_DIR.parent
CIS_ROOT = AWQM_ROOT.parent
WUNDERMAP_DIR = CIS_ROOT / "forecast_wundermap"
WEATHER_NOWCAST_DIR = CIS_ROOT / "Output" / "Weather_Nowcast"
WEATHER_FORECAST_DIR = CIS_ROOT / "Output" / "Weather_Forecast"

AWS_TO_WU_MAP: Dict[str, str] = {
    "AWS1": "IPEKAL5",  # Krapyak (Pesisir Timur)
    "AWS2": "IPEKAL6",  # Jeruksari (Pesisir Barat)
    "AWS3": "IPEKAL7",  # Jolotigo (Hulu Tengah)
    "AWS4": "IPEKAL8",  # Simego (Hulu Atas)
}

WU_TO_AWS_MAP: Dict[str, str] = {v: k for k, v in AWS_TO_WU_MAP.items()}

# Base kinematic transit time (hours) from ANALYZE_CH_AWQ Section V
STATION_BASE_LAG_HOURS: Dict[str, float] = {
    "IPEKAL8": 15.7,  # AWS4 Simego (+1563m, ~35 km)
    "IPEKAL7": 13.8,  # AWS3 Jolotigo (+776m, ~22 km)
    "IPEKAL6": 11.6,  # AWS2 Jeruksari (+3m, ~2 km)
    "IPEKAL5": 11.5,  # AWS1 Krapyak (+5m, ~4 km)
}

# Multi-site spatial weights from ANALYZE_CH_AWQ Section V.10
WATERSHED_WEIGHTS_WEST: Dict[str, float] = {
    "IPEKAL6": 0.35,  # AWS2
    "IPEKAL7": 0.30,  # AWS3
    "IPEKAL8": 0.20,  # AWS4
    "IPEKAL5": 0.15,  # AWS1
}

WATERSHED_WEIGHTS_EAST: Dict[str, float] = {
    "IPEKAL5": 0.35,  # AWS1
    "IPEKAL8": 0.25,  # AWS4
    "IPEKAL7": 0.25,  # AWS3
    "IPEKAL6": 0.15,  # AWS2
}


class WundergroundConnector:
    """
    Manages ingestion, failover imputation, and feature extraction from `forecast_wundermap`.
    """

    def __init__(self, wundermap_dir: Optional[Path] = None):
        self.wundermap_dir = Path(wundermap_dir) if wundermap_dir else WUNDERMAP_DIR
        self.nowcast_dir = Path(wundermap_dir) if wundermap_dir else WEATHER_NOWCAST_DIR
        self.forecast_dir = Path(wundermap_dir) if wundermap_dir else WEATHER_FORECAST_DIR
        self.hourly_csv = self.nowcast_dir / "hourly_forecast_all_stations.csv"
        self.daily_csv = self.forecast_dir / "daily_forecast_all_stations.csv"
        self.fetch_script = self.wundermap_dir / "fetch_wunderground_forecast.py"

    def refresh_forecast(self, force_live: bool = False, max_age_minutes: int = 60) -> bool:
        """
        Triggers `fetch_wunderground_forecast.py` if `force_live=True` or if the cached CSV
        is older than `max_age_minutes`. Gracefully falls back to existing local CSV on failure.
        """
        if not self.fetch_script.exists():
            return self.hourly_csv.exists()

        need_refresh = force_live or (not self.hourly_csv.exists())
        if not need_refresh and self.hourly_csv.exists():
            age_min = (time.time() - self.hourly_csv.stat().st_mtime) / 60.0
            if age_min > max_age_minutes:
                need_refresh = True

        if need_refresh:
            try:
                cmd = [
                    sys.executable,
                    str(self.fetch_script),
                    "--nowcast-dir",
                    str(self.nowcast_dir),
                    "--forecast-dir",
                    str(self.forecast_dir),
                ]
                res = subprocess.run(
                    cmd,
                    cwd=str(self.wundermap_dir),
                    capture_output=True,
                    text=True,
                    timeout=45,
                )
                if res.returncode == 0 and self.hourly_csv.exists():
                    return True
            except Exception:
                pass

        return self.hourly_csv.exists()

    def load_hourly_forecast(self) -> pd.DataFrame:
        """
        Loads `hourly_forecast_all_stations.csv` and parses timestamps into naive local `Waktu`
        aligned with AWQM_SYSTEM's WIB timestamps, plus mapped `aws_station` column.
        """
        if not self.hourly_csv.exists():
            return pd.DataFrame()

        try:
            df = pd.read_csv(self.hourly_csv)
            if df.empty:
                return pd.DataFrame()

            if "date" in df.columns and "time_24h" in df.columns:
                df["Waktu"] = pd.to_datetime(
                    df["date"].astype(str) + " " + df["time_24h"].astype(str),
                    errors="coerce",
                )
            elif "Valid_Time_Local" in df.columns:
                df["Waktu"] = pd.to_datetime(
                    df["Valid_Time_Local"].astype(str).str.slice(0, 19),
                    errors="coerce",
                )
            else:
                return pd.DataFrame()

            df = df.dropna(subset=["Waktu"]).copy()
            df["station_id"] = df["station_id"].astype(str).str.strip().str.upper()
            df["aws_station"] = df["station_id"].map(WU_TO_AWS_MAP)

            # Standardize numeric columns
            num_cols = [
                "Temp_C",
                "Feels_Like_C",
                "Precip_Chance_Pct",
                "Precip_Amount_mm",
                "QPF_Rain_mm",
                "Cloud_Cover_Pct",
                "Dew_Point_C",
                "Humidity_Pct",
                "Wind_Speed_kmh",
                "Wind_Direction_Deg",
                "Pressure_hPa",
                "UV_Index",
            ]
            for c in num_cols:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

            # Derive AWQM standard physical units:
            # 1. Rain intensity (mm/jam)
            if "QPF_Rain_mm" in df.columns and "Precip_Amount_mm" in df.columns:
                df["Curah Hujan (mm/jam)"] = np.maximum(df["QPF_Rain_mm"], df["Precip_Amount_mm"])
            elif "QPF_Rain_mm" in df.columns:
                df["Curah Hujan (mm/jam)"] = df["QPF_Rain_mm"]
            else:
                df["Curah Hujan (mm/jam)"] = 0.0

            # 2. Solar radiation proxy (W/m2) from UV_Index and Cloud_Cover_Pct
            uv = df["UV_Index"] if "UV_Index" in df.columns else 0.0
            cloud = df["Cloud_Cover_Pct"] if "Cloud_Cover_Pct" in df.columns else 50.0
            hour_val = df["Waktu"].dt.hour
            is_day = ((hour_val >= 6) & (hour_val <= 17)).astype(float)
            solar_from_uv = uv * 75.0 * (1.0 - 0.55 * (cloud / 100.0))
            solar_fallback = is_day * np.sin(np.pi * (hour_val - 6).clip(0, 12) / 12.0) * 650.0 * (1.0 - 0.75 * (cloud / 100.0))
            df["Radiasi Matahari (W/m2)"] = np.where(uv > 0, solar_from_uv, solar_fallback).clip(0.0, 1200.0)

            # 3. Wind speed in m/s (from km/h)
            df["Kecapatan Angin (m/s)"] = (df.get("Wind_Speed_kmh", 0.0) / 3.6).round(2)
            df["Kecepatan Angin (m/s)"] = df["Kecapatan Angin (m/s)"]
            df["Suhu Udara (C)"] = df.get("Temp_C", 28.0)
            df["Kelembapan (%)"] = df.get("Humidity_Pct", 75.0)
            df["Suhu Titik Embun (C)"] = df.get("Dew_Point_C", 24.0)
            df["Tekanan Udara (hPa)"] = df.get("Pressure_hPa", 1010.0)

            df.sort_values(["station_id", "Waktu"], inplace=True)
            df.reset_index(drop=True, inplace=True)
            return df
        except Exception:
            return pd.DataFrame()

    def impute_missing_aws_observations(self, obs_raw_2_dir: str) -> Dict[str, int]:
        """
        Ensures `AWS1.csv` .. `AWS4.csv` in `obs_raw_2` exist and have complete hourly coverage
        by backfilling missing/NaN rows from `forecast_wundermap` when ZCRA telemetry lags.
        """
        df_wu = self.load_hourly_forecast()
        imputed_counts: Dict[str, int] = {}
        if df_wu.empty:
            return imputed_counts

        os.makedirs(obs_raw_2_dir, exist_ok=True)
        target_cols = [
            "Time",
            "Curah Hujan (mm/jam)",
            "Suhu Udara (C)",
            "Kelembapan (%)",
            "Radiasi Matahari (W/m2)",
            "Suhu Titik Embun (C)",
            "Tekanan Udara (hPa)",
            "Kecapatan Angin (m/s)",
            "Suhu Udara Minimum (C)",
            "Suhu Udara Maksimum (C)",
            "Kelembapan Minimum (%)",
            "Kelembapan Maksimum (%)",
            "Kecapatan Angin Minimum (m/s)",
            "Kecapatan Angin Maksimum (m/s)",
        ]

        for aws_id, wu_id in AWS_TO_WU_MAP.items():
            aws_path = os.path.join(obs_raw_2_dir, f"{aws_id}.csv")
            sub_wu = df_wu[df_wu["station_id"] == wu_id].copy()
            if sub_wu.empty:
                continue

            sub_wu["Time"] = sub_wu["Waktu"]
            sub_wu["Suhu Udara Minimum (C)"] = sub_wu["Suhu Udara (C)"] - 0.5
            sub_wu["Suhu Udara Maksimum (C)"] = sub_wu["Suhu Udara (C)"] + 0.5
            sub_wu["Kelembapan Minimum (%)"] = (sub_wu["Kelembapan (%)"] - 2.0).clip(0.0, 100.0)
            sub_wu["Kelembapan Maksimum (%)"] = (sub_wu["Kelembapan (%)"] + 2.0).clip(0.0, 100.0)
            sub_wu["Kecapatan Angin Minimum (m/s)"] = (sub_wu["Kecapatan Angin (m/s)"] * 0.5).round(2)
            sub_wu["Kecapatan Angin Maksimum (m/s)"] = (sub_wu["Kecapatan Angin (m/s)"] * 1.4).round(2)

            if not os.path.exists(aws_path):
                out_df = sub_wu[target_cols].head(25).copy()
                out_df.to_csv(aws_path, index=False)
                imputed_counts[aws_id] = len(out_df)
            else:
                try:
                    df_obs = pd.read_csv(aws_path)
                    df_obs["Time"] = pd.to_datetime(df_obs["Time"], errors="coerce")
                    n_na_before = int(df_obs.isna().sum().sum())
                    merged = pd.merge(
                        df_obs,
                        sub_wu[target_cols],
                        on="Time",
                        how="left",
                        suffixes=("", "_wu"),
                    )
                    for col in target_cols:
                        if col != "Time" and f"{col}_wu" in merged.columns:
                            merged[col] = merged[col].fillna(merged[f"{col}_wu"])

                    # Fallback diurnal hour-of-day matching if observation timestamps differ from live forecast window
                    if merged[[c for c in target_cols if c != "Time"]].isna().any().any():
                        merged["_hour"] = merged["Time"].dt.hour
                        sub_wu_24 = sub_wu.head(24).copy()
                        sub_wu_24["_hour"] = sub_wu_24["Time"].dt.hour
                        sub_wu_24 = sub_wu_24.drop_duplicates(subset=["_hour"])
                        merged = pd.merge(
                            merged,
                            sub_wu_24[["_hour"] + [c for c in target_cols if c != "Time"]],
                            on="_hour",
                            how="left",
                            suffixes=("", "_diurnal"),
                        )
                        for col in target_cols:
                            if col != "Time" and f"{col}_diurnal" in merged.columns:
                                merged[col] = merged[col].fillna(merged[f"{col}_diurnal"])

                    clean_df = merged[target_cols].copy()
                    n_na_after = int(clean_df.isna().sum().sum())
                    if n_na_before > n_na_after:
                        clean_df.to_csv(aws_path, index=False)
                        imputed_counts[aws_id] = n_na_before - n_na_after
                except Exception:
                    pass

        return imputed_counts

    @staticmethod
    def _max_consecutive_hours(series: pd.Series, threshold: float = 1.0) -> int:
        """Calculates maximum consecutive hours where series >= threshold."""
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

    def get_watershed_forecast_intelligence(
        self,
        reference_time: Optional[pd.Timestamp] = None,
        horizon_hours: int = 24,
        obs_raw_2_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Combines recent AWS observations (if available) and `forecast_wundermap` 24-hour/240-hour
        hourly projections across all 4 watershed stations (IPEKAL5..8 / AWS1..4).

        Returns a structured dictionary containing per-station metrics and watershed-wide
        multi-site superposition parameters (L_multi_west, L_multi_east, Phi_multi, T_EWS windows).
        """
        df_wu = self.load_hourly_forecast()
        station_metrics: Dict[str, Dict[str, Any]] = {}

        for aws_id, wu_id in AWS_TO_WU_MAP.items():
            sub_wu = df_wu[df_wu["station_id"] == wu_id].copy() if not df_wu.empty else pd.DataFrame()

            # Filter window of horizon_hours from reference_time (or first horizon_hours rows if ref time lies outside)
            if not sub_wu.empty:
                if reference_time is not None:
                    ref_ts = pd.to_datetime(reference_time)
                    window_df = sub_wu[
                        (sub_wu["Waktu"] >= ref_ts)
                        & (sub_wu["Waktu"] <= ref_ts + pd.Timedelta(hours=horizon_hours))
                    ].copy()
                    if window_df.empty:
                        window_df = sub_wu.head(horizon_hours).copy()
                else:
                    window_df = sub_wu.head(horizon_hours).copy()
            else:
                window_df = pd.DataFrame()

            # Also check obs_raw_2 for recent observed rain in the last 6 hours
            obs_i_peak = 0.0
            obs_r_tot_6h = 0.0
            obs_d_rain = 0
            if obs_raw_2_dir:
                obs_f = os.path.join(obs_raw_2_dir, f"{aws_id}.csv")
                if os.path.exists(obs_f):
                    try:
                        df_o = pd.read_csv(obs_f)
                        if "Curah Hujan (mm/jam)" in df_o.columns:
                            r_ser = pd.to_numeric(df_o["Curah Hujan (mm/jam)"], errors="coerce").fillna(0.0)
                            obs_i_peak = float(r_ser.tail(12).max()) if not r_ser.empty else 0.0
                            obs_r_tot_6h = float(r_ser.tail(12).sum()) if not r_ser.empty else 0.0
                            obs_d_rain = self._max_consecutive_hours(r_ser.tail(12), threshold=1.0)
                    except Exception:
                        pass

            if not window_df.empty:
                rain_s = window_df["Curah Hujan (mm/jam)"].fillna(0.0)
                temp_s = window_df["Suhu Udara (C)"].fillna(28.0)
                rh_s = window_df["Kelembapan (%)"].fillna(75.0)
                rad_s = window_df["Radiasi Matahari (W/m2)"].fillna(0.0)
                pop_s = window_df.get("Precip_Chance_Pct", pd.Series(0.0, index=window_df.index)).fillna(0.0)

                fc_i_peak = float(rain_s.max())
                fc_r_tot = float(rain_s.sum())
                fc_d_rain = self._max_consecutive_hours(rain_s, threshold=1.0)

                # Peak hour offset (1..horizon_hours)
                if fc_i_peak >= 1.0:
                    peak_idx = int(rain_s.values.argmax())
                    peak_hour_offset = peak_idx + 1
                    peak_timestamp = str(window_df["Waktu"].iloc[peak_idx])
                else:
                    peak_hour_offset = 0
                    peak_timestamp = None

                # Sunshine hours (daylight with radiation > 120 W/m2 or cloud cover < 75%)
                day_mask = (window_df["Waktu"].dt.hour >= 6) & (window_df["Waktu"].dt.hour <= 17)
                d_sun_hours = float(((rad_s > 120.0) & day_mask).sum())

                # THI (Temperature-Humidity Index) for livestock (Section V Scenario 8)
                thi_s = 0.8 * temp_s + (rh_s / 100.0) * (temp_s - 14.4) + 46.4
                thi_max = float(thi_s.max())
                thi_mean = float(thi_s.mean())
                thi_hours_ge80 = int((thi_s >= 80.0).sum())
                dhl_24h = float(np.maximum(0.0, thi_s - 79.0).sum())
            else:
                fc_i_peak = 0.0
                fc_r_tot = 0.0
                fc_d_rain = 0
                peak_hour_offset = 0
                peak_timestamp = None
                d_sun_hours = 6.0
                thi_max = 78.0
                thi_mean = 75.0
                thi_hours_ge80 = 0
                dhl_24h = 0.0
                pop_s = pd.Series([0.0])

            # Combine observed recent storm and forecasted 24h storm
            eff_i_peak = max(obs_i_peak, fc_i_peak)
            eff_r_tot = max(obs_r_tot_6h, fc_r_tot)
            eff_d_rain = max(obs_d_rain, fc_d_rain)

            # Single-station pollutant load index L_k = 0.045 * I_peak + 0.015 * R_tot
            load_index_k = 0.045 * eff_i_peak + 0.015 * eff_r_tot

            # Kinematic EWS arrival time T_EWS = T_base - 0.26 * sqrt(I_peak) - 2.0
            t_base = STATION_BASE_LAG_HOURS[wu_id]
            t_ews_hours = max(2.0, round(t_base - 0.26 * np.sqrt(max(0.0, eff_i_peak)) - 2.0, 2))

            station_metrics[wu_id] = {
                "aws_id": aws_id,
                "wu_id": wu_id,
                "I_peak_mm_h": round(eff_i_peak, 2),
                "I_peak_forecast_mm_h": round(fc_i_peak, 2),
                "I_peak_observed_mm_h": round(obs_i_peak, 2),
                "R_tot_24h_mm": round(eff_r_tot, 2),
                "R_tot_forecast_mm": round(fc_r_tot, 2),
                "D_rain_hours": int(eff_d_rain),
                "D_sun_hours": round(d_sun_hours, 1),
                "photosynthetic_blackout": bool(d_sun_hours < 5.0),
                "max_precip_chance_pct": float(pop_s.max()) if len(pop_s) > 0 else 0.0,
                "peak_rain_hour_offset": int(peak_hour_offset),
                "peak_rain_timestamp": peak_timestamp,
                "load_index_L": round(load_index_k, 4),
                "T_base_hours": t_base,
                "T_EWS_arrival_hours": t_ews_hours,
                "THI_max": round(thi_max, 2),
                "THI_mean": round(thi_mean, 2),
                "THI_hours_ge80": thi_hours_ge80,
                "DHL_24h": round(dhl_24h, 2),
                "is_rain_active": bool(eff_i_peak >= 2.0 or eff_r_tot >= 10.0),
            }

        # Multi-site superposition analysis (Section V.10 of ANALYZE_CH_AWQ)
        active_sites = [
            wu_id for wu_id, m in station_metrics.items() if m["is_rain_active"]
        ]
        n_site = len(active_sites)
        upstream_active = any(s in active_sites for s in ["IPEKAL7", "IPEKAL8"])
        coastal_active = any(s in active_sites for s in ["IPEKAL5", "IPEKAL6"])

        if n_site == 0:
            phi_multi = 0.0
        elif (upstream_active and coastal_active) or n_site >= 3:
            phi_multi = 1.65  # Two-Stage Knockdown (Bimodal Superposition)
        elif n_site == 2:
            phi_multi = 1.00  # Single-Zone Dual Station
        else:
            phi_multi = 0.75  # Single Isolated Site (diluted by 3 dry sub-basins)

        l_multi_west = sum(
            WATERSHED_WEIGHTS_WEST[wu_id] * station_metrics[wu_id]["load_index_L"]
            for wu_id in WATERSHED_WEIGHTS_WEST
            if wu_id in station_metrics
        )
        l_multi_east = sum(
            WATERSHED_WEIGHTS_EAST[wu_id] * station_metrics[wu_id]["load_index_L"]
            for wu_id in WATERSHED_WEIGHTS_EAST
            if wu_id in station_metrics
        )

        max_d_rain_watershed = max(
            (m["D_rain_hours"] for m in station_metrics.values()), default=0
        )
        min_d_sun_watershed = min(
            (m["D_sun_hours"] for m in station_metrics.values()), default=6.0
        )

        # Dual lead-time window if both coastal and upstream are active
        t_ews_wave1_coastal = min(
            (
                station_metrics[s]["T_EWS_arrival_hours"]
                for s in ["IPEKAL5", "IPEKAL6"]
                if s in station_metrics and station_metrics[s]["is_rain_active"]
            ),
            default=None,
        )
        t_ews_wave2_upstream = min(
            (
                station_metrics[s]["T_EWS_arrival_hours"]
                for s in ["IPEKAL7", "IPEKAL8"]
                if s in station_metrics and station_metrics[s]["is_rain_active"]
            ),
            default=None,
        )

        return {
            "stations": station_metrics,
            "superposition": {
                "n_active_sites": n_site,
                "active_station_ids": active_sites,
                "upstream_active": upstream_active,
                "coastal_active": coastal_active,
                "bimodal_superposition": bool(upstream_active and coastal_active),
                "Phi_multi": phi_multi,
                "L_multi_west_AWQ1_AWQ2": round(l_multi_west, 4),
                "L_multi_east_AWQ3": round(l_multi_east, 4),
                "effective_shock_west": round(phi_multi * l_multi_west, 4),
                "effective_shock_east": round(phi_multi * l_multi_east, 4),
                "max_D_rain_hours": max_d_rain_watershed,
                "rain_duration_penalty_DO": round(0.45 * max(0, max_d_rain_watershed - 3), 3),
                "min_D_sun_hours": min_d_sun_watershed,
                "photosynthetic_blackout": bool(min_d_sun_watershed < 5.0),
                "T_EWS_wave1_coastal_h": t_ews_wave1_coastal,
                "T_EWS_wave2_upstream_h": t_ews_wave2_upstream,
            },
        }
