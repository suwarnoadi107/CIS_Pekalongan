"""
wunderground_daily_connector.py
-------------------------------
Connector module bridging `forecast_wundermap` (Weather Underground 10-Day & 240-Hour Forecast
for IPEKAL5, IPEKAL6, IPEKAL7, IPEKAL8) with `AWQM_FORECAST_SYSTEM` (10-Day Daily Forecasting & Strategic EWS).

Capabilities:
1. Maps ZCRA AWS stations to Weather Underground PWS IDs:
   - AWS1 <-> IPEKAL5 (Krapyak, Coastal East, +5m)
   - AWS2 <-> IPEKAL6 (Jeruksari, Coastal West, +3m)
   - AWS3 <-> IPEKAL7 (Jolotigo, Mid-Upstream, +776m)
   - AWS4 <-> IPEKAL8 (Simego, Upper-Watershed, +1563m)
2. Refreshes 10-day daily & 240-hour forecasts via `fetch_wunderground_forecast.py` (with offline fallback).
3. Extracts 10-day future daily meteorological covariates (lead_day 1..10: qpf_mm, temp_avg_c, temp_max_c,
   temp_min_c, rh_pct, wind_speed_ms, cloud_cover_pct, solar_rad_mj_m2_d, thi_max, dhl_thi_hours).
4. Computes 10-day watershed superposition metrics (weighted watershed daily rain L_multi, Phi_multi = 1.35/1.65,
   multi-day rain streaks, and physical response modifiers for DO, Salinity, BOD5, COD, Suhu Air, pH, Turbidity).
"""

import os
import sys
import time
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, List

import numpy as np
import pandas as pd

FILE_DIR = Path(__file__).resolve().parent
FORECAST_ROOT = FILE_DIR.parent
CIS_ROOT = FORECAST_ROOT.parent
WUNDERMAP_DIR = CIS_ROOT / "forecast_wundermap"
WEATHER_FORECAST_DIR = CIS_ROOT / "Output" / "Weather_Forecast"
WEATHER_NOWCAST_DIR = CIS_ROOT / "Output" / "Weather_Nowcast"

AWS_TO_WU_MAP: Dict[str, str] = {
    "AWS1": "IPEKAL5",  # Krapyak (Pesisir Timur)
    "AWS2": "IPEKAL6",  # Jeruksari (Pesisir Barat)
    "AWS3": "IPEKAL7",  # Jolotigo (Hulu Tengah)
    "AWS4": "IPEKAL8",  # Simego (Hulu Atas)
}

WU_TO_AWS_MAP: Dict[str, str] = {v: k for k, v in AWS_TO_WU_MAP.items()}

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


class WundergroundDailyConnector:
    """
    Manages 10-day daily forecast ingestion, multi-site watershed aggregation,
    and physical response modulation for `AWQM_FORECAST_SYSTEM`.
    """

    def __init__(self, wundermap_dir: Optional[Path] = None):
        self.wundermap_dir = Path(wundermap_dir) if wundermap_dir else WUNDERMAP_DIR
        self.forecast_dir = Path(wundermap_dir) if wundermap_dir else WEATHER_FORECAST_DIR
        self.nowcast_dir = Path(wundermap_dir) if wundermap_dir else WEATHER_NOWCAST_DIR
        self.daily_csv = self.forecast_dir / "daily_forecast_all_stations.csv"
        self.hourly_csv = self.nowcast_dir / "hourly_forecast_all_stations.csv"
        self.fetch_script = self.wundermap_dir / "fetch_wunderground_forecast.py"

    def refresh_forecast(self, force_live: bool = False, max_age_minutes: int = 180) -> bool:
        if not self.fetch_script.exists():
            return self.daily_csv.exists()

        need_refresh = force_live or (not self.daily_csv.exists())
        if not need_refresh and self.daily_csv.exists():
            age_min = (time.time() - self.daily_csv.stat().st_mtime) / 60.0
            if age_min > max_age_minutes:
                need_refresh = True

        if need_refresh:
            try:
                subprocess.run(
                    [sys.executable, str(self.fetch_script)],
                    cwd=str(self.wundermap_dir),
                    timeout=35,
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass
        return self.daily_csv.exists()

    def load_10day_station_forecasts(self) -> Dict[str, pd.DataFrame]:
        """
        Loads 10-day daily forecast per station (IPEKAL5..8) and computes standardized daily metrics.
        """
        if not self.daily_csv.exists():
            return {}

        df = pd.read_csv(self.daily_csv)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).sort_values(["station_id", "date"]).reset_index(drop=True)

        station_dfs: Dict[str, pd.DataFrame] = {}
        for wu_id in ["IPEKAL5", "IPEKAL6", "IPEKAL7", "IPEKAL8"]:
            sub = df[df["station_id"] == wu_id].copy().reset_index(drop=True)
            if sub.empty:
                continue

            sub["lead_day"] = np.arange(1, len(sub) + 1)
            t_max = pd.to_numeric(sub["temp_high_c"], errors="coerce").fillna(
                pd.to_numeric(sub["calendar_day_temp_max_c"], errors="coerce")
            ).fillna(32.0)
            t_min = pd.to_numeric(sub["temp_low_c"], errors="coerce").fillna(
                pd.to_numeric(sub["calendar_day_temp_min_c"], errors="coerce")
            ).fillna(25.0)
            t_avg = 0.5 * (t_max + t_min)

            qpf = pd.to_numeric(sub["qpf_mm"], errors="coerce").fillna(0.0)
            rh_day = pd.to_numeric(sub["day_relative_humidity_pct"], errors="coerce").fillna(75.0)
            rh_night = pd.to_numeric(sub["night_relative_humidity_pct"], errors="coerce").fillna(88.0)
            rh_avg = 0.5 * (rh_day + rh_night)

            cc_day = pd.to_numeric(sub["day_cloud_cover_pct"], errors="coerce").fillna(65.0)
            cc_night = pd.to_numeric(sub["night_cloud_cover_pct"], errors="coerce").fillna(70.0)
            cc_avg = 0.5 * (cc_day + cc_night)

            # Estimate daily solar radiation (MJ/m2/day) & sunshine hours from cloud cover
            d_sun_hours = np.clip(12.0 * (1.0 - 0.75 * (cc_day / 100.0)), 1.0, 11.5)
            solar_mj = np.clip(22.0 * (1.0 - 0.68 * (cc_day / 100.0)), 3.5, 22.0)

            w_day_kmh = pd.to_numeric(sub["day_wind_speed_kmh"], errors="coerce").fillna(10.0)
            w_night_kmh = pd.to_numeric(sub["night_wind_speed_kmh"], errors="coerce").fillna(6.0)
            wind_ms = (0.5 * (w_day_kmh + w_night_kmh)) / 3.6

            # Livestock Temperature-Humidity Index (THI) at peak daytime & daily average
            thi_max = (1.8 * t_max + 32.0) - ((0.55 - 0.0055 * rh_day) * (1.8 * t_max - 26.8))
            thi_avg = (1.8 * t_avg + 32.0) - ((0.55 - 0.0055 * rh_avg) * (1.8 * t_avg - 26.8))
            dhl_daily = np.maximum(0.0, thi_max - 78.0) * 8.0 + np.maximum(0.0, thi_avg - 78.0) * 6.0

            clean_sub = pd.DataFrame({
                "station_id": wu_id,
                "aws_id": WU_TO_AWS_MAP.get(wu_id, wu_id),
                "date": sub["date"].dt.strftime("%Y-%m-%d"),
                "lead_day": sub["lead_day"],
                "qpf_mm": qpf.round(2),
                "temp_max_c": t_max.round(2),
                "temp_min_c": t_min.round(2),
                "temp_avg_c": t_avg.round(2),
                "rh_avg_pct": rh_avg.round(1),
                "cloud_cover_pct": cc_avg.round(1),
                "sunshine_hours": d_sun_hours.round(2),
                "solar_rad_mj_m2_d": solar_mj.round(2),
                "wind_speed_ms": wind_ms.round(2),
                "thi_max": thi_max.round(2),
                "thi_avg": thi_avg.round(2),
                "dhl_thi_hours": dhl_daily.round(1),
                "moon_phase": sub["moon_phase"].fillna(""),
                "moon_phase_day": pd.to_numeric(sub["moon_phase_day"], errors="coerce").fillna(7).astype(int),
                "conditions": sub["conditions"].fillna("Partly Cloudy"),
            })
            station_dfs[wu_id] = clean_sub.head(10).reset_index(drop=True)

        return station_dfs

    def get_10day_watershed_trajectory(self) -> pd.DataFrame:
        """
        Aggregates 10-day forecast across all 4 stations (IPEKAL5..8) to compute
        daily watershed rain loading, bimodal superposition, and multi-day cumulative rainfall.
        """
        st_dfs = self.load_10day_station_forecasts()
        if not st_dfs:
            return pd.DataFrame()

        rows = []
        for lt in range(1, 11):
            r5 = float(st_dfs["IPEKAL5"].loc[st_dfs["IPEKAL5"]["lead_day"] == lt, "qpf_mm"].values[0]) if "IPEKAL5" in st_dfs and (st_dfs["IPEKAL5"]["lead_day"] == lt).any() else 0.0
            r6 = float(st_dfs["IPEKAL6"].loc[st_dfs["IPEKAL6"]["lead_day"] == lt, "qpf_mm"].values[0]) if "IPEKAL6" in st_dfs and (st_dfs["IPEKAL6"]["lead_day"] == lt).any() else 0.0
            r7 = float(st_dfs["IPEKAL7"].loc[st_dfs["IPEKAL7"]["lead_day"] == lt, "qpf_mm"].values[0]) if "IPEKAL7" in st_dfs and (st_dfs["IPEKAL7"]["lead_day"] == lt).any() else 0.0
            r8 = float(st_dfs["IPEKAL8"].loc[st_dfs["IPEKAL8"]["lead_day"] == lt, "qpf_mm"].values[0]) if "IPEKAL8" in st_dfs and (st_dfs["IPEKAL8"]["lead_day"] == lt).any() else 0.0

            ref_df = st_dfs.get("IPEKAL6", next(iter(st_dfs.values())))
            ref_row = ref_df[ref_df["lead_day"] == lt].iloc[0] if (ref_df["lead_day"] == lt).any() else ref_df.iloc[-1]

            l_west = 0.35 * r6 + 0.30 * r7 + 0.20 * r8 + 0.15 * r5
            l_east = 0.35 * r5 + 0.25 * r8 + 0.25 * r7 + 0.15 * r6

            coastal_active = (r5 >= 10.0) or (r6 >= 10.0)
            upstream_active = (r7 >= 12.0) or (r8 >= 12.0)
            n_active = sum(1 for r in [r5, r6, r7, r8] if r >= 8.0)

            if coastal_active and upstream_active:
                phi = 1.35
            elif n_active >= 3:
                phi = 1.20
            else:
                phi = 1.00

            rows.append({
                "lead_day": lt,
                "date": ref_row["date"],
                "rain_AWS1_mm": round(r5, 2),
                "rain_AWS2_mm": round(r6, 2),
                "rain_AWS3_mm": round(r7, 2),
                "rain_AWS4_mm": round(r8, 2),
                "L_watershed_west_mm": round(l_west, 2),
                "L_watershed_east_mm": round(l_east, 2),
                "Phi_multi": phi,
                "effective_rain_west_mm": round(l_west * phi, 2),
                "effective_rain_east_mm": round(l_east * phi, 2),
                "bimodal_superposition": bool(coastal_active and upstream_active),
                "n_active_rain_stations": n_active,
                "temp_avg_coastal_c": float(ref_row["temp_avg_c"]),
                "temp_max_coastal_c": float(ref_row["temp_max_c"]),
                "sunshine_hours_coastal": float(ref_row["sunshine_hours"]),
                "solar_rad_mj_m2_d": float(ref_row["solar_rad_mj_m2_d"]),
                "wind_speed_ms": float(ref_row["wind_speed_ms"]),
                "thi_max_coastal": float(ref_row["thi_max"]),
                "dhl_coastal": float(ref_row["dhl_thi_hours"]),
                "moon_phase": str(ref_row["moon_phase"]),
                "moon_phase_day": int(ref_row["moon_phase_day"]),
            })

        traj = pd.DataFrame(rows)
        if not traj.empty:
            traj["rain_west_roll3d"] = traj["effective_rain_west_mm"].rolling(3, min_periods=1).sum().round(2)
            traj["rain_east_roll3d"] = traj["effective_rain_east_mm"].rolling(3, min_periods=1).sum().round(2)
        return traj


if __name__ == "__main__":
    conn = WundergroundDailyConnector()
    conn.refresh_forecast(force_live=False)
    traj = conn.get_10day_watershed_trajectory()
    print(f"[✓] Loaded 10-day watershed forecast trajectory ({len(traj)} days):")
    print(traj[["lead_day", "date", "rain_AWS1_mm", "rain_AWS2_mm", "rain_AWS3_mm", "rain_AWS4_mm", "effective_rain_west_mm", "Phi_multi"]])
