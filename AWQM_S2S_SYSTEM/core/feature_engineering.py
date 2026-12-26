"""
feature_engineering.py
----------------------
Builds the unified Exogenous Climate + Astronomical Tide + Seasonality feature
matrix shared identically between historical training (AWS + Tidal Harmonics)
and 34-day operational S2S inference (Calibrated S2S + Tidal Harmonics).

Strictly excludes short-term target autoregressive lags (y_{t-1}..y_{t-10}) so
Lead Day 11-34 projections have zero recursive error drift.
"""

from typing import List, Optional
import numpy as np
import pandas as pd

from config_s2s import STATION_CONFIG
from core.tidal_harmonics import TidalHarmonicModel


class ExogenousFeatureBuilder:
    def __init__(self, station: str, tidal_model: Optional[TidalHarmonicModel] = None):
        self.station = station
        self.cfg = STATION_CONFIG[station]
        self.local_loc = self.cfg["s2s_loc"]
        self.side = self.cfg["watershed_side"]  # "west" or "east"
        self.tidal_model = tidal_model

    def build_features(
        self,
        climate_df: pd.DataFrame,
        date_col: str = "Waktu",
        history_context_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Generates exogenous features for every row in `climate_df`.
        If `history_context_df` (most recent 14 days of AWS history) is provided
        during operational inference, it is prepended before computing 3d/7d/14d
        rolling watershed accumulations and then sliced back to `climate_df` rows.
        """
        df = climate_df.copy()
        df["_target_row"] = True
        df["_dt"] = pd.to_datetime(df[date_col]).dt.floor("D")

        if history_context_df is not None and not history_context_df.empty:
            ctx = history_context_df.copy()
            ctx_dcol = "Waktu" if "Waktu" in ctx.columns else date_col
            ctx["_dt"] = pd.to_datetime(ctx[ctx_dcol]).dt.floor("D")
            min_target_dt = df["_dt"].min()
            # Keep up to 14 days immediately preceding forecast start (if contiguous within 21d)
            ctx = ctx[(ctx["_dt"] < min_target_dt) & (ctx["_dt"] >= min_target_dt - pd.Timedelta(days=21))]
            if not ctx.empty:
                ctx = ctx.sort_values("_dt").tail(14).copy()
                ctx["_target_row"] = False
                common_cols = sorted(set(df.columns).union(set(ctx.columns)))
                work = pd.concat([ctx.reindex(columns=common_cols), df.reindex(columns=common_cols)], ignore_index=True)
            else:
                work = df.copy()
        else:
            work = df.copy()

        work = work.sort_values("_dt").reset_index(drop=True)
        feat = pd.DataFrame(index=work.index)
        feat["Valid_Date"] = work["_dt"]
        feat["_target_row"] = work["_target_row"].astype(bool)

        # 1. Cyclical seasonality (1st & 2nd harmonic of Day-of-Year)
        doy = work["_dt"].dt.dayofyear.to_numpy(dtype=float)
        feat["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
        feat["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)
        feat["sin_2doy"] = np.sin(4.0 * np.pi * doy / 365.25)
        feat["cos_2doy"] = np.cos(4.0 * np.pi * doy / 365.25)

        # 2. Astronomical tidal harmonics (deterministic out to 34+ days)
        if self.tidal_model is not None:
            tide_df = self.tidal_model.predict(work["_dt"])
            for c in tide_df.columns:
                feat[c] = tide_df[c].to_numpy(dtype=float)
        else:
            tm = TidalHarmonicModel(self.station)
            tide_df = tm.predict(work["_dt"])
            for c in tide_df.columns:
                feat[c] = tide_df[c].to_numpy(dtype=float)

        # 3. Local station meteorology
        loc = self.local_loc
        def _col(name: str, default: float) -> pd.Series:
            if name in work.columns:
                return pd.to_numeric(work[name], errors="coerce").ffill().bfill().fillna(default)
            return pd.Series(default, index=work.index, dtype=float)

        tavg = _col(f"{loc}_Tavg", 28.0)
        tmin = _col(f"{loc}_Tmin", 24.0)
        tmax = _col(f"{loc}_Tmax", 32.0)
        d2m = _col(f"{loc}_D2M", 23.5)
        rh = _col(f"{loc}_RH", 80.0).clip(20.0, 100.0)
        ssrd = _col(f"{loc}_SSRD", 14.0).clip(0.0, 35.0)
        wind = _col(f"{loc}_Wind", 0.5).clip(0.0, 25.0)
        local_rain = _col(f"{loc}_Precip", 0.0).clip(lower=0.0)

        feat["local_Tavg"] = tavg
        feat["local_Tmin"] = tmin
        feat["local_Tmax"] = tmax
        feat["local_D2M"] = d2m
        feat["local_RH"] = rh
        feat["local_SSRD"] = ssrd
        feat["local_Wind"] = wind
        feat["local_Precip"] = local_rain
        feat["diurnal_temp_range"] = (tmax - tmin).clip(lower=0.0)

        # Vapor pressure deficit (kPa) & thermal/kinetic proxies
        es = 0.6108 * np.exp((17.27 * tavg) / (tavg + 237.3))
        ea = es * (rh / 100.0)
        feat["vpd_kpa"] = (es - ea).clip(lower=0.0)
        feat["thi_coastal"] = _col("thi_coastal", 78.0)
        feat["arrhenius_air_factor"] = 1.047 ** (tavg.clip(15.0, 40.0) - 20.0)

        # Theoretical DO saturation proxy driven purely by air temp (exogenous)
        tc = tavg.clip(15.0, 40.0)
        ts = np.log((298.15 - tc) / (273.15 + tc))
        feat["do_sat_fresh_proxy"] = np.exp(
            2.00907 + 3.22014 * ts + 4.05010 * (ts ** 2) + 4.94457 * (ts ** 3)
            - 0.256847 * (ts ** 4) + 3.88767 * (ts ** 5)
        )

        # 4. Watershed hydrological loading (side-specific West vs East)
        eff_col = "effective_rain_west_mm" if self.side == "west" else "effective_rain_east_mm"
        l_col = "L_watershed_west_mm" if self.side == "west" else "L_watershed_east_mm"
        eff_rain = _col(eff_col, 0.0).clip(lower=0.0)
        l_rain = _col(l_col, 0.0).clip(lower=0.0)
        up_rain = _col("upstream_rain_mm", 0.0).clip(lower=0.0)
        phi = _col("Phi_multi", 1.0)

        feat["watershed_rain_mm"] = l_rain
        feat["effective_rain_mm"] = eff_rain
        feat["upstream_rain_mm"] = up_rain
        feat["Phi_multi"] = phi

        # Multi-day hydrological memory (3d, 7d, 14d accumulations & means)
        feat["eff_rain_sum3d"] = eff_rain.rolling(3, min_periods=1).sum()
        feat["eff_rain_sum7d"] = eff_rain.rolling(7, min_periods=1).sum()
        feat["eff_rain_sum14d"] = eff_rain.rolling(14, min_periods=1).sum()
        feat["eff_rain_max7d"] = eff_rain.rolling(7, min_periods=1).max()
        feat["upstream_rain_sum3d"] = up_rain.rolling(3, min_periods=1).sum()
        feat["upstream_rain_sum7d"] = up_rain.rolling(7, min_periods=1).sum()
        feat["upstream_rain_sum14d"] = up_rain.rolling(14, min_periods=1).sum()

        feat["local_Tavg_mean7d"] = tavg.rolling(7, min_periods=1).mean()
        feat["local_Tavg_mean14d"] = tavg.rolling(14, min_periods=1).mean()
        feat["local_SSRD_mean7d"] = ssrd.rolling(7, min_periods=1).mean()
        feat["local_RH_mean7d"] = rh.rolling(7, min_periods=1).mean()
        feat["local_Wind_mean7d"] = wind.rolling(7, min_periods=1).mean()
        feat["wind_mixing_proxy"] = (wind ** 2).rolling(3, min_periods=1).mean()

        # Dry spell & first-flush index (critical for COD/BOD/pH/DO shock)
        is_dry = (eff_rain < 1.0).astype(int)
        dry_groups = (~is_dry.astype(bool)).cumsum()
        dry_days = is_dry.groupby(dry_groups).cumsum().shift(1).fillna(0.0).clip(0.0, 30.0)
        feat["consecutive_dry_days"] = dry_days
        feat["first_flush_index"] = eff_rain * dry_days

        # Consecutive wet days (critical for alkalinity/pH crash)
        is_wet = (eff_rain >= 5.0).astype(int)
        wet_groups = (~is_wet.astype(bool)).cumsum()
        feat["rain_streak_days"] = is_wet.groupby(wet_groups).cumsum().clip(0.0, 20.0)

        # Hydrological-tidal interaction (estuarine dilution vs marine intrusion)
        feat["dilution_tide_interaction"] = np.log1p(feat["eff_rain_sum7d"]) * (1.0 - 0.3 * feat["spring_tide_idx"])
        feat["intrusion_dry_tide_proxy"] = feat["consecutive_dry_days"] * np.maximum(0.0, feat["spring_tide_idx"])

        # Heavy rainfall probability covariates (from S2S BMKG classes or binary obs proxy)
        feat["prob_rain_ge10"] = _col("watershed_west_prob_ge10", 0.0).clip(0.0, 1.0)
        feat["prob_rain_ge20"] = _col("watershed_west_prob_ge20", 0.0).clip(0.0, 1.0)
        feat["prob_rain_ge50"] = _col("watershed_west_prob_ge50", 0.0).clip(0.0, 1.0)
        feat["prob_rain_ge20_mean7d"] = feat["prob_rain_ge20"].rolling(7, min_periods=1).mean()

        # Slice back only target rows
        result = feat[feat["_target_row"]].drop(columns=["_target_row"]).reset_index(drop=True)
        return result

    @staticmethod
    def get_feature_columns(df: pd.DataFrame) -> List[str]:
        exclude = {"Valid_Date", "Waktu", "Station", "GCM", "Scenario", "Step", "Init_Date"}
        return [c for c in df.columns if c not in exclude]
