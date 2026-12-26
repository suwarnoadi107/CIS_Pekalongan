"""
data_preprocessing.py
---------------------
Feature Engineering & Preprocessing for AWQM_FORECAST operational subsystem.
Generates cyclical seasonal features, 10-day autoregressive lags, rolling statistics,
and physics-guided domain features (Garcia-Gordon DOsat, Arrhenius kinetics,
EC25 temperature compensation, salt flux, first-flush, tidal harmonics)
for 10-day daily forecasting, exactly aligned with model training.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional


class OperationalPreprocessing:
    """
    Menyiapkan matriks fitur inferensi operasional harian lengkap dengan lag 1-10 dan kovariat fisika.
    Mendukung kedua konvensi penamaan fitur (standar training dan alias operasional).
    """
    def __init__(self, awq_station: str, variable: str):
        self.awq_station = awq_station
        self.variable = variable

    def preprocess(self, df_merged: pd.DataFrame) -> pd.DataFrame:
        """
        Melakukan feature engineering pada data gabungan dengan penjagaan konsistensi model ML.
        """
        df = df_merged.copy()
        if "Waktu" not in df.columns:
            raise KeyError("Kolom 'Waktu' harus ada di dalam DataFrame")

        df["Waktu"] = pd.to_datetime(df["Waktu"])
        df.sort_values("Waktu", inplace=True)
        df.reset_index(drop=True, inplace=True)

        # 1. Cyclical time features (Day-of-Year dan Bulan)
        doy = df["Waktu"].dt.dayofyear
        month = df["Waktu"].dt.month
        df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
        df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
        df["sin_month"] = np.sin(2 * np.pi * month / 12.0)
        df["cos_month"] = np.cos(2 * np.pi * month / 12.0)

        # 2. Harmonik Pasang Surut Astronomis Harian (Msf = 14.765 hari, Mm = 27.555 hari)
        epoch_ref = pd.Timestamp("2025-01-01")
        elapsed_days = (df["Waktu"] - epoch_ref).dt.total_seconds() / 86400.0

        df["tide_Msf_sin"] = np.sin(2 * np.pi * elapsed_days / 14.765294)
        df["tide_Msf_cos"] = np.cos(2 * np.pi * elapsed_days / 14.765294)
        df["tide_Mm_sin"] = np.sin(2 * np.pi * elapsed_days / 27.55455)
        df["tide_Mm_cos"] = np.cos(2 * np.pi * elapsed_days / 27.55455)

        # Alias huruf kecil untuk kompatibilitas
        df["tide_msf_sin"] = df["tide_Msf_sin"]
        df["tide_msf_cos"] = df["tide_Msf_cos"]

        # Pasut in-situ jika ada
        has_tide = "Pasang Surut (cm)" in df.columns and (df["Pasang Surut (cm)"].notna().sum() > 2)
        if has_tide:
            df["tide_lag1"] = df["Pasang Surut (cm)"].shift(1)
            df["tide_lag2"] = df["Pasang Surut (cm)"].shift(2)
            df["tide_tendency_1d"] = df["Pasang Surut (cm)"] - df["Pasang Surut (cm)"].shift(1)
            df["tide_roll_mean3d"] = df["Pasang Surut (cm)"].rolling(window=3, min_periods=1).mean()
            df["tide_roll_mean7d"] = df["Pasang Surut (cm)"].rolling(window=7, min_periods=1).mean()

        # 3. Autoregressive lags & rolling stats untuk target variable (lag 1 s.d. 10)
        if self.variable in df.columns:
            for lag in range(1, 11):
                df[f"{self.variable}_lag{lag}"] = df[self.variable].shift(lag)
                df[f"lag{lag}"] = df[self.variable].shift(lag)

            # Rolling stats target variable (3d, 7d, 10d)
            df[f"{self.variable}_roll_mean3d"] = df[self.variable].rolling(3, min_periods=1).mean()
            df[f"{self.variable}_roll_mean7d"] = df[self.variable].rolling(7, min_periods=1).mean()
            df[f"{self.variable}_roll_mean10d"] = df[self.variable].rolling(10, min_periods=1).mean()
            df[f"{self.variable}_roll_std7d"] = df[self.variable].rolling(7, min_periods=1).std()
            df[f"{self.variable}_roll_min7d"] = df[self.variable].rolling(7, min_periods=1).min()
            df[f"{self.variable}_roll_max7d"] = df[self.variable].rolling(7, min_periods=1).max()

            # Alias operasional
            df["roll_mean_3d"] = df[self.variable].shift(1).rolling(3, min_periods=1).mean()
            df["roll_std_3d"] = df[self.variable].shift(1).rolling(3, min_periods=1).std().fillna(0)
            df["roll_mean_7d"] = df[self.variable].shift(1).rolling(7, min_periods=1).mean()
            df["roll_std_7d"] = df[self.variable].shift(1).rolling(7, min_periods=1).std().fillna(0)
            df["roll_mean_10d"] = df[self.variable].shift(1).rolling(10, min_periods=1).mean()

        # Weather rolling statistics
        for col in ["Suhu Udara (C)", "Radiasi Matahari (MJ/m2/day)", "Radiasi Matahari (W/m2)"]:
            if col in df.columns:
                df[f"{col}_roll_mean3d"] = df[col].rolling(window=3, min_periods=1).mean()
                df[f"{col}_roll_mean7d"] = df[col].rolling(window=7, min_periods=1).mean()
                df[f"{col}_roll_mean10d"] = df[col].rolling(window=10, min_periods=1).mean()

        for rain_col in ["Curah Hujan (mm/hari)", "Curah Hujan (mm/jam)"]:
            if rain_col in df.columns:
                df[f"{rain_col}_roll_sum3d"] = df[rain_col].rolling(window=3, min_periods=1).sum()
                df[f"{rain_col}_roll_sum7d"] = df[rain_col].rolling(window=7, min_periods=1).sum()
                df[f"{rain_col}_roll_sum10d"] = df[rain_col].rolling(window=10, min_periods=1).sum()
                df[f"{rain_col}_roll_max7d"] = df[rain_col].rolling(window=7, min_periods=1).max()

        # 4. Standardisasi Kolom Copernicus Marine
        cop_temp = df["sea_water_temp_copernicus"] if "sea_water_temp_copernicus" in df.columns else (
            df["copernicus_sea_water_temp"] if "copernicus_sea_water_temp" in df.columns else None
        )
        cop_sal = df["salinitas_copernicus"] if "salinitas_copernicus" in df.columns else (
            df["copernicus_salinitas"] if "copernicus_salinitas" in df.columns else None
        )
        cop_ph = df["ph_copernicus"] if "ph_copernicus" in df.columns else (
            df["copernicus_ph"] if "copernicus_ph" in df.columns else None
        )
        cop_do = df["do_copernicus"] if "do_copernicus" in df.columns else (
            df["copernicus_do"] if "copernicus_do" in df.columns else None
        )
        cop_tide = df["tide_avg_copernicus"] if "tide_avg_copernicus" in df.columns else (
            df["copernicus_tide_avg"] if "copernicus_tide_avg" in df.columns else None
        )

        has_suhu = "Suhu Air (C)" in df.columns and (df["Suhu Air (C)"].notna().sum() > 2)
        has_sal = "Salinitas (ppt)" in df.columns and (df["Salinitas (ppt)"].notna().sum() > 2)
        has_do = "DO (mg/L)" in df.columns and (df["DO (mg/L)"].notna().sum() > 2)
        has_ec = "EC (µS/cm)" in df.columns and (df["EC (µS/cm)"].notna().sum() > 2)
        has_tds = "TDS (ppm)" in df.columns and (df["TDS (ppm)"].notna().sum() > 2)
        has_turb = "Turbidity (NTU)" in df.columns and (df["Turbidity (NTU)"].notna().sum() > 2)

        # A. Suhu Air & Copernicus Coupling
        if cop_temp is not None:
            df["copernicus_temp_lag1"] = cop_temp.shift(1)
            df["copernicus_temp_gradient"] = cop_temp.diff()
            df["copernicus_temp_roll3d"] = cop_temp.rolling(3, min_periods=1).mean()
            df["copernicus_temp_roll7d"] = cop_temp.rolling(7, min_periods=1).mean()
            if has_suhu:
                df["temp_residual_lag1"] = (df["Suhu Air (C)"] - cop_temp).shift(1)
                df["temp_residual_roll3d"] = df["temp_residual_lag1"].rolling(3, min_periods=1).mean()
                df["arrhenius_temp_factor"] = 1.047 ** (df["Suhu Air (C)"].shift(1) - 20.0)

        # B. Salinitas & Rainfall Dilution
        if cop_sal is not None:
            df["copernicus_sal_lag1"] = cop_sal.shift(1)
            rain_col = "Curah Hujan (mm/hari)" if "Curah Hujan (mm/hari)" in df.columns else None
            rain_sum3d = df[f"{rain_col}_roll_sum3d"] if rain_col and f"{rain_col}_roll_sum3d" in df.columns else 0.0
            rain_sum7d = df[f"{rain_col}_roll_sum7d"] if rain_col and f"{rain_col}_roll_sum7d" in df.columns else 0.0
            df["sal_dilution_factor3d"] = (rain_sum3d * cop_sal) / 100.0
            df["sal_dilution_factor7d"] = (rain_sum7d * cop_sal) / 100.0
            df["EC_copernicus_theoretical"] = cop_sal / 0.00065
            if has_sal:
                df["sal_residual_lag1"] = (df["Salinitas (ppt)"] - cop_sal).shift(1)
                df["sal_residual_roll3d"] = df["sal_residual_lag1"].rolling(3, min_periods=1).mean()
                df["sal_ratio_lag1"] = (df["Salinitas (ppt)"] / (cop_sal + 1e-4)).shift(1)

        # C. Salinitas, EC, TDS & EC25 Standard
        if has_sal:
            df["EC_theoretical_lag1"] = (df["Salinitas (ppt)"] / 0.00065).shift(1)
            df["EC_theor_sal"] = df["Salinitas (ppt)"].shift(1) * 1650.0
            if has_ec:
                df["EC_residual_lag1"] = (df["EC (µS/cm)"] - (df["Salinitas (ppt)"] / 0.00065)).shift(1)
                df["EC_sal_residual_lag1"] = df["EC (µS/cm)"].shift(1) - df["EC_theor_sal"]

        if has_tds:
            df["TDS_saturation_flag"] = (df["TDS (ppm)"] >= 990.0).astype(float)
            df["tds_saturated_flag"] = (df["TDS (ppm)"].shift(1) >= 990.0).astype(float)
            df["TDS_clipped_lag1"] = df["TDS (ppm)"].clip(0.0, 1000.0).shift(1)
            if has_ec:
                df["TDS_EC_ratio_lag1"] = (df["TDS (ppm)"].clip(0.0, 1000.0) / (df["EC (µS/cm)"] + 1e-2)).shift(1)

        # EC25 Standard & Salt Flux
        water_temp_series = df["Suhu Air (C)"] if has_suhu else cop_temp
        if has_ec and water_temp_series is not None:
            temp_diff = water_temp_series.clip(5.0, 45.0) - 25.0
            df["EC25_standard"] = df["EC (µS/cm)"] / (1.0 + 0.0191 * temp_diff)
            df["EC25_standard_lag1"] = df["EC25_standard"].shift(1)

        active_tide_series = df["Pasang Surut (cm)"] if has_tide else cop_tide
        active_sal_series = df["Salinitas (ppt)"] if has_sal else cop_sal
        if active_tide_series is not None and active_sal_series is not None:
            df["salt_flux_proxy"] = (active_tide_series - active_tide_series.shift(1)) * active_sal_series

        # D. pH Z-score Matching
        if cop_ph is not None:
            df["copernicus_ph_lag1"] = cop_ph.shift(1)
            df["copernicus_ph_gradient"] = cop_ph.diff()
            ph_cop_mean = cop_ph.mean()
            ph_cop_std = max(cop_ph.std(), 1e-4)
            ph_obs_series = df["pH"] if "pH" in df.columns else (df[self.variable] if self.variable == "pH" else None)
            if ph_obs_series is not None and ph_obs_series.notna().sum() > 2:
                ph_obs_mean = ph_obs_series.mean()
                ph_obs_std = max(ph_obs_series.std(), 1e-4)
                df["ph_cop_zscaled"] = ph_obs_mean + ((cop_ph - ph_cop_mean) / ph_cop_std) * ph_obs_std
                df["ph_residual_lag1"] = (ph_obs_series - df["ph_cop_zscaled"]).shift(1)

        # E. Dissolved Oxygen (Garcia-Gordon Saturation Formula)
        temp_for_sat = cop_temp if cop_temp is not None else (df["Suhu Air (C)"] if has_suhu else 30.0)
        sal_for_sat = cop_sal if cop_sal is not None else (df["Salinitas (ppt)"] if has_sal else 32.0)
        temp_c = pd.Series(temp_for_sat).clip(5.0, 45.0)
        sal_ppt = pd.Series(sal_for_sat).clip(0.0, 50.0)
        t_s = np.log((298.15 - temp_c) / (273.15 + temp_c))
        ln_dosat = (2.00907 + 3.22014 * t_s + 4.05010 * (t_s**2) + 4.94457 * (t_s**3)
                    - 0.256847 * (t_s**4) + 3.88767 * (t_s**5)
                    - sal_ppt * (0.00624523 + 0.00737614 * t_s + 0.0103410 * (t_s**2)))
        df["DO_sat_theoretical"] = np.exp(ln_dosat)

        if has_do:
            df["DO_deficit_lag1"] = (df["DO_sat_theoretical"] - df["DO (mg/L)"]).shift(1)
            df["DO_saturation_ratio_lag1"] = (df["DO (mg/L)"] / (df["DO_sat_theoretical"] + 1e-4)).shift(1)
            df["hypoxia_risk_flag"] = (df["DO (mg/L)"] < 3.0).astype(float)

        if cop_do is not None:
            df["copernicus_do_lag1"] = cop_do.shift(1)
            df["copernicus_do_gradient"] = cop_do.diff()

        # F. BOD5 & COD Kinetics, Ratio, & First Flush
        has_bod = "BOD5 (mg/L)" in df.columns and (df["BOD5 (mg/L)"].notna().sum() > 2)
        has_cod = "COD (mg/L)" in df.columns and (df["COD (mg/L)"].notna().sum() > 2)
        if has_bod and has_cod:
            df["BOD_COD_ratio_lag1"] = (df["BOD5 (mg/L)"] / (df["COD (mg/L)"] + 1e-4)).shift(1).clip(0.05, 0.50)
            df["BOD_COD_ratio_roll3d"] = df["BOD_COD_ratio_lag1"].rolling(3, min_periods=1).mean()

        if has_do:
            df["DO_lag1"] = df["DO (mg/L)"].shift(1)
            df["DO_inv_lag1"] = (1.0 / (df["DO (mg/L)"].clip(lower=0.1) + 1e-2)).shift(1)

        if has_suhu:
            df["bio_temp_factor"] = 1.047 ** (df["Suhu Air (C)"].clip(5.0, 45.0) - 20.0)
            df["bio_temp_factor_lag1"] = df["bio_temp_factor"].shift(1)

        rain_col = "Curah Hujan (mm/hari)" if "Curah Hujan (mm/hari)" in df.columns else None
        if rain_col and df[rain_col].notna().sum() > 0:
            is_dry = (df[rain_col] < 0.5).astype(int)
            dry_groups = (~is_dry.astype(bool)).cumsum()
            dry_days = is_dry.groupby(dry_groups).cumsum().shift(1).fillna(0).clip(0, 30)
            df["first_flush_index"] = df[rain_col] * dry_days
            df["consecutive_dry_days"] = dry_days

        # G. Turbidity, Shear Stress & Resuspension
        if has_turb:
            df["Turbidity_log10"] = np.log10(df["Turbidity (NTU)"].clip(lower=0.0) + 1.0)
            df["log10_turbidity_lag1"] = df["Turbidity_log10"].shift(1)
            for i in range(1, 11):
                df[f"Turbidity_log10_lag{i}"] = df["Turbidity_log10"].shift(i)
            df["Turbidity_log10_roll_mean3d"] = df["Turbidity_log10"].rolling(3, min_periods=1).mean()
            df["Turbidity_log10_roll_mean7d"] = df["Turbidity_log10"].rolling(7, min_periods=1).mean()

        if active_tide_series is not None:
            tide_diff = active_tide_series - active_tide_series.shift(1)
            df["tide_shear_proxy"] = tide_diff.abs()
            df["shear_stress_proxy"] = tide_diff ** 2
            if has_tide:
                df["insitu_tide_shear_proxy"] = tide_diff.abs()

        wind_col = None
        for wc in ["Kecepatan Angin (m/s)", "Kecapatan Angin (m/s)", "Wind Speed (m/s)"]:
            if wc in df.columns:
                wind_col = wc
                break

        if wind_col:
            df["wind_shear_energy"] = df[wind_col].clip(0.0, 30.0) ** 2
            df["wind_wave_bottom_shear"] = df["wind_shear_energy"]
            df["wind_shear_energy_roll3d"] = df["wind_shear_energy"].rolling(3, min_periods=1).mean()
            if rain_col and f"{rain_col}_roll_sum3d" in df.columns:
                df["sediment_runoff_index3d"] = df[f"{rain_col}_roll_sum3d"] * (1.0 + df["wind_shear_energy"] / 10.0)

        # H. Multi-AWS Watershed Loading, Superposition, Cross-Station Coupling & Pekalongan Batik Physics
        for stn_id in ["AWS1", "AWS2", "AWS3", "AWS4"]:
            rc = f"{stn_id}_rain_mm_d"
            if rc not in df.columns:
                base_r = "Curah Hujan (mm/hari)" if "Curah Hujan (mm/hari)" in df.columns else None
                df[rc] = df[base_r].fillna(0.0) if base_r else 0.0
            else:
                df[rc] = df[rc].fillna(0.0)
            df[f"{stn_id}_rain_lag1"] = df[rc].shift(1)
            df[f"{stn_id}_rain_sum3d"] = df[rc].rolling(3, min_periods=1).sum()
            df[f"{stn_id}_rain_sum7d"] = df[rc].rolling(7, min_periods=1).sum()

        if self.awq_station == "AWQ3":
            w_map = {"AWS1": 0.35, "AWS4": 0.25, "AWS3": 0.25, "AWS2": 0.15}
        else:
            w_map = {"AWS2": 0.35, "AWS3": 0.30, "AWS4": 0.20, "AWS1": 0.15}

        df["watershed_L_multi_daily"] = (
            w_map["AWS1"] * df["AWS1_rain_mm_d"]
            + w_map["AWS2"] * df["AWS2_rain_mm_d"]
            + w_map["AWS3"] * df["AWS3_rain_mm_d"]
            + w_map["AWS4"] * df["AWS4_rain_mm_d"]
        )
        df["watershed_L_multi_lag1"] = df["watershed_L_multi_daily"].shift(1)
        df["watershed_L_multi_sum3d"] = df["watershed_L_multi_daily"].rolling(3, min_periods=1).sum()
        df["watershed_L_multi_sum7d"] = df["watershed_L_multi_daily"].rolling(7, min_periods=1).sum()

        coastal_rain_active = (df["AWS1_rain_mm_d"] >= 10.0) | (df["AWS2_rain_mm_d"] >= 10.0)
        upstream_rain_active = (df["AWS3_rain_mm_d"] >= 12.0) | (df["AWS4_rain_mm_d"] >= 12.0)
        n_active_sites = (
            (df["AWS1_rain_mm_d"] >= 8.0).astype(int)
            + (df["AWS2_rain_mm_d"] >= 8.0).astype(int)
            + (df["AWS3_rain_mm_d"] >= 8.0).astype(int)
            + (df["AWS4_rain_mm_d"] >= 8.0).astype(int)
        )
        df["watershed_Phi_factor"] = np.where(
            coastal_rain_active & upstream_rain_active,
            1.35,
            np.where(n_active_sites >= 3, 1.20, 1.00),
        )
        df["watershed_effective_rain"] = df["watershed_L_multi_daily"] * df["watershed_Phi_factor"]
        df["watershed_effective_rain_sum3d"] = df["watershed_effective_rain"].rolling(3, min_periods=1).sum()

        is_rainy_day = (df["watershed_L_multi_daily"] >= 5.0).astype(int)
        rain_groups = (is_rainy_day == 0).cumsum()
        df["rain_streak_days"] = is_rainy_day.groupby(rain_groups).cumsum()
        df["rain_duration_penalty_daily"] = np.where(
            df["rain_streak_days"] >= 3,
            0.35 * (df["rain_streak_days"] - 2),
            0.0,
        )

        rad_col = "Radiasi Matahari (MJ/m2/day)" if "Radiasi Matahari (MJ/m2/day)" in df.columns else None
        if rad_col:
            df["photo_blackout_flag"] = ((df[rad_col] < 8.0) & (df["watershed_L_multi_daily"] >= 5.0)).astype(float)

        peer_list = ["AWQ1", "AWQ2"] if self.awq_station in ["AWQ1", "AWQ2"] else ["AWQ1", "AWQ2", "AWQ3"]
        for peer_awq in peer_list:
            if peer_awq == self.awq_station:
                continue
            for p_var in ["Pasang Surut (cm)", "DO (mg/L)", "BOD5 (mg/L)", "COD (mg/L)", "Salinitas (ppt)", "EC (µS/cm)", "pH"]:
                p_col = f"peer_{peer_awq}_{p_var}"
                if p_col in df.columns and df[p_col].notna().sum() > 2:
                    s_peer = df[p_col].interpolate(method="linear").bfill().ffill()
                    df[f"cross_{peer_awq}_{p_var}_lag1"] = s_peer.shift(1)
                    df[f"cross_{peer_awq}_{p_var}_roll3d"] = s_peer.shift(1).rolling(3, min_periods=1).mean()
                    if p_var in df.columns and df[p_var].notna().sum() > 2:
                        df[f"diff_{peer_awq}_{p_var}_lag1"] = (df[p_var] - s_peer).shift(1)

        if has_bod and has_cod:
            df["pekalongan_COD_BOD_ratio_lag1"] = (df["COD (mg/L)"] / (df["BOD5 (mg/L)"] + 0.1)).shift(1).clip(1.0, 15.0)
            df["pekalongan_chem_shock_flag"] = (
                (df["pekalongan_COD_BOD_ratio_lag1"] > 6.73) & (df["COD (mg/L)"].shift(1) > 130.0)
            ).astype(float)

        has_ph = "pH" in df.columns and (df["pH"].notna().sum() > 2)
        if has_ph:
            df["h2s_toxic_fraction_lag1"] = (1.0 / (1.0 + (10.0 ** (df["pH"].shift(1).clip(4.0, 11.0) - 7.0))))

        if active_tide_series is not None:
            df["compound_flood_index"] = df["watershed_L_multi_sum3d"] * np.maximum(0.0, active_tide_series.shift(1).fillna(0.0) + 20.0) / 20.0

        if "Suhu Udara (C)" in df.columns and "Kelembapan (%)" in df.columns:
            t_air = df["Suhu Udara (C)"].fillna(28.0)
            rh_air = df["Kelembapan (%)"].fillna(78.0)
            df["weather_thi_daily"] = (1.8 * t_air + 32.0) - ((0.55 - 0.0055 * rh_air) * (1.8 * t_air - 26.8))
            df["weather_thi_roll3d"] = df["weather_thi_daily"].rolling(3, min_periods=1).mean()

        raw_peer_cols = [c for c in df.columns if c.startswith("peer_")]
        if raw_peer_cols:
            df = df.drop(columns=raw_peer_cols)

        # Impute missing values in numeric predictor features
        numeric_pred_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != self.variable]
        df[numeric_pred_cols] = df[numeric_pred_cols].ffill().bfill().fillna(0.0)

        return df
