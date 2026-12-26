"""
Daily Data Preprocessing Module for Feature Engineering and Environmental Alignment.

This module provides the `DataPreprocessing` class to merge daily AWS weather records, daily AWQ water
quality records, and Copernicus Marine Service (CMEMS) numerical model data, perform cyclical timestamp
encoding (Day-of-Year and Month sine/cosine transforms), compute daily autoregressive lag features
(1 to 10 days for 10-day daily forecasting), build rolling statistics (3-day, 7-day, and 10-day windows),
construct astronomical harmonic tidal envelope features (Spring-Neap and Lunar monthly cycles),
and generate physics-informed Copernicus Marine cross-covariates (Garcia-Gordon DOsat, Arrhenius kinetics,
Z-score dynamic pH matching, and rainfall-salinity dilution transfer functions).
"""

import sys
import os
import pandas as pd
import numpy as np


class DataPreprocessing:
    """
    Handles feature construction, merging of daily weather, water quality, and Copernicus Marine datasets,
    and dataset formatting for 10-day daily forecast machine learning models.

    Attributes:
        folder_input_file (str): Path to directory containing cleaned daily AWQ/AWS/Marine data.
        awq_station (str): Identifier of target AWQ station (e.g., 'AWQ1', 'AWQ2', 'AWQ3').
        aws_station (str): Identifier of corresponding AWS station (e.g., 'AWS1', 'AWS2').
        variable (str, optional): Target parameter name being processed.
    """

    def __init__(self, folder_input_file="../_1_DATA_QC/CLEAN_DATASET", 
                 awq_station=None, aws_station=None):
        """
        Initialize DataPreprocessing handler.

        Args:
            folder_input_file (str, optional): Path to input clean dataset directory.
                Defaults to '../_1_DATA_QC/CLEAN_DATASET'.
            awq_station (str, optional): Target AWQ station name (e.g., 'AWQ1').
            aws_station (str, optional): Corresponding AWS station name (e.g., 'AWS2').
        """
        if os.path.isabs(folder_input_file):
            self.folder_input_file = folder_input_file
        else:
            self.folder_input_file = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), folder_input_file))

        self.awq_station = awq_station
        self.aws_station = aws_station
        self.variable = None

    def load_data(self, variable=None):
        """
        Load and align daily AWS, AWQ, and Copernicus Marine station CSV data with seasonal and cyclical time features.

        Loads cleaned daily AWS weather observations, daily AWQ water quality observations, and
        Copernicus Marine model data, encodes Day-of-Year and Month cyclically:
            sin_doy = sin(2 * pi * doy / 365.25)
            cos_doy = cos(2 * pi * doy / 365.25)
            sin_month = sin(2 * pi * month / 12)
            cos_month = cos(2 * pi * month / 12)
        And merges all datasets on daily timestamp ('Waktu').

        Args:
            variable (str, optional): Name of the water quality parameter being processed.

        Returns:
            pd.DataFrame: Merged DataFrame combining AWQ, AWS, and Copernicus Marine variables on matching daily dates.
        """
        self.variable = variable

        # 1. Load AWS Daily Data
        aws_path = os.path.join(self.folder_input_file, f"{self.aws_station}.csv")
        aws_df = pd.read_csv(aws_path)
        aws_df["Time"] = pd.to_datetime(aws_df["Time"], errors="coerce").dt.floor("D")
        
        # Daily cyclical time encoding
        doy = aws_df["Time"].dt.dayofyear
        aws_df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
        aws_df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
        month = aws_df["Time"].dt.month
        aws_df["sin_month"] = np.sin(2 * np.pi * month / 12.0)
        aws_df["cos_month"] = np.cos(2 * np.pi * month / 12.0)
        
        aws_df = aws_df.rename(columns={"Time": "Waktu"}).drop(columns=["Unnamed: 0"], errors="ignore")

        # 2. Load AWQ Daily Data
        awq_path = os.path.join(self.folder_input_file, f"{self.awq_station}.csv")
        if "SRGI" in str(self.awq_station):
            awq_df = pd.read_csv(awq_path)
            awq_df["Waktu"] = pd.to_datetime(awq_df["ts"], errors="coerce").dt.floor("D")
            awq_df["PRS1"] = awq_df["PRS1"] * 100
            awq_df = awq_df.groupby("Waktu")["PRS1"].mean().reset_index()
            awq_df = awq_df.rename(columns={"PRS1": "Pasang Surut (cm)"})
        else:
            awq_df = pd.read_csv(awq_path)
            awq_df["Waktu"] = pd.to_datetime(awq_df["Time"], errors="coerce").dt.floor("D")
            awq_df = awq_df.drop(columns=["Time", "Unnamed: 0"], errors="ignore")

        doy = awq_df["Waktu"].dt.dayofyear
        awq_df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
        awq_df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
        month = awq_df["Waktu"].dt.month
        awq_df["sin_month"] = np.sin(2 * np.pi * month / 12.0)
        awq_df["cos_month"] = np.cos(2 * np.pi * month / 12.0)

        # Station-specific sensor maintenance masks
        if self.awq_station == "AWQ1":
            if self.variable == "pH":
                awq_df.loc[(awq_df["Waktu"] >= "2026-01-28") & (awq_df["Waktu"] <= "2026-02-26"), self.variable] = np.nan
            elif self.variable in ["COD (mg/L)", "BOD5 (mg/L)", "TDS (ppm)"]:
                awq_df.loc[(awq_df["Waktu"] >= "2026-04-15") & (awq_df["Waktu"] <= "2026-05-31"), self.variable] = np.nan

        if self.awq_station == "AWQ3":
            if "Pasang Surut (cm)" in awq_df.columns:
                awq_df.loc[awq_df["Pasang Surut (cm)"] > 200, "Pasang Surut (cm)"] = np.nan
                awq_df.loc[awq_df["Pasang Surut (cm)"] < -150, "Pasang Surut (cm)"] = np.nan

        merge_keys = ["Waktu", "sin_doy", "cos_doy", "sin_month", "cos_month"]
        awqs = pd.merge(awq_df, aws_df, on=merge_keys, how="left")

        # 3. Load Copernicus Marine Daily Model Data
        marine_filename = "MARINE_AWQ3.csv" if self.awq_station == "AWQ3" else "MARINE_AWQ1_AWQ2.csv"
        candidate_paths = [
            os.path.join(self.folder_input_file, marine_filename),
            os.path.abspath(os.path.join(self.folder_input_file, "../../_0_DATA_RETRIEVAL/DATASET_V0", marine_filename)),
            os.path.abspath(os.path.join(self.folder_input_file, "../DATASET", marine_filename))
        ]
        
        marine_path = None
        for p in candidate_paths:
            if os.path.exists(p):
                marine_path = p
                break

        if marine_path:
            marine_df = pd.read_csv(marine_path)
            time_col = "Time" if "Time" in marine_df.columns else "time"
            marine_df["Waktu"] = pd.to_datetime(marine_df[time_col], errors="coerce").dt.floor("D")
            rename_map = {
                "salinitas": "salinitas_copernicus",
                "do": "do_copernicus",
                "tide_min": "tide_min_copernicus",
                "tide_avg": "tide_avg_copernicus",
                "tide_max": "tide_max_copernicus",
                "sea_water_temp": "sea_water_temp_copernicus",
                "ph": "ph_copernicus"
            }
            marine_cols_to_keep = ["Waktu"] + [c for c in rename_map.keys() if c in marine_df.columns]
            marine_df = marine_df[marine_cols_to_keep].rename(columns=rename_map)

            # Imputasi gap minor pada data kelautan
            for mc in rename_map.values():
                if mc in marine_df.columns:
                    marine_df[mc] = marine_df[mc].interpolate(method="linear").bfill().ffill()

            awqs = pd.merge(awqs, marine_df, on="Waktu", how="left")
            for mc in rename_map.values():
                if mc in awqs.columns:
                    awqs[mc] = awqs[mc].interpolate(method="linear").bfill().ffill()

        # 4. Multi-AWS Watershed Daily Rainfall Integration (AWS1 Krapyak, AWS2 Jeruksari, AWS3 Jolotigo, AWS4 Simego)
        for stn_id in ["AWS1", "AWS2", "AWS3", "AWS4"]:
            stn_path = os.path.join(self.folder_input_file, f"{stn_id}.csv")
            if os.path.exists(stn_path):
                try:
                    s_df = pd.read_csv(stn_path)
                    t_c = "Time" if "Time" in s_df.columns else ("Waktu" if "Waktu" in s_df.columns else None)
                    r_c = "Curah Hujan (mm/hari)" if "Curah Hujan (mm/hari)" in s_df.columns else (
                        "Curah Hujan (mm/jam)" if "Curah Hujan (mm/jam)" in s_df.columns else None
                    )
                    if t_c and r_c:
                        s_df["Waktu"] = pd.to_datetime(s_df[t_c], errors="coerce").dt.floor("D")
                        s_sub = s_df[["Waktu", r_c]].dropna(subset=["Waktu"]).drop_duplicates(subset=["Waktu"])
                        s_sub = s_sub.rename(columns={r_c: f"{stn_id}_rain_mm_d"})
                        awqs = pd.merge(awqs, s_sub, on="Waktu", how="left")
                except Exception:
                    pass

        # 5. Cross-Station AWQ Estuarine Coupling (AWQ1 <-> AWQ2 <-> AWQ3)
        for peer_awq in ["AWQ1", "AWQ2", "AWQ3"]:
            if peer_awq == self.awq_station:
                continue
            peer_path = os.path.join(self.folder_input_file, f"{peer_awq}.csv")
            if os.path.exists(peer_path):
                try:
                    p_df = pd.read_csv(peer_path)
                    t_c = "Time" if "Time" in p_df.columns else ("Waktu" if "Waktu" in p_df.columns else None)
                    if t_c:
                        p_df["Waktu"] = pd.to_datetime(p_df[t_c], errors="coerce").dt.floor("D")
                        peer_cols = [c for c in ["Pasang Surut (cm)", "DO (mg/L)", "BOD5 (mg/L)", "COD (mg/L)", "Salinitas (ppt)", "EC (µS/cm)", "pH"] if c in p_df.columns]
                        if peer_cols:
                            p_sub = p_df[["Waktu"] + peer_cols].dropna(subset=["Waktu"]).drop_duplicates(subset=["Waktu"])
                            rename_peer = {c: f"peer_{peer_awq}_{c}" for c in peer_cols}
                            awqs = pd.merge(awqs, p_sub.rename(columns=rename_peer), on="Waktu", how="left")
                except Exception:
                    pass

        # Batasi periode data latih hingga September 2026 sesuai permintaan
        awqs = awqs[awqs["Waktu"] <= "2026-09-30"]

        return awqs

    def prepare_multi_model_data(self, df=pd.DataFrame(), weather_cols=None):
        """
        Generate daily lag features, rolling statistics, tidal constituents, and physics-guided
        Copernicus Marine cross-covariates for 10-day daily machine learning forecast models.

        Constructs:
        - Daily cyclical time features: sin_doy, cos_doy, sin_month, cos_month.
        - Daily Autoregressive Lags: `{variable}_lag1` ... `{variable}_lag10` (1 to 10 days prior).
        - Rolling statistics: 3-day, 7-day, and 10-day rolling means, std, min, and max for target variable.
        - Weather rolling statistics: 3-day, 7-day, and 10-day rolling means, cumulative precipitation, and wind extremes.
        - Astronomical Harmonic Tidal Features:
            - Msf: Lunisolar Synodic Fortnightly constituent (Spring-Neap envelope, period = 14.765 days).
            - Mm: Lunar Anomalistic Monthly constituent (Perigee-Apogee cycle, period = 27.555 days).
            - Daily tidal tendency and autoregressive lags.
        - Physics-informed Copernicus Marine cross-covariates:
            - Sea Water Temperature: Copernicus thermal gradient, lag, and in-situ residual bias lags.
            - Salinity: Copernicus ocean boundary salinity, rainfall dilution transfer factors.
            - pH: Z-score dynamic scaled Copernicus proxy, daily gradient, and residual bias lags.
            - Dissolved Oxygen: Theoretical DO saturation (Garcia & Gordon 1992), DO deficit, DO saturation ratio.
            - Pasang Surut: Copernicus astronomical tidal range, datum residual offset.
            - Biochemical Kinetics: Arrhenius reaction factor ($1.047^{(T - 20)}$) for BOD/COD kinetics.

        Args:
            df (pd.DataFrame): Input merged dataset from `load_data`.
            weather_cols (list of str, optional): List of weather column names.

        Returns:
            pd.DataFrame: Preprocessed daily DataFrame with feature columns and rows with missing target lags dropped.
        """
        if weather_cols is None:
            weather_cols = []

        df = df.copy()
        df["Waktu"] = pd.to_datetime(df["Waktu"])
        df = df.sort_values("Waktu").reset_index(drop=True)

        # 1. Autoregressive lags for target variable (1 to 10 days for 10-day forecast horizon)
        for i in range(1, 11):
            df[f"{self.variable}_lag{i}"] = df[self.variable].shift(i)

        # 2. Target rolling statistics (3-day, 7-day, and 10-day windows)
        df[f"{self.variable}_roll_mean3d"] = df[self.variable].rolling(window=3, min_periods=1).mean()
        df[f"{self.variable}_roll_mean7d"] = df[self.variable].rolling(window=7, min_periods=1).mean()
        df[f"{self.variable}_roll_mean10d"] = df[self.variable].rolling(window=10, min_periods=1).mean()
        df[f"{self.variable}_roll_std7d"] = df[self.variable].rolling(window=7, min_periods=1).std()
        df[f"{self.variable}_roll_min7d"] = df[self.variable].rolling(window=7, min_periods=1).min()
        df[f"{self.variable}_roll_max7d"] = df[self.variable].rolling(window=7, min_periods=1).max()

        # 3. Weather rolling statistics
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

        for col in weather_cols:
            if col in df.columns and "Hujan" not in col:
                df[f"{col}_roll_max7d"] = df[col].rolling(window=7, min_periods=1).max()
                df[f"{col}_roll_mean7d"] = df[col].rolling(window=7, min_periods=1).mean()

        # 4. Astronomical Harmonic Tidal Features for Daily Scale
        epoch_ref = pd.Timestamp("2025-01-01")
        elapsed_days = (df["Waktu"] - epoch_ref).dt.total_seconds() / 86400.0

        # Msf: Lunisolar Synodic Fortnightly (Spring-Neap tidal envelope = 14.765 days)
        df["tide_Msf_sin"] = np.sin(2 * np.pi * elapsed_days / 14.765294)
        df["tide_Msf_cos"] = np.cos(2 * np.pi * elapsed_days / 14.765294)

        # Mm: Lunar Anomalistic Monthly (Perigee-Apogee cycle = 27.555 days)
        df["tide_Mm_sin"] = np.sin(2 * np.pi * elapsed_days / 27.55455)
        df["tide_Mm_cos"] = np.cos(2 * np.pi * elapsed_days / 27.55455)

        # Tidal tendency and lags (if in-situ Pasang Surut measurements exist)
        has_tide = "Pasang Surut (cm)" in df.columns and (df["Pasang Surut (cm)"].notna().sum() > 5)
        if has_tide:
            df["tide_lag1"] = df["Pasang Surut (cm)"].shift(1)
            df["tide_lag2"] = df["Pasang Surut (cm)"].shift(2)
            df["tide_tendency_1d"] = df["Pasang Surut (cm)"] - df["Pasang Surut (cm)"].shift(1)
            df["tide_roll_mean3d"] = df["Pasang Surut (cm)"].rolling(window=3, min_periods=1).mean()
            df["tide_roll_mean7d"] = df["Pasang Surut (cm)"].rolling(window=7, min_periods=1).mean()

        # 5. Physics-Guided Copernicus Marine Cross-Covariates
        has_suhu = "Suhu Air (C)" in df.columns and (df["Suhu Air (C)"].notna().sum() > 5)
        has_sal = "Salinitas (ppt)" in df.columns and (df["Salinitas (ppt)"].notna().sum() > 5)
        has_do = "DO (mg/L)" in df.columns and (df["DO (mg/L)"].notna().sum() > 5)
        has_ph = "pH" in df.columns and (df["pH"].notna().sum() > 5)
        has_ec = "EC (µS/cm)" in df.columns and (df["EC (µS/cm)"].notna().sum() > 5)
        has_tds = "TDS (ppm)" in df.columns and (df["TDS (ppm)"].notna().sum() > 5)

        has_marine_temp = "sea_water_temp_copernicus" in df.columns
        has_marine_sal = "salinitas_copernicus" in df.columns
        has_marine_ph = "ph_copernicus" in df.columns
        has_marine_do = "do_copernicus" in df.columns
        has_marine_tide = "tide_avg_copernicus" in df.columns

        # --- A. Suhu Air Laut (Physics-Guided Residual & Gradient Coupling) ---
        if has_marine_temp:
            df["copernicus_temp_lag1"] = df["sea_water_temp_copernicus"].shift(1)
            df["copernicus_temp_gradient"] = df["sea_water_temp_copernicus"].diff()
            df["copernicus_temp_roll3d"] = df["sea_water_temp_copernicus"].rolling(3, min_periods=1).mean()
            df["copernicus_temp_roll7d"] = df["sea_water_temp_copernicus"].rolling(7, min_periods=1).mean()
            if has_suhu:
                df["temp_residual_lag1"] = (df["Suhu Air (C)"] - df["sea_water_temp_copernicus"]).shift(1)
                df["temp_residual_roll3d"] = df["temp_residual_lag1"].rolling(3, min_periods=1).mean()
                df["temp_residual_roll7d"] = df["temp_residual_lag1"].rolling(7, min_periods=1).mean()

        # --- B. Salinitas (Rainfall Runoff Dilution Coupling) ---
        if has_marine_sal:
            df["copernicus_sal_lag1"] = df["salinitas_copernicus"].shift(1)
            rain_col = "Curah Hujan (mm/hari)" if "Curah Hujan (mm/hari)" in df.columns else None
            rain_sum3d = df[f"{rain_col}_roll_sum3d"] if rain_col and f"{rain_col}_roll_sum3d" in df.columns else 0.0
            rain_sum7d = df[f"{rain_col}_roll_sum7d"] if rain_col and f"{rain_col}_roll_sum7d" in df.columns else 0.0
            df["sal_dilution_factor3d"] = (rain_sum3d * df["salinitas_copernicus"]) / 100.0
            df["sal_dilution_factor7d"] = (rain_sum7d * df["salinitas_copernicus"]) / 100.0
            if has_sal:
                df["sal_residual_lag1"] = (df["Salinitas (ppt)"] - df["salinitas_copernicus"]).shift(1)
                df["sal_residual_roll3d"] = df["sal_residual_lag1"].rolling(3, min_periods=1).mean()
                df["sal_ratio_lag1"] = (df["Salinitas (ppt)"] / (df["salinitas_copernicus"] + 1e-4)).shift(1)

        # --- C. pH (Z-score Dynamic Gradient Matching) ---
        if has_marine_ph:
            df["copernicus_ph_lag1"] = df["ph_copernicus"].shift(1)
            df["copernicus_ph_gradient"] = df["ph_copernicus"].diff()
            ph_cop_mean = df["ph_copernicus"].mean()
            ph_cop_std = max(df["ph_copernicus"].std(), 1e-4)
            ph_obs_series = df["pH"] if has_ph else (df[self.variable] if self.variable == "pH" else None)
            if ph_obs_series is not None:
                ph_obs_mean = ph_obs_series.mean()
                ph_obs_std = max(ph_obs_series.std(), 1e-4)
                df["ph_cop_zscaled"] = ph_obs_mean + ((df["ph_copernicus"] - ph_cop_mean) / ph_cop_std) * ph_obs_std
                df["ph_residual_lag1"] = (ph_obs_series - df["ph_cop_zscaled"]).shift(1)
                df["ph_residual_roll3d"] = df["ph_residual_lag1"].rolling(3, min_periods=1).mean()

        # --- D. Dissolved Oxygen (Garcia-Gordon Theoretical Saturation Baseline) ---
        temp_for_sat = df["sea_water_temp_copernicus"] if has_marine_temp else (df["Suhu Air (C)"] if has_suhu else 30.0)
        sal_for_sat = df["salinitas_copernicus"] if has_marine_sal else (df["Salinitas (ppt)"] if has_sal else 32.0)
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

        if has_marine_do:
            df["copernicus_do_lag1"] = df["do_copernicus"].shift(1)
            df["copernicus_do_gradient"] = df["do_copernicus"].diff()

        # --- E. Pasang Surut (Astronomical Range & Datum Residual) ---
        if has_marine_tide:
            df["copernicus_tide_range"] = df["tide_max_copernicus"] - df["tide_min_copernicus"]
            df["copernicus_tide_avg_lag1"] = df["tide_avg_copernicus"].shift(1)
            if has_tide:
                df["tide_datum_residual_lag1"] = (df["Pasang Surut (cm)"] - df["tide_avg_copernicus"]).shift(1)
                df["tide_datum_residual_roll3d"] = df["tide_datum_residual_lag1"].rolling(3, min_periods=1).mean()

        # --- F. BOD5 & COD: Microbial decomposition kinetics with DO & Temperature ---
        has_bod = "BOD5 (mg/L)" in df.columns and (df["BOD5 (mg/L)"].notna().sum() > 5)
        has_cod = "COD (mg/L)" in df.columns and (df["COD (mg/L)"].notna().sum() > 5)
        if any(term in str(self.variable) for term in ["BOD", "COD"]) or has_bod or has_cod:
            if has_bod and has_cod:
                df["BOD_COD_ratio_lag1"] = (df["BOD5 (mg/L)"] / (df["COD (mg/L)"] + 1e-4)).shift(1).clip(0.05, 0.50)
                df["BOD_COD_ratio_roll3d"] = df["BOD_COD_ratio_lag1"].rolling(3, min_periods=1).mean()
            if has_do:
                df["DO_lag1"] = df["DO (mg/L)"].shift(1)
                df["DO_lag2"] = df["DO (mg/L)"].shift(2)
                df["DO_inv_lag1"] = (1.0 / (df["DO (mg/L)"].clip(lower=0.1) + 1e-2)).shift(1)
                df["DO_roll_mean3d"] = df["DO (mg/L)"].rolling(window=3, min_periods=1).mean()
                df["DO_roll_mean7d"] = df["DO (mg/L)"].rolling(window=7, min_periods=1).mean()
            if has_suhu:
                df["bio_temp_factor"] = 1.047 ** (df["Suhu Air (C)"].clip(5.0, 45.0) - 20.0)
                df["bio_temp_factor_lag1"] = df["bio_temp_factor"].shift(1)

            # Daily First-Flush Rainfall & Antecedent Dry Days
            rain_col = "Curah Hujan (mm/hari)" if "Curah Hujan (mm/hari)" in df.columns else None
            if rain_col and df[rain_col].notna().sum() > 0:
                is_dry = (df[rain_col] < 0.5).astype(int)
                dry_groups = (~is_dry.astype(bool)).cumsum()
                dry_days = is_dry.groupby(dry_groups).cumsum().shift(1).fillna(0).clip(0, 30)
                df["first_flush_index"] = df[rain_col] * dry_days
                df["consecutive_dry_days"] = dry_days

        # --- G. Salinitas, EC, TDS: PSS-78 Conductivity & Censored Saturation ---
        if any(term in str(self.variable) for term in ["Salinitas", "EC", "TDS"]) or has_ec or has_tds:
            if has_sal:
                df["EC_theoretical_lag1"] = (df["Salinitas (ppt)"] / 0.00065).shift(1)
            if has_marine_sal:
                df["EC_copernicus_theoretical"] = df["salinitas_copernicus"] / 0.00065
            if has_ec and has_sal:
                df["EC_residual_lag1"] = (df["EC (µS/cm)"] - (df["Salinitas (ppt)"] / 0.00065)).shift(1)
                df["EC_residual_roll3d"] = df["EC_residual_lag1"].rolling(3, min_periods=1).mean()
            if has_tds:
                df["TDS_saturation_flag"] = (df["TDS (ppm)"] >= 990.0).astype(float)
                df["TDS_clipped_lag1"] = df["TDS (ppm)"].clip(0.0, 1000.0).shift(1)
                if has_ec:
                    df["TDS_EC_ratio_lag1"] = (df["TDS (ppm)"].clip(0.0, 1000.0) / (df["EC (µS/cm)"] + 1e-2)).shift(1)

            # EC25 Standard (Specific Conductance temperature-compensated to 25°C)
            water_temp_series = df["Suhu Air (C)"] if has_suhu else (df["sea_water_temp_copernicus"] if has_marine_temp else None)
            if has_ec and water_temp_series is not None:
                temp_diff = water_temp_series.clip(5.0, 45.0) - 25.0
                df["EC25_standard"] = df["EC (µS/cm)"] / (1.0 + 0.0191 * temp_diff)
                df["EC25_standard_lag1"] = df["EC25_standard"].shift(1)

            # Tidal Advection Salt Flux Proxy
            active_tide_series = df["Pasang Surut (cm)"] if has_tide else (df["tide_avg_copernicus"] if has_marine_tide else None)
            active_sal_series = df["Salinitas (ppt)"] if has_sal else (df["salinitas_copernicus"] if has_marine_sal else None)
            if active_tide_series is not None and active_sal_series is not None:
                df["salt_flux_proxy"] = (active_tide_series - active_tide_series.shift(1)) * active_sal_series

        # --- H. Turbidity: Log-Transformation, Tidal Shear, & Wind-Wave Energy ---
        has_turb = "Turbidity (NTU)" in df.columns and (df["Turbidity (NTU)"].notna().sum() > 5)
        if any(term in str(self.variable) for term in ["Turbidity", "Kekeruhan"]) or has_turb:
            if has_turb:
                df["Turbidity_log10"] = np.log10(df["Turbidity (NTU)"].clip(lower=0.0) + 1.0)
                for i in range(1, 11):
                    df[f"Turbidity_log10_lag{i}"] = df["Turbidity_log10"].shift(i)
                df["Turbidity_log10_roll_mean3d"] = df["Turbidity_log10"].rolling(3, min_periods=1).mean()
                df["Turbidity_log10_roll_mean7d"] = df["Turbidity_log10"].rolling(7, min_periods=1).mean()
            if has_marine_tide:
                df["tide_shear_proxy"] = np.abs(df["tide_avg_copernicus"].diff())
            if has_tide:
                df["insitu_tide_shear_proxy"] = np.abs(df["Pasang Surut (cm)"].diff())
                df["shear_stress_proxy"] = (df["Pasang Surut (cm)"] - df["Pasang Surut (cm)"].shift(1)) ** 2
            elif has_marine_tide:
                df["shear_stress_proxy"] = (df["tide_avg_copernicus"] - df["tide_avg_copernicus"].shift(1)) ** 2

            if "Kecepatan Angin (m/s)" in df.columns:
                df["wind_shear_energy"] = df["Kecepatan Angin (m/s)"] ** 2
                df["wind_shear_energy_roll3d"] = df["wind_shear_energy"].rolling(3, min_periods=1).mean()
                rain_col = "Curah Hujan (mm/hari)" if "Curah Hujan (mm/hari)" in df.columns else None
                if rain_col and f"{rain_col}_roll_sum3d" in df.columns:
                    df["sediment_runoff_index3d"] = df[f"{rain_col}_roll_sum3d"] * (1.0 + df["wind_shear_energy"] / 10.0)

        # --- I. Multi-AWS Watershed Loading, Superposition, Cross-Station Coupling & Pekalongan Batik Physics ---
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

        # Cross-Station Estuarine Coupling (shifted by 1 day to prevent leakage)
        peer_list = ["AWQ1", "AWQ2"] if self.awq_station in ["AWQ1", "AWQ2"] else ["AWQ1", "AWQ2", "AWQ3"]
        for peer_awq in peer_list:
            if peer_awq == self.awq_station:
                continue
            for p_var in ["Pasang Surut (cm)", "DO (mg/L)", "BOD5 (mg/L)", "COD (mg/L)", "Salinitas (ppt)", "EC (µS/cm)", "pH"]:
                p_col = f"peer_{peer_awq}_{p_var}"
                if p_col in df.columns and df[p_col].notna().sum() > 5:
                    s_peer = df[p_col].interpolate(method="linear").bfill().ffill()
                    df[f"cross_{peer_awq}_{p_var}_lag1"] = s_peer.shift(1)
                    df[f"cross_{peer_awq}_{p_var}_roll3d"] = s_peer.shift(1).rolling(3, min_periods=1).mean()
                    if p_var in df.columns and df[p_var].notna().sum() > 5:
                        df[f"diff_{peer_awq}_{p_var}_lag1"] = (df[p_var] - s_peer).shift(1)

        # Pekalongan Batik Waste Stoichiometry & Unionized H2S Toxicity
        if has_bod and has_cod:
            df["pekalongan_COD_BOD_ratio_lag1"] = (df["COD (mg/L)"] / (df["BOD5 (mg/L)"] + 0.1)).shift(1).clip(1.0, 15.0)
            df["pekalongan_chem_shock_flag"] = (
                (df["pekalongan_COD_BOD_ratio_lag1"] > 6.73) & (df["COD (mg/L)"].shift(1) > 130.0)
            ).astype(float)

        if has_ph:
            df["h2s_toxic_fraction_lag1"] = (1.0 / (1.0 + (10.0 ** (df["pH"].shift(1).clip(4.0, 11.0) - 7.0))))

        # Compound Flood Index (Watershed 3d Rain * Tidal Backwater Lock)
        tide_ref = df["Pasang Surut (cm)"] if has_tide else (df["tide_avg_copernicus"] if has_marine_tide else None)
        if tide_ref is not None:
            df["compound_flood_index"] = df["watershed_L_multi_sum3d"] * np.maximum(0.0, tide_ref.shift(1).fillna(0.0) + 20.0) / 20.0

        # Coastal Livestock THI Daily Index
        if "Suhu Udara (C)" in df.columns and "Kelembapan (%)" in df.columns:
            t_air = df["Suhu Udara (C)"].fillna(28.0)
            rh_air = df["Kelembapan (%)"].fillna(78.0)
            df["weather_thi_daily"] = (1.8 * t_air + 32.0) - ((0.55 - 0.0055 * rh_air) * (1.8 * t_air - 26.8))
            df["weather_thi_roll3d"] = df["weather_thi_daily"].rolling(3, min_periods=1).mean()

        # Drop raw peer_ columns so only lagged cross_ / diff_ features enter feature selection
        raw_peer_cols = [c for c in df.columns if c.startswith("peer_")]
        if raw_peer_cols:
            df = df.drop(columns=raw_peer_cols)

        # Drop rows with missing target or essential lags 1..7, fill lags 8..10 with ffill/bfill to preserve samples
        essential_lags = [f"{self.variable}_lag{i}" for i in range(1, 8)]
        cols_to_check = [col for col in essential_lags if col in df.columns]
        if self.variable in df.columns:
            cols_to_check.append(self.variable)
        df = df.dropna(subset=cols_to_check).reset_index(drop=True)

        # Impute forward/backward any remaining lag 8..10 NaNs if dataset is at start boundary
        for i in range(8, 11):
            col_l = f"{self.variable}_lag{i}"
            if col_l in df.columns:
                df[col_l] = df[col_l].bfill().ffill()

        # Impute missing values in engineered predictor features with forward-fill, backward-fill, then 0.0
        numeric_pred_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != self.variable]
        df[numeric_pred_cols] = df[numeric_pred_cols].ffill().bfill().fillna(0.0)

        return df

    def preprocess(self, awqs=pd.DataFrame(), weather_cols=None):
        """
        Execute full daily preprocessing pipeline and extract list of predictor features.

        Args:
            awqs (pd.DataFrame): Raw merged daily station dataset.
            weather_cols (list of str, optional): List of weather column names.

        Returns:
            tuple: A tuple `(df_processed, features)` where:
                - `df_processed` (pd.DataFrame): The feature-engineered daily DataFrame.
                - `features` (list of str): List of selected predictor column names including Copernicus physics features.
        """
        if weather_cols is None:
            weather_cols = []

        df_processed = self.prepare_multi_model_data(df=awqs, weather_cols=weather_cols)
        feature_keywords = [
            "lag", "sin", "cos", "roll", "tide_", "DO_", "ratio", "factor", 
            "tendency", "copernicus", "residual", "dilution", "zscaled", "gradient", 
            "theoretical", "shear", "wind_", "log10", "saturation", "EC_", "BOD_", "sediment",
            "flush", "dry_days", "hypoxia", "EC25", "flux",
            "watershed_", "AWS1_", "AWS2_", "AWS3_", "AWS4_", "rain_", "photo_",
            "cross_", "diff_", "pekalongan_", "h2s_", "compound_", "weather_"
        ]
        features = [
            col for col in df_processed.columns
            if any(kw in col for kw in feature_keywords) or (self.variable in col and col != self.variable)
        ]
        return df_processed, features
