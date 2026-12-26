"""
Data preprocessing module for feature engineering and data alignment.

This module provides the `DataPreprocessing` class to merge AWS weather records with AWQ water
quality records, perform cyclical timestamp encoding (sine/cosine transforms), compute lag features,
and create rolling statistics required for multi-model machine learning inputs.
"""

import sys
import os
import pandas as pd
import numpy as np
import pickle

from config import observation_raw_2, observation_raw_3

class DataPreprocessing:
    """
    Handles feature construction, merging of weather and water quality datasets,
    and dataset formatting for machine learning inference.

    This class reads cleaned observation CSV files for specified AWQ and AWS stations, converts timestamp
    information into cyclical features (sine and cosine transforms of the hour), merges the datasets on time,
    constructs lag features for target variables (up to 24 hours back), and calculates rolling statistics
    (6-hour and 24-hour means, 24-hour max) for weather predictors.

    Attributes:
        folder_input_awq (str): Path to directory containing AWQ data.
        folder_input_aws (str): Path to directory containing AWS data.
        awq_station (str): Identifier of target AWQ station (e.g., 'AWQ1').
        aws_station (str): Identifier of corresponding AWS station (e.g., 'AWS2').
        variable (str, optional): Target parameter name being processed.
    """
    def __init__(self, folder_input_awq=observation_raw_3, folder_input_aws=observation_raw_2, 
        awq_station=None, aws_station=None):
        """
        Initialize DataPreprocessing handler.

        Resolves relative paths for AWQ and AWS input directories relative to script path.

        Args:
            folder_input_awq (str, optional): Path to input AWQ directory. Defaults to observation_raw_3.
            folder_input_aws (str, optional): Path to input AWS directory. Defaults to observation_raw_2.
            awq_station (str, optional): Target AWQ station name (e.g., 'AWQ1').
            aws_station (str, optional): Corresponding AWS station name (e.g., 'AWS2').
        """
        self.folder_input_awq = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder_input_awq)
        self.folder_input_aws = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder_input_aws)

        self.awq_station = awq_station
        self.aws_station = aws_station

    def load_data(self, variable=None):
        """
        Load and align AWS and AWQ station CSV data with cyclical time features.

        Loads AWS weather observations and AWQ water quality observations, encodes the hour of day
        cyclically using sine and cosine components:
            sin_hour = sin(2 * pi * hour / 24)
            cos_hour = cos(2 * pi * hour / 24)
        And merges both datasets using a left join on timestamp ('Waktu') and cyclical hour columns.

        Args:
            variable (str, optional): Name of the water quality parameter being processed.

        Returns:
            pd.DataFrame: Merged DataFrame combining AWQ and AWS variables on matching timestamps.

        Raises:
            FileNotFoundError: If target CSV files for `awq_station` or `aws_station` do not exist.
        """
        self.variable = variable

        # AWS
        aws_df = pd.read_csv(f'{self.folder_input_aws}/{self.aws_station}.csv', parse_dates=['Time'])
        aws_df['Time'] = pd.to_datetime(aws_df['Time'], errors='coerce')
        aws_df['hour'] = aws_df['Time'].dt.hour
        aws_df['sin_hour'] = np.sin(2 * np.pi * aws_df['hour'] / 24)
        aws_df['cos_hour'] = np.cos(2 * np.pi * aws_df['hour'] / 24)
        aws_df = aws_df.rename(columns={'Time':'Waktu'}).drop(columns=['Unnamed: 0'], errors='ignore')

        # AWQ
        if 'SRGI' in self.awq_station:
            awq_df = pd.read_csv(f'{self.folder_input_awq}/{self.awq_station}.csv')
            awq_df = awq_df[['ts','PRS1']]
            awq_df['PRS1'] = awq_df['PRS1'] * 100
            awq_df['ts'] = pd.to_datetime(awq_df['ts']); awq_df = awq_df[awq_df['ts'].dt.minute==0]
            awq_df = awq_df.rename(columns={'ts':'Waktu', 'PRS1':'Pasang Surut (cm)'})
            awq_df['hour'] = awq_df['Waktu'].dt.hour
        else:
            awq_df = pd.read_csv(f'{self.folder_input_awq}/{self.awq_station}.csv', parse_dates=['Time'])
            awq_df['Time'] = pd.to_datetime(awq_df['Time'], errors='coerce')
            awq_df['hour'] = awq_df['Time'].dt.hour
        
        awq_df['sin_hour'] = np.sin(2 * np.pi * awq_df['hour'] / 24)
        awq_df['cos_hour'] = np.cos(2 * np.pi * awq_df['hour'] / 24)
        awq_df = awq_df.rename(columns={'Time':'Waktu'}).drop(columns=['Unnamed: 0'], errors='ignore')

        # Live sensor saturation / flatline rail guard (matching Stage 1 QC thresholds)
        if 'DO (mg/L)' in awq_df.columns:
            awq_df.loc[(awq_df['DO (mg/L)'] >= 19.5) | (awq_df['DO (mg/L)'] <= 0.05), 'DO (mg/L)'] = np.nan
        if 'BOD5 (mg/L)' in awq_df.columns:
            awq_df.loc[awq_df['BOD5 (mg/L)'] <= 0.05, 'BOD5 (mg/L)'] = np.nan
        if 'COD (mg/L)' in awq_df.columns:
            awq_df.loc[awq_df['COD (mg/L)'] <= 0.05, 'COD (mg/L)'] = np.nan

        # Auto-backfill from CLEAN_DATASET if ZCRA live window has 100% NaN for target variable (e.g. AWQ3 offline or flatlined sensor)
        clean_hist_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "AWQM_MODEL_TRAINING_AUTOMATIC", "_1_DATA_QC", "CLEAN_DATASET")
        clean_awq_path = os.path.join(clean_hist_dir, f"{self.awq_station}.csv")
        if os.path.exists(clean_awq_path):
            try:
                hist_df = None
                for c_col in [c for c in awq_df.columns if c not in ['Waktu', 'hour', 'sin_hour', 'cos_hour']]:
                    if awq_df[c_col].isna().any():
                        if awq_df[c_col].notna().sum() >= 6:
                            awq_df[c_col] = awq_df[c_col].interpolate(method='linear').bfill().ffill()
                        if awq_df[c_col].isna().any():
                            if hist_df is None:
                                hist_df = pd.read_csv(clean_awq_path)
                                t_c = 'Time' if 'Time' in hist_df.columns else 'Waktu'
                                hist_df[t_c] = pd.to_datetime(hist_df[t_c], errors='coerce')
                                hist_df['hour'] = hist_df[t_c].dt.hour
                            if c_col in hist_df.columns and hist_df[c_col].notna().sum() > 0:
                                valid_tail = hist_df.dropna(subset=[c_col]).tail(72)
                                hourly_profile = valid_tail.groupby('hour')[c_col].median().to_dict()
                                overall_med = float(valid_tail[c_col].median())
                                profile_series = awq_df['hour'].map(lambda h: hourly_profile.get(h, overall_med))
                                awq_df[c_col] = awq_df[c_col].fillna(profile_series).bfill().ffill()
            except Exception:
                pass

        awqs = pd.merge(awq_df, aws_df, on=['Waktu', 'sin_hour', 'cos_hour'], how='left')

        # =========================================================================
        # MULTI-AWS WATERSHED INTEGRATION (AWS1 Krapyak, AWS2 Jeruksari, AWS3 Jolotigo, AWS4 Simego)
        # =========================================================================
        for stn_id in ['AWS1', 'AWS2', 'AWS3', 'AWS4']:
            stn_path = os.path.join(self.folder_input_aws, f'{stn_id}.csv')
            if os.path.exists(stn_path):
                try:
                    s_df = pd.read_csv(stn_path)
                    t_col = 'Time' if 'Time' in s_df.columns else ('Waktu' if 'Waktu' in s_df.columns else None)
                    if t_col and 'Curah Hujan (mm/jam)' in s_df.columns:
                        s_df['Waktu'] = pd.to_datetime(s_df[t_col], errors='coerce')
                        s_sub = s_df[['Waktu', 'Curah Hujan (mm/jam)']].dropna(subset=['Waktu']).drop_duplicates(subset=['Waktu'])
                        s_sub = s_sub.rename(columns={'Curah Hujan (mm/jam)': f'{stn_id}_rain_mm_h'})
                        awqs = pd.merge(awqs, s_sub, on='Waktu', how='left')
                except Exception:
                    pass

        # =========================================================================
        # CROSS-STATION AWQ HYDRODYNAMIC COUPLING (AWQ1 <-> AWQ2 <-> AWQ3)
        # =========================================================================
        for peer_awq in ['AWQ1', 'AWQ2', 'AWQ3']:
            if peer_awq == self.awq_station:
                continue
            peer_path = os.path.join(self.folder_input_awq, f'{peer_awq}.csv')
            if not os.path.exists(peer_path):
                peer_path = os.path.join(self.folder_input_aws, f'{peer_awq}.csv')
            if os.path.exists(peer_path):
                try:
                    p_df = pd.read_csv(peer_path)
                    t_col = 'Time' if 'Time' in p_df.columns else ('Waktu' if 'Waktu' in p_df.columns else None)
                    if t_col:
                        p_df['Waktu'] = pd.to_datetime(p_df[t_col], errors='coerce')
                        keep_cols = ['Waktu']
                        rename_peer = {}
                        for p_var, short_k in [
                            ('DO (mg/L)', 'DO'),
                            ('BOD5 (mg/L)', 'BOD5'),
                            ('COD (mg/L)', 'COD'),
                            ('Salinitas (ppt)', 'Salinitas'),
                            ('EC (µS/cm)', 'EC'),
                            ('Suhu Air (C)', 'Suhu_Air'),
                            ('Pasang Surut (cm)', 'Tide'),
                        ]:
                            if p_var in p_df.columns:
                                keep_cols.append(p_var)
                                rename_peer[p_var] = f'peer_{peer_awq}_{short_k}'
                        if len(keep_cols) > 1:
                            p_sub = p_df[keep_cols].dropna(subset=['Waktu']).drop_duplicates(subset=['Waktu']).rename(columns=rename_peer)
                            awqs = pd.merge(awqs, p_sub, on='Waktu', how='left')
                except Exception:
                    pass

        # Copernicus Marine Hourly Integration
        marine_filename = "MARINE_AWQ3.csv" if self.awq_station == "AWQ3" else "MARINE_AWQ1_AWQ2.csv"
        marine_path = None
        for candidate_dir in [
            self.folder_input_awq,
            os.path.join(os.path.dirname(__file__), "obs_raw_3"),
            os.path.join(os.path.dirname(os.path.dirname(__file__)), "AWQM_MODEL_TRAINING_AUTOMATIC", "_1_DATA_QC", "CLEAN_DATASET"),
            os.path.join(os.path.dirname(os.path.dirname(__file__)), "AWQM_MODEL_TRAINING_AUTOMATIC", "_0_DATA_RETRIEVAL", "DATASET_V0"),
        ]:
            p = os.path.join(candidate_dir, marine_filename)
            if os.path.exists(p):
                marine_path = p
                break

        if marine_path and os.path.exists(marine_path):
            try:
                marine_df = pd.read_csv(marine_path)
                time_col = "Time" if "Time" in marine_df.columns else "time"
                marine_df["Waktu"] = pd.to_datetime(marine_df[time_col], errors="coerce")
                marine_cols = ["Waktu"]
                rename_map = {}
                if "salinitas" in marine_df.columns:
                    rename_map["salinitas"] = "cop_salinitas"
                    marine_cols.append("cop_salinitas")
                if "sea_water_temp" in marine_df.columns:
                    rename_map["sea_water_temp"] = "cop_sea_water_temp"
                    marine_cols.append("cop_sea_water_temp")
                if "ocean_tide" in marine_df.columns:
                    rename_map["ocean_tide"] = "cop_ocean_tide"
                    marine_cols.append("cop_ocean_tide")

                marine_df = marine_df.rename(columns=rename_map)[marine_cols].drop_duplicates(subset=["Waktu"])
                awqs = pd.merge(awqs, marine_df, on="Waktu", how="left")

                # If live timestamps are newer than marine archive, backfill using latest 24h diurnal marine cycle
                for m_col in [c for c in marine_cols if c != "Waktu"]:
                    if m_col in awqs.columns and awqs[m_col].notna().sum() == 0:
                        m_tail = marine_df.dropna(subset=[m_col]).tail(48).copy()
                        if not m_tail.empty:
                            m_tail["_h"] = m_tail["Waktu"].dt.hour
                            h_map = m_tail.groupby("_h")[m_col].mean().to_dict()
                            m_med = float(m_tail[m_col].mean())
                            awqs[m_col] = awqs["Waktu"].dt.hour.map(lambda h: h_map.get(h, m_med))
            except Exception as e:
                pass

        return awqs
  
    def prepare_multi_model_data(self, df=pd.DataFrame(), weather_cols=[None]):
        """
        Generate lag features, rolling mean/max statistics, and cyclical features for machine learning models.

        Constructs:
        - Cyclical time features: hour_sin, hour_cos.
        - Lags 1 to 24 for `self.variable`: `{variable}_lag1` ... `{variable}_lag24`.
        - 6-hour and 24-hour rolling means for `self.variable`, air temperature, and solar radiation.
        - 24-hour rolling max and mean for specified weather predictors.
        - Rows containing NaN values across engineered feature columns are dropped.

        Args:
            df (pd.DataFrame): Input merged dataset from `load_data`.
            weather_cols (list of str): List of weather parameter column names for rolling feature generation.

        Returns:
            pd.DataFrame: Preprocessed DataFrame with feature engineering columns and incomplete NaN rows removed.
        """
        df = df.copy()
        df['Waktu'] = pd.to_datetime(df['Waktu'])
        df = df.sort_values('Waktu')

        # Cyclical time features
        df['hour_sin'] = np.sin(2 * np.pi * df['Waktu'].dt.hour / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['Waktu'].dt.hour / 24)

        # Autoregressive lags for target variable
        for i in range(1, 25):
            df[f'{self.variable}_lag{i}'] = df[self.variable].shift(i)

        # Pilar 1: 24-hour diurnal differencing
        df[f'{self.variable}_diff24h'] = df[self.variable].shift(1) - df[self.variable].shift(25)

        df[f'{self.variable}_roll_mean6h'] = df[self.variable].rolling(window=6, min_periods=1).mean()
        df[f'{self.variable}_roll_mean24'] = df[self.variable].rolling(window=24, min_periods=1).mean()

        # Weather rolling statistics
        for col in ['Suhu Udara (C)', 'Radiasi Matahari (W/m2)']:
            if col in df.columns:
                df[f'{col}_roll_mean6h'] = df[col].rolling(window=6, min_periods=1).mean()
                df[f'{col}_roll_mean24'] = df[col].rolling(window=24, min_periods=1).mean()

        for col in weather_cols:
            if col in df.columns:
                df[f'{col}_roll_max24'] = df[col].rolling(window=24, min_periods=1).max()
                if col != 'Curah Hujan (mm/jam)':
                    df[f'{col}_roll_mean24'] = df[col].rolling(window=24, min_periods=1).mean()

        # Pilar 1: Interaksi radiasi matahari dengan sudut fase diurnal
        rad_col = "Radiasi Matahari (W/m2)" if "Radiasi Matahari (W/m2)" in df.columns else None
        if rad_col:
            df["solar_diurnal_flux"] = df[rad_col] * df["hour_sin"]

        # =========================================================================
        # POINT 4: Astronomical Harmonic Tidal Features (M2, S2, K1 Constituents)
        # =========================================================================
        epoch_ref = pd.Timestamp('2025-01-01 00:00:00')
        elapsed_hours = (df['Waktu'] - epoch_ref).dt.total_seconds() / 3600.0

        # M2 (Principal Lunar Semidiurnal, period = 12.4206012 h)
        df['tide_M2_sin'] = np.sin(2 * np.pi * elapsed_hours / 12.4206012)
        df['tide_M2_cos'] = np.cos(2 * np.pi * elapsed_hours / 12.4206012)

        # S2 (Principal Solar Semidiurnal, period = 12.0000000 h)
        df['tide_S2_sin'] = np.sin(2 * np.pi * elapsed_hours / 12.0)
        df['tide_S2_cos'] = np.cos(2 * np.pi * elapsed_hours / 12.0)

        # K1 (Lunar Diurnal, period = 23.9344721 h)
        df['tide_K1_sin'] = np.sin(2 * np.pi * elapsed_hours / 23.9344721)
        df['tide_K1_cos'] = np.cos(2 * np.pi * elapsed_hours / 23.9344721)

        # Tidal velocity / tendency (hanya jika sensor pasang surut aktif)
        has_tide = 'Pasang Surut (cm)' in df.columns and (df['Pasang Surut (cm)'].notna().sum() > 5)
        if has_tide:
            df['tide_tendency_1h'] = df['Pasang Surut (cm)'] - df['Pasang Surut (cm)'].shift(1)
            df['tide_tendency_3h'] = df['Pasang Surut (cm)'] - df['Pasang Surut (cm)'].shift(3)

        # =========================================================================
        # POINT 3: Cross-Covariates Physics-Informed Features
        # =========================================================================
        has_suhu = 'Suhu Air (C)' in df.columns and (df['Suhu Air (C)'].notna().sum() > 5)
        has_sal = 'Salinitas (ppt)' in df.columns and (df['Salinitas (ppt)'].notna().sum() > 5)
        has_do = 'DO (mg/L)' in df.columns and (df['DO (mg/L)'].notna().sum() > 5)
        has_ec = 'EC (µS/cm)' in df.columns and (df['EC (µS/cm)'].notna().sum() > 5)
        has_tds = 'TDS (ppm)' in df.columns and (df['TDS (ppm)'].notna().sum() > 5)

        # 1. DO: Coupling dengan Suhu Air, Salinitas & Theoretical DO Saturation
        if 'DO' in str(self.variable):
            if has_suhu:
                temp_c = df['Suhu Air (C)'].clip(5.0, 45.0)
                sal_ppt = df['Salinitas (ppt)'].clip(0.0, 50.0) if has_sal else 0.0
                # Garcia-Gordon (1992) equation for DO saturation (mg/L)
                t_s = np.log((298.15 - temp_c) / (273.15 + temp_c))
                ln_dosat = (2.00907 + 3.22014 * t_s + 4.05010 * (t_s**2) + 4.94457 * (t_s**3)
                            - 0.256847 * (t_s**4) + 3.88767 * (t_s**5)
                            - sal_ppt * (0.00624523 + 0.00737614 * t_s + 0.0103410 * (t_s**2)))
                df['DO_sat_theoretical'] = np.exp(ln_dosat)
                df['DO_deficit'] = df['DO_sat_theoretical'] - df[self.variable]
                df['DO_saturation_ratio'] = df[self.variable] / (df['DO_sat_theoretical'] + 1e-4)
                df['Suhu_Air_lag1'] = df['Suhu Air (C)'].shift(1)
                df['Suhu_Air_lag2'] = df['Suhu Air (C)'].shift(2)
                df['Suhu_Air_roll_mean6h'] = df['Suhu Air (C)'].rolling(window=6, min_periods=1).mean()
            if has_sal:
                df['Salinitas_lag1'] = df['Salinitas (ppt)'].shift(1)

        # 2. Salinitas, EC, TDS: Coupling dengan Pasang Surut & Ionic Ratios
        if any(term in str(self.variable) for term in ['Salinitas', 'EC', 'TDS']):
            if has_tide:
                df['Pasang_Surut_lag1'] = df['Pasang Surut (cm)'].shift(1)
                df['Pasang_Surut_lag2'] = df['Pasang Surut (cm)'].shift(2)
                df['Pasang_Surut_lag6'] = df['Pasang Surut (cm)'].shift(6)
                df['Pasang_Surut_roll_mean6h'] = df['Pasang Surut (cm)'].rolling(window=6, min_periods=1).mean()
            if has_ec and has_tds:
                df['TDS_EC_ratio'] = df['TDS (ppm)'] / (df['EC (µS/cm)'] + 1e-2)

        # 3. BOD5 & COD: Microbial decomposition kinetics with DO & Temperature
        if any(term in str(self.variable) for term in ['BOD', 'COD']):
            if has_do:
                df['DO_lag1'] = df['DO (mg/L)'].shift(1)
                df['DO_roll_mean6h'] = df['DO (mg/L)'].rolling(window=6, min_periods=1).mean()
            if has_suhu:
                # Arrhenius biochemical reaction multiplier (base 20 C)
                df['bio_temp_factor'] = 1.047 ** (df['Suhu Air (C)'].clip(5.0, 45.0) - 20.0)

        # 4. Copernicus Marine Hourly Physics & Tide Features
        if 'cop_ocean_tide' not in df.columns or df['cop_ocean_tide'].notna().sum() == 0:
            df['cop_ocean_tide'] = df['Pasang Surut (cm)'].fillna(0.0) if 'Pasang Surut (cm)' in df.columns else 0.0
        for lag_i in [1, 2, 3, 6, 12]:
            df[f'cop_ocean_tide_lag{lag_i}'] = df['cop_ocean_tide'].shift(lag_i)
        df['cop_tide_tendency_1h'] = df['cop_ocean_tide'] - df['cop_ocean_tide'].shift(1)
        df['cop_tide_tendency_3h'] = df['cop_ocean_tide'] - df['cop_ocean_tide'].shift(3)

        if 'cop_sea_water_temp' not in df.columns or df['cop_sea_water_temp'].notna().sum() == 0:
            df['cop_sea_water_temp'] = df['Suhu Air (C)'].fillna(29.5) if 'Suhu Air (C)' in df.columns else 29.5
        for lag_i in [1, 2, 6]:
            df[f'cop_sea_water_temp_lag{lag_i}'] = df['cop_sea_water_temp'].shift(lag_i)

        if 'cop_salinitas' not in df.columns or df['cop_salinitas'].notna().sum() == 0:
            df['cop_salinitas'] = df['Salinitas (ppt)'].fillna(28.0) if 'Salinitas (ppt)' in df.columns else 28.0
        for lag_i in [1, 2, 6]:
            df[f'cop_salinitas_lag{lag_i}'] = df['cop_salinitas'].shift(lag_i)

        t_c = df['cop_sea_water_temp'].fillna(29.5).clip(5.0, 45.0)
        s_ppt = df['cop_salinitas'].fillna(28.0).clip(0.0, 50.0)
        t_s_cop = np.log((298.15 - t_c) / (273.15 + t_c))
        ln_dosat_cop = (2.00907 + 3.22014 * t_s_cop + 4.05010 * (t_s_cop**2) + 4.94457 * (t_s_cop**3)
                        - 0.256847 * (t_s_cop**4) + 3.88767 * (t_s_cop**5)
                        - s_ppt * (0.00624523 + 0.00737614 * t_s_cop + 0.0103410 * (t_s_cop**2)))
        df['cop_DO_sat_theoretical'] = np.exp(ln_dosat_cop)

        # =========================================================================
        # POINT 5: ADVANCED DOMAIN-INFORMED ENVIRONMENTAL COUPLING FEATURES
        # =========================================================================
        # A. COD & BOD5: First-Flush Rainfall & Organic Runoff Loading
        rain_col = 'Curah Hujan (mm/jam)' if 'Curah Hujan (mm/jam)' in df.columns else None
        if rain_col:
            rain_series = df[rain_col].fillna(0.0)
            df['rain_accum_3h'] = rain_series.rolling(window=3, min_periods=1).sum()
            df['rain_accum_6h'] = rain_series.rolling(window=6, min_periods=1).sum()
            df['rain_accum_24h'] = rain_series.rolling(window=24, min_periods=1).sum()

            # Consecutive dry hours before rain & First-Flush index
            is_dry = (rain_series < 0.1).astype(int)
            dry_groups = (~is_dry.astype(bool)).cumsum()
            dry_hours = is_dry.groupby(dry_groups).cumsum().shift(1).fillna(0).clip(0, 72)
            df['first_flush_index'] = rain_series * dry_hours

        # B. pH & DO: Diurnal Solar Integral & Photosynthesis/Respiration Phase
        rad_col = 'Radiasi Matahari (W/m2)' if 'Radiasi Matahari (W/m2)' in df.columns else None
        if rad_col:
            rad_series = df[rad_col].fillna(0.0)
            df['solar_radiation_integral_today'] = rad_series.groupby(df['Waktu'].dt.date).cumsum()
            is_daylight_sun = (df['Waktu'].dt.hour >= 6) & (df['Waktu'].dt.hour < 18) & (rad_series > 20.0)
            df['photo_respiration_phase'] = np.where(is_daylight_sun, 1.0, -1.0)

        if has_do:
            df['hypoxia_risk_flag'] = (df['DO (mg/L)'] < 3.0).astype(float)
            if 'DO_sat_theoretical' in df.columns:
                df['DO_saturation_ratio'] = df['DO (mg/L)'] / (df['DO_sat_theoretical'] + 1e-4)

        # C. Turbidity: Tidal Velocity Shear Stress & Wind Resuspension
        active_tide = None
        if has_tide:
            active_tide = df['Pasang Surut (cm)']
        elif 'cop_ocean_tide' in df.columns and df['cop_ocean_tide'].notna().sum() > 5:
            active_tide = df['cop_ocean_tide']

        if active_tide is not None:
            df['abs_tide_velocity'] = (active_tide - active_tide.shift(1)).abs()
            df['shear_stress_proxy'] = df['abs_tide_velocity'] ** 2

        wind_col = None
        for w_candidate in ['Kecepatan Angin (m/s)', 'Kecapatan Angin (m/s)']:
            if w_candidate in df.columns:
                wind_col = w_candidate
                break
        if wind_col:
            df['wind_shear_stress'] = df[wind_col].clip(0.0, 30.0) ** 2

        # D. EC & TDS: Specific Conductance EC25 (Temperature Compensated) & Salt Flux
        water_temp_series = None
        if has_suhu:
            water_temp_series = df['Suhu Air (C)']
        elif 'cop_sea_water_temp' in df.columns and df['cop_sea_water_temp'].notna().sum() > 5:
            water_temp_series = df['cop_sea_water_temp']

        if has_ec and water_temp_series is not None:
            temp_diff = water_temp_series.clip(5.0, 45.0) - 25.0
            df['EC25_standard'] = df['EC (µS/cm)'] / (1.0 + 0.0191 * temp_diff)

        active_sal = None
        if has_sal:
            active_sal = df['Salinitas (ppt)']
        elif 'cop_salinitas' in df.columns and df['cop_salinitas'].notna().sum() > 5:
            active_sal = df['cop_salinitas']

        if active_tide is not None and active_sal is not None:
            tide_diff = active_tide - active_tide.shift(1)
            df['salt_flux_proxy'] = tide_diff * active_sal

        # =========================================================================
        # POINT 6: WATERSHED SUPERPOSITION (AWS 1-4), INTRADAY DURATION TIPPING POINT
        #          (D_rain >= 4h), CROSS-STATION AWQ COUPLING & H2S STOICHIOMETRY
        # =========================================================================
        # E1. Consecutive Rain Duration (D_rain) & Non-Linear Tipping Penalty (>= 4h)
        if rain_col and df[rain_col].notna().sum() > 0:
            is_raining = (df[rain_col].fillna(0.0) >= 1.0).astype(int)
            rain_groups = (~is_raining.astype(bool)).cumsum()
            df['rain_consecutive_hours'] = is_raining.groupby(rain_groups).cumsum().clip(0, 24)
            df['rain_duration_penalty'] = 0.45 * np.maximum(0.0, df['rain_consecutive_hours'] - 3.0)

        # E2. Effective Sunshine Duration (D_sun) & Photosynthetic Blackout (< 5h)
        if rad_col and df[rad_col].notna().sum() > 0:
            is_bright_sun = ((df['Waktu'].dt.hour >= 6) & (df['Waktu'].dt.hour <= 17) & (df[rad_col].fillna(0.0) > 120.0)).astype(float)
            df['solar_sunshine_hours_today'] = is_bright_sun.groupby(df['Waktu'].dt.date).cumsum()
            df['photo_blackout_risk'] = (df['solar_sunshine_hours_today'] < 5.0).astype(float)

        # E3. Coastal Livestock Heat Stress Index (THI)
        if 'Suhu Udara (C)' in df.columns and 'Kelembapan (%)' in df.columns:
            t_air = df['Suhu Udara (C)'].fillna(28.0)
            rh_air = df['Kelembapan (%)'].fillna(75.0)
            df['weather_thi_index'] = 0.8 * t_air + (rh_air / 100.0) * (t_air - 14.4) + 46.4

        # E4. Multi-Site Watershed Rain Transit Lags & Superposition (AWS1..AWS4)
        r1 = df['AWS1_rain_mm_h'].fillna(0.0) if 'AWS1_rain_mm_h' in df.columns else pd.Series(0.0, index=df.index)
        r2 = df['AWS2_rain_mm_h'].fillna(0.0) if 'AWS2_rain_mm_h' in df.columns else pd.Series(0.0, index=df.index)
        r3 = df['AWS3_rain_mm_h'].fillna(0.0) if 'AWS3_rain_mm_h' in df.columns else pd.Series(0.0, index=df.index)
        r4 = df['AWS4_rain_mm_h'].fillna(0.0) if 'AWS4_rain_mm_h' in df.columns else pd.Series(0.0, index=df.index)

        # Kinematic transit windows per elevation zone (ANALYZE_CH_AWQ Section II)
        df['accum_rain_coastal_lag6_12h'] = ((r1 + r2) * 0.5).shift(6).rolling(7, min_periods=1).sum().fillna(0.0)
        df['accum_rain_jolotigo_lag10_15h'] = r3.shift(10).rolling(6, min_periods=1).sum().fillna(0.0)
        df['accum_rain_simego_lag12_17h'] = r4.shift(12).rolling(6, min_periods=1).sum().fillna(0.0)

        # Weighted Multi-Site Pollutant Load (L_multi) & Bimodal Superposition Factor (Phi_multi)
        l1 = 0.045 * r1.rolling(12, min_periods=1).max() + 0.015 * r1.rolling(12, min_periods=1).sum()
        l2 = 0.045 * r2.rolling(12, min_periods=1).max() + 0.015 * r2.rolling(12, min_periods=1).sum()
        l3 = 0.045 * r3.rolling(16, min_periods=1).max() + 0.015 * r3.rolling(16, min_periods=1).sum()
        l4 = 0.045 * r4.rolling(18, min_periods=1).max() + 0.015 * r4.rolling(18, min_periods=1).sum()

        if self.awq_station == 'AWQ3':
            df['watershed_L_multi'] = (0.35 * l1 + 0.25 * l4 + 0.25 * l3 + 0.15 * l2).fillna(0.0)
        else:
            df['watershed_L_multi'] = (0.35 * l2 + 0.30 * l3 + 0.20 * l4 + 0.15 * l1).fillna(0.0)

        up_act = ((r3.rolling(16, min_periods=1).sum() >= 5.0) | (r4.rolling(18, min_periods=1).sum() >= 5.0))
        co_act = ((r1.rolling(12, min_periods=1).sum() >= 5.0) | (r2.rolling(12, min_periods=1).sum() >= 5.0))
        df['watershed_Phi_factor'] = np.where(up_act & co_act, 1.65, np.where(up_act | co_act, 1.00, 0.75))
        df['watershed_superposition_flux'] = df['watershed_L_multi'] * df['watershed_Phi_factor']

        # E5. Cross-Station AWQ Hydrodynamic Propagation Features (ANALYZE_CH_AWQ Section III)
        if 'peer_AWQ1_BOD5' in df.columns:
            df['cross_AWQ1_BOD5_lag3'] = df['peer_AWQ1_BOD5'].shift(3)
        if 'peer_AWQ1_COD' in df.columns:
            df['cross_AWQ1_COD_lag3'] = df['peer_AWQ1_COD'].shift(3)
        if 'peer_AWQ1_DO' in df.columns:
            df['cross_AWQ1_DO_lag1'] = df['peer_AWQ1_DO'].shift(1)
            df['cross_AWQ1_DO_lag12'] = df['peer_AWQ1_DO'].shift(12)
            if has_do:
                df['diff_DO_AWQ1_self_lag1'] = (df['peer_AWQ1_DO'] - df['DO (mg/L)']).shift(1)
        if 'peer_AWQ1_Salinitas' in df.columns:
            df['cross_AWQ1_Sal_lag1'] = df['peer_AWQ1_Salinitas'].shift(1)
            df['cross_AWQ1_Sal_lag4'] = df['peer_AWQ1_Salinitas'].shift(4)
        if 'peer_AWQ2_DO' in df.columns:
            df['cross_AWQ2_DO_lag1'] = df['peer_AWQ2_DO'].shift(1)

        # E6. Pekalongan Batik Waste Ratio & Toxic Un-ionized H2S Fraction
        if 'BOD5 (mg/L)' in df.columns and 'COD (mg/L)' in df.columns:
            df['pekalongan_COD_BOD_ratio_lag1'] = (df['COD (mg/L)'] / (df['BOD5 (mg/L)'] + 0.1)).shift(1).clip(1.0, 15.0)
        if 'pH' in df.columns:
            df['h2s_toxic_fraction_lag1'] = (1.0 / (1.0 + (10.0 ** (df['pH'].clip(4.0, 11.0) - 7.0)))).shift(1)
            if has_do:
                df['h2s_lethality_factor_lag1'] = df['h2s_toxic_fraction_lag1'] * (df['DO (mg/L)'].shift(1) < 1.5).astype(float)

        # Drop rows where target variable or its direct autoregressive lags are missing
        target_lag_cols = [self.variable] + [f'{self.variable}_lag{i}' for i in range(1, 25)]
        target_lag_cols = [c for c in target_lag_cols if c in df.columns]
        df = df.dropna(subset=target_lag_cols)

        # Impute missing values in engineered predictor features with forward-fill then 0.0
        numeric_pred_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != self.variable]
        df[numeric_pred_cols] = df[numeric_pred_cols].ffill().bfill().fillna(0.0)
        return df
    
    def preprocess(self, awqs=pd.DataFrame(), weather_cols=[None]):
        """
        Execute full preprocessing pipeline and extract list of predictor features.

        Calls `prepare_multi_model_data` and filters column names to return engineered predictor features
        matching lag, sine/cosine, rolling, tidal harmonics, and cross-covariate patterns.

        Args:
            awqs (pd.DataFrame): Raw merged station dataset.
            weather_cols (list of str): List of weather column names.

        Returns:
            tuple: A tuple `(df_processed, features)` where:
                - `df_processed` (pd.DataFrame): The feature-engineered DataFrame.
                - `features` (list of str): List of selected predictor column names.
        """
        df_processed = self.prepare_multi_model_data(df=awqs, weather_cols=weather_cols)
        feature_keywords = [
            'lag', 'sin', 'cos', 'roll', 'tide_', 'DO_', 'ratio', 'factor',
            'tendency', 'cop_', 'accum_', 'flush', 'solar_', 'photo_', 'hypoxia',
            'velocity', 'shear', 'EC25', 'flux', 'diff24h', 'watershed_', 'cross_',
            'rain_consecutive', 'rain_duration', 'weather_thi', 'h2s_'
        ]
        features = [
            col for col in df_processed.columns
            if any(kw in col for kw in feature_keywords) or (self.variable in col and col != self.variable)
        ]
        return df_processed, features

    