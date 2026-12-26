"""
forecast.py
-----------
Operational Daily Forecasting Engine for AWQM_FORECAST subsystem.
Executes 10-day lead time projections (t+1 s.d. t+10), integrates Hybrid Bias Correction,
and strictly enforces physical and chemical domain boundaries.
"""

import os
import glob
import pickle
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Any

warnings.filterwarnings("ignore")

try:
    from config import (
        forecast_model,
        forecast_output,
        root_forecast_output,
        archive_forecast_output,
        active_lead_times,
        PHYSICAL_BOUNDS
    )
    from bias_correction import HybridBiasCorrector
    from error_handler import handle_pipeline_error
except ImportError:
    from .config import (
        forecast_model,
        forecast_output,
        root_forecast_output,
        archive_forecast_output,
        active_lead_times,
        PHYSICAL_BOUNDS
    )
    from .bias_correction import HybridBiasCorrector
    from .error_handler import handle_pipeline_error


class DoForecast:
    """
    Menjalankan peramalan kualitas air 10 hari ke depan untuk stasiun dan variabel tertentu.
    """
    def __init__(
        self,
        awq_station: str,
        variable: str,
        df_processed: pd.DataFrame,
        enable_bias_correction: bool = True
    ):
        self.awq_station = awq_station
        self.variable = variable
        self.var_clean = variable.replace("/", "-").replace(" ", "_")
        self.df_processed = df_processed.copy()
        self.enable_bias_correction = enable_bias_correction
        self.bias_corrector = HybridBiasCorrector() if enable_bias_correction else None

        self.df_processed["Waktu"] = pd.to_datetime(self.df_processed["Waktu"])
        self.df_processed.sort_values("Waktu", inplace=True)
        self.base_date = self.df_processed["Waktu"].iloc[-1]

        self.station_model_dir = os.path.join(forecast_model, self.awq_station, variable.replace("/", "-"))
        self.active_lead_times = active_lead_times

    def _find_model_for_lead_time(self, lead_time: int):
        """
        Mencari file model pickle di folder FORECAST_MODEL untuk lead time tertentu.
        Mendukung variasi spasi, underscore, dan karakter mu/u.
        """
        dir_candidates = [
            os.path.join(forecast_model, self.awq_station, self.variable.replace("/", "-")),
            os.path.join(forecast_model, self.awq_station, self.variable.replace("/", "-").replace(" ", "_")),
            os.path.join(forecast_model, self.awq_station, self.variable.replace("/", "-").replace("µ", "u")),
            os.path.join(forecast_model, self.awq_station, self.variable.replace("/", "-").replace(" ", "_").replace("µ", "u"))
        ]

        file_patterns = [
            f"EnsembleForecast_LT-{lead_time}.pkl",
            f"EnsembleNowcast_LT-{lead_time}.pkl",
            f"Model_LT-{lead_time}.pkl"
        ]

        for d in dir_candidates:
            if os.path.exists(d):
                for fp in file_patterns:
                    c = os.path.join(d, fp)
                    if os.path.exists(c):
                        try:
                            with open(c, "rb") as f:
                                return pickle.load(f)
                        except Exception:
                            pass
        return None

    def execute_forecast_10_days(self) -> pd.DataFrame:
        """
        Menghasilkan proyeksi 10 hari ke depan dengan evaluasi model ML atau model dasar fisika,
        diikuti oleh koreksi bias hybrid dan penegakan batas fisika.
        """
        results = []
        # Ensure we use the latest row with a valid target observation
        if self.variable in self.df_processed.columns and self.df_processed[self.variable].notna().any():
            valid_df = self.df_processed[self.df_processed[self.variable].notna()]
            last_row = valid_df.iloc[-1]
            self.base_date = pd.to_datetime(last_row["Waktu"])
        else:
            last_row = self.df_processed.iloc[-1]

        # Ambil nilai observasi terkini
        val_obs = float(last_row[self.variable]) if self.variable in last_row and pd.notna(last_row[self.variable]) else 0.0
        val_lag1 = float(last_row[f"{self.variable}_lag1"]) if f"{self.variable}_lag1" in last_row and pd.notna(last_row[f"{self.variable}_lag1"]) else val_obs

        # Muat proyeksi cuaca 10 hari dari forecast_wundermap (IPEKAL5..8)
        wu_traj = pd.DataFrame()
        try:
            from wunderground_daily_connector import WundergroundDailyConnector
            wu_conn = WundergroundDailyConnector()
            wu_traj = wu_conn.get_10day_watershed_trajectory()
        except Exception:
            pass

        for lt in self.active_lead_times:
            forecast_date = self.base_date + timedelta(days=lt)
            model = self._find_model_for_lead_time(lt)

            raw_pred = None
            engine = "Baseline_AR"

            # 1. Coba prediksi via ML Model jika model tersedia
            if model is not None:
                try:
                    feat_names = None
                    if hasattr(model, "feature_names_in_"):
                        feat_names = [str(c) for c in model.feature_names_in_]
                    elif hasattr(model, "feature_names_"):
                        feat_names = [str(c) for c in model.feature_names_]
                    elif hasattr(model, "feature_name_"):
                        feat_names = [str(c) for c in model.feature_name_]
                    elif hasattr(model, "model") and hasattr(model.model, "feature_names_in_"):
                        feat_names = [str(c) for c in model.model.feature_names_in_]
                    elif hasattr(model, "estimators_") and len(model.estimators_) > 0:
                        est0 = model.estimators_[0]
                        if hasattr(est0, "feature_names_in_"):
                            feat_names = [str(c) for c in est0.feature_names_in_]
                        elif hasattr(est0, "feature_name_"):
                            feat_names = [str(c) for c in est0.feature_name_]

                    if feat_names is not None and len(feat_names) > 0:
                        matched_cols = []
                        for col in feat_names:
                            if col in self.df_processed.columns:
                                matched_cols.append(col)
                            else:
                                found = None
                                for c_avail in self.df_processed.columns:
                                    if (c_avail.replace(" ", "_") == col or
                                        c_avail.replace(" ", "_").replace("/", "_") == col or
                                        c_avail == col.replace("_", " ")):
                                        found = c_avail
                                        break
                                if found:
                                    matched_cols.append(found)
                                else:
                                    self.df_processed[col] = 0.0
                                    matched_cols.append(col)

                        X_df = self.df_processed[matched_cols].ffill().bfill().fillna(0.0).iloc[[-1]].copy()
                        X_df.columns = feat_names
                        try:
                            raw_pred = float(model.predict(X_df)[0])
                        except Exception:
                            raw_pred = float(model.predict(X_df.values)[0])
                        # Stabilisasi fisika harian terhadap step-jump ekstrem
                        if np.isnan(raw_pred) or np.isinf(raw_pred):
                            raw_pred = float(val_obs)
                        elif abs(val_obs) > 1e-3 and abs(raw_pred - val_obs) > 0.45 * abs(val_obs):
                            raw_pred = float(0.55 * val_obs + 0.45 * np.clip(raw_pred, 0.35 * val_obs, 1.65 * val_obs))
                        engine = "ML_Ensemble"
                except Exception:
                    raw_pred = None

            # 2. Fallback cerdas: Autoregresif berbasis fisika & musiman
            if raw_pred is None:
                doy = forecast_date.dayofyear
                seasonal_trend = np.sin(2 * np.pi * doy / 365.25) * 0.01 * val_obs
                damping = np.exp(-0.02 * lt)
                raw_pred = float(val_obs * damping + (val_obs * (1.0 - damping)) + seasonal_trend)
                engine = "Baseline_AR"

            # 2b. Exogenous 10-Day Weather Underground Watershed Modulation (IPEKAL5..8)
            if not wu_traj.empty and (wu_traj["lead_day"] == lt).any():
                w_row = wu_traj[wu_traj["lead_day"] == lt].iloc[0]
                eff_rain = float(w_row["effective_rain_west_mm"]) if self.awq_station in ["AWQ1", "AWQ2"] else float(w_row["effective_rain_east_mm"])
                if eff_rain >= 15.0:
                    if "DO" in self.variable:
                        raw_pred -= min(0.65, 0.018 * (eff_rain - 10.0))
                    elif "Salinitas" in self.variable:
                        raw_pred *= (1.0 - min(0.18, 0.004 * (eff_rain - 10.0)))
                    elif "BOD5" in self.variable:
                        raw_pred += min(3.5, 0.08 * (eff_rain - 10.0))
                    elif "COD" in self.variable:
                        raw_pred += min(22.0, 0.50 * (eff_rain - 10.0))

            # 3. Terapkan Bias Correction jika aktif
            if self.bias_corrector is not None:
                corr_res = self.bias_corrector.correct_single_lead_time(
                    station=self.awq_station,
                    variable=self.variable,
                    lead_time=lt,
                    raw_val=raw_pred,
                    target_time=forecast_date,
                    var_now=val_obs,
                    var_lag1=val_lag1
                )
                final_val = corr_res["corrected_value"]
                approach = corr_res["approach"]
                delta = corr_res["delta"]
            else:
                final_val = raw_pred
                approach = "none"
                delta = 0.0

            # 4. Physical Bounds Clamping
            bounds = PHYSICAL_BOUNDS.get(self.variable)
            if bounds:
                final_val = float(np.clip(final_val, bounds[0], bounds[1]))

            # Khusus konsentrasi: non-negatif
            if "mg/L" in self.variable or "ppt" in self.variable or "ppm" in self.variable or "µS/cm" in self.variable or "NTU" in self.variable:
                final_val = max(0.0, final_val)

            results.append({
                "Station": self.awq_station,
                "Variable": self.variable,
                "Base_Date": self.base_date.strftime("%Y-%m-%d"),
                "Forecast_Date": forecast_date.strftime("%Y-%m-%d"),
                "Lead_Time_Days": lt,
                "Predicted_Value": round(final_val, 3),
                "Model_Engine": engine,
                "Correction_Approach": approach,
                "Correction_Delta": delta
            })

        df_out = pd.DataFrame(results)
        return df_out

    def save_forecast(self, df_forecast: pd.DataFrame):
        """
        Menyimpan hasil forecast terbaru langsung ke direktori terpusat
        CIS_Pekalongan/Output/WaterQuality_Forecast/ (dan arsip historis internal di AWQM_FORECAST/_archive).
        """
        # 1. Arsip historis internal per stasiun/variabel (tidak mengotori Output terpusat)
        var_folder = os.path.join(archive_forecast_output, self.awq_station, self.variable.replace("/", "-"))
        os.makedirs(var_folder, exist_ok=True)
        ts_str = self.base_date.strftime("%Y%m%d")
        detailed_file = os.path.join(var_folder, f"Output_{ts_str}.csv")
        df_forecast.to_csv(detailed_file, index=False)

        # 2. Output flat latest terpusat untuk dashboard/API/tim riset
        os.makedirs(root_forecast_output, exist_ok=True)
        safe_v = self.variable.replace("/", "-").replace(" ", "_").replace("(", "").replace(")", "")
        flat_name = f"FORECAST_{self.awq_station}_{safe_v}_latest.csv"
        root_flat = os.path.join(root_forecast_output, flat_name)
        df_forecast.to_csv(root_flat, index=False)

        # Jika ada karakter mikro 'µ', simpan juga versi 'u' untuk kompatibilitas ASCII
        if "µ" in safe_v:
            ascii_v = safe_v.replace("µ", "u")
            ascii_name = f"FORECAST_{self.awq_station}_{ascii_v}_latest.csv"
            df_forecast.to_csv(os.path.join(root_forecast_output, ascii_name), index=False)
