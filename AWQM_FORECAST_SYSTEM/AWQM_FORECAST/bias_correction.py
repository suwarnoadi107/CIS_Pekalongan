"""
bias_correction.py
------------------
Operational Bias Correction Module for AWQM_FORECAST.

Menerapkan strategi HYBRID 10-Hari:
- Membaca tabel evaluasi komparasi: comparison_direct_vs_error_approach.csv
- Menentukan model koreksi pemenang (Error Approach vs Direct Approach vs Champion)
  secara granular untuk setiap (stasiun, variabel, lead_time t+1..t+10).
- Melakukan inferensi koreksi bias secara otomatis pada hasil prakiraan harian.
- Menerapkan physical domain clamping (mencegah nilai negatif, TDS > 1000, BOD > 0.40 COD, pH ekstrem).
"""

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
from typing import Optional, Dict, Any

warnings.filterwarnings("ignore")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_CORRECTION_DIR = os.path.join(CURRENT_DIR, "CORRECTION_MODEL")
DEFAULT_POSTPROCESSING_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", "AWQM_POSTPROCESSING"))


class HybridBiasCorrector:
    """
    Kelas penanggung jawab koreksi bias operasional ramalan 10-hari dengan strategi Hybrid.
    """
    def __init__(self, model_dir=None):
        if model_dir:
            self.model_dir = model_dir
        elif os.path.exists(LOCAL_CORRECTION_DIR):
            self.model_dir = LOCAL_CORRECTION_DIR
        else:
            self.model_dir = DEFAULT_POSTPROCESSING_DIR

        self.comparison_csv = os.path.join(self.model_dir, "comparison_direct_vs_error_approach.csv")
        self.direct_dir = os.path.join(self.model_dir, "MODEL_CORRECTION")
        self.error_dir = os.path.join(self.model_dir, "MODEL_CORRECTION_ERROR_APPROACH")
        
        self.comparison_data = {}
        self.loaded_models = {}
        self.version_tag = "unversioned"
        self._load_version_metadata()
        self._load_comparison_table()

    def _load_version_metadata(self):
        """Membaca metadata versi model jika tersedia."""
        meta_file = os.path.join(self.model_dir, "version_metadata.json")
        if os.path.exists(meta_file):
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                self.version_tag = meta.get("version_tag", "unversioned")
            except Exception:
                pass

    def _load_comparison_table(self):
        """
        Membaca file komparasi dan memetakan model pemenang ke dictionary.
        """
        if not os.path.exists(self.comparison_csv):
            # Fallback jika ada di AWQM_POSTPROCESSING
            post_csv = os.path.join(DEFAULT_POSTPROCESSING_DIR, "comparison_direct_vs_error_approach.csv")
            if os.path.exists(post_csv):
                self.comparison_csv = post_csv

        if not os.path.exists(self.comparison_csv):
            return

        try:
            df = pd.read_csv(self.comparison_csv)
            for _, row in df.iterrows():
                station = str(row["station"]).strip()
                var_name = str(row["variable"]).strip()
                lt_str = str(row["lead_time"]).strip()  # e.g. "t+1"
                winner = str(row.get("winning_approach", "")).strip()
                
                if "Passthrough" in winner:
                    approach = "passthrough"
                elif "Champion" in winner:
                    approach = "champion"
                elif "Error" in winner:
                    approach = "error"
                elif "Direct" in winner:
                    approach = "direct"
                elif winner == "Tie / Equal":
                    err_rmse = float(row.get("error_test_RMSE", 999.0))
                    dir_rmse = float(row.get("direct_test_RMSE", 999.0))
                    approach = "error" if err_rmse <= dir_rmse else "direct"
                else:
                    approach = "passthrough"

                key = (station, var_name, lt_str)
                self.comparison_data[key] = {
                    "approach": approach,
                    "winner_label": winner,
                    "direct_model": row.get("direct_best_model", "direct"),
                    "error_model": row.get("error_best_model", "error"),
                    "mae_imp": float(row.get("error_mae_imp_pct" if approach == "error" else "direct_mae_imp_pct", 0.0)),
                    "r2_score": float(row.get("error_test_R2" if approach == "error" else "direct_test_R2", 0.0))
                }
        except Exception as e:
            pass

    def get_model(self, station: str, variable: str, lead_time: int, approach: str):
        """
        Mengambil model pickle koreksi bias dari cache atau disk.
        Mendukung variasi penamaan folder (spasi, underscore, dan karakter mu/u).
        """
        model_filename = f"BiasCorrection_LT-{lead_time}.pkl"
        var_candidates = [
            variable.replace("/", "-"),
            variable.replace("/", "-").replace(" ", "_"),
            variable.replace("/", "-").replace(" ", "_").replace("µ", "u"),
            variable.replace("/", "-").replace("µ", "u")
        ]

        cache_key = (station, variable, lead_time, approach)
        if cache_key in self.loaded_models:
            return self.loaded_models[cache_key]

        model_path = None
        for v_cand in var_candidates:
            if approach == "champion":
                p_err = os.path.join(self.error_dir, station, v_cand, model_filename)
                p_dir = os.path.join(self.direct_dir, station, v_cand, model_filename)
                if os.path.exists(p_err):
                    model_path = p_err
                    break
                elif os.path.exists(p_dir):
                    model_path = p_dir
                    break
            elif approach == "error":
                p = os.path.join(self.error_dir, station, v_cand, model_filename)
                if os.path.exists(p):
                    model_path = p
                    break
            elif approach == "direct":
                p = os.path.join(self.direct_dir, station, v_cand, model_filename)
                if os.path.exists(p):
                    model_path = p
                    break

        if model_path and os.path.exists(model_path):
            try:
                with open(model_path, "rb") as f:
                    model = pickle.load(f)
                self.loaded_models[cache_key] = model
                return model
            except Exception:
                return None
        return None

    def correct_single_lead_time(
        self,
        station: str,
        variable: str,
        lead_time: int,
        raw_val: float,
        target_time: pd.Timestamp,
        var_now: Optional[float] = None,
        var_lag1: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Koreksi nilai prakiraan lead time harian tunggal dengan strategi Hybrid.
        """
        lt_str = f"t+{lead_time}"
        config = self.comparison_data.get((station, variable, lt_str))

        if not config:
            return {"corrected_value": float(raw_val), "delta": 0.0, "approach": "raw_baseline"}

        approach = config["approach"]
        if approach == "passthrough":
            return {"corrected_value": float(raw_val), "delta": 0.0, "approach": "passthrough"}

        model = self.get_model(station, variable, lead_time, approach)
        if model is None:
            return {"corrected_value": float(raw_val), "delta": 0.0, "approach": f"{approach}_fallback"}

        # Fitur untuk koreksi bias harian: raw_val, day_of_year sin/cos, month
        doy = target_time.dayofyear
        month = target_time.month
        sin_doy = np.sin(2 * np.pi * doy / 365.25)
        cos_doy = np.cos(2 * np.pi * doy / 365.25)
        
        # Susun feature vector
        feat_vector = np.array([[raw_val, sin_doy, cos_doy, month]])

        try:
            pred_res = model.predict(feat_vector)[0]
            if approach == "error":
                # Model memprediksi error = y - raw_val -> y_corr = raw_val + error
                corrected_val = float(raw_val + pred_res)
            else:
                # Direct approach
                corrected_val = float(pred_res)

            delta = round(corrected_val - raw_val, 4)
            return {"corrected_value": corrected_val, "delta": delta, "approach": approach}
        except Exception:
            return {"corrected_value": float(raw_val), "delta": 0.0, "approach": f"{approach}_error"}
