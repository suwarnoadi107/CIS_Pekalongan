"""
bias_correction.py
------------------
Modul Post-Processing Koreksi Bias Terintegrasi untuk AWQM NOWCAST.

Menerapkan strategi HYBRID:
- Membaca tabel evaluasi komparasi: comparison_direct_vs_error_approach.csv
- Menentukan model koreksi pemenang (Error Approach vs Direct Approach)
  secara granular untuk setiap (stasiun, variabel, lead_time t+1..t+24).
- Melakukan inferensi koreksi bias secara otomatis pada hasil nowcast 24 jam.
- Menerapkan physical domain clamping (mencegah nilai negatif pada variabel konsentrasi).
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_CORRECTION_DIR = os.path.join(CURRENT_DIR, "CORRECTION_MODEL")
DEFAULT_POSTPROCESSING_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", "AWQM_POSTPROCESSING"))


class HybridBiasCorrector:
    """
    Kelas penanggung jawab koreksi bias operasional dengan strategi Hybrid (Direct vs Error Approach)
    dan dukungan versioning aktif dari folder AWQM_NOWCAST/CORRECTION_MODEL.
    """
    def __init__(self, model_dir=None):
        # Prioritas utama: AWQM_NOWCAST/CORRECTION_MODEL (model operasional aktif ter-deploy)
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
                import json
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                self.version_tag = meta.get("version_tag", "unversioned")
                print(f"  [BiasCorrector] Memuat Model Koreksi Operasional: {self.model_dir} (Versi: {self.version_tag})")
            except Exception:
                pass

    def _load_comparison_table(self):
        """
        Membaca file komparasi dan memetakan model pemenang ke dictionary cepat.
        Mendukung status pemenang: Error Approach, Direct Approach, Champion, dan Passthrough.
        """
        if not os.path.exists(self.comparison_csv):
            print(f"  [BiasCorrector] Peringatan: File perbandingan tidak ditemukan di {self.comparison_csv}")
            return

        df = pd.read_csv(self.comparison_csv)
        for _, row in df.iterrows():
            station = str(row["station"]).strip()
            var_name = str(row["variable"]).strip()
            lt_str = str(row["lead_time"]).strip()  # e.g. "t+1"
            winner = str(row["winning_approach"]).strip()
            
            # Pemilihan pendekatan dengan Point 2 & Champion Support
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
                approach = "direct"

            key = (station, var_name, lt_str)
            self.comparison_data[key] = {
                "approach": approach,
                "winner_label": winner,
                "direct_model": row.get("direct_best_model", "direct"),
                "error_model": row.get("error_best_model", "error"),
                "mae_imp": float(row.get("error_mae_imp_pct" if approach == "error" else "direct_mae_imp_pct", 0.0)),
                "r2_score": float(row.get("error_test_R2" if approach == "error" else "direct_test_R2", 0.0))
            }
        
        print(f"  [BiasCorrector] Sukses menginisialisasi {len(self.comparison_data)} konfigurasi model Hybrid.")

    def get_model(self, station, variable, lead_time, approach):
        """
        Mengambil objek model pickle dari cache atau memuat dari disk jika belum ada di cache.
        Mendukung path dari direct, error, maupun previous champion.
        """
        var_clean = variable.replace("/", "-")
        model_filename = f"BiasCorrection_LT-{lead_time}.pkl"
        
        if approach == "champion":
            p_err = os.path.join(self.error_dir, station, var_clean, model_filename)
            p_dir = os.path.join(self.direct_dir, station, var_clean, model_filename)
            # Check winner_label or prefer error approach if loaded from error_dir
            model_path = p_err if os.path.exists(p_err) else p_dir
        elif approach == "error":
            model_path = os.path.join(self.error_dir, station, var_clean, model_filename)
        else:
            model_path = os.path.join(self.direct_dir, station, var_clean, model_filename)

        if model_path in self.loaded_models:
            return self.loaded_models[model_path]

        if not os.path.exists(model_path):
            return None

        try:
            with open(model_path, "rb") as f:
                model = pickle.load(f)
            self.loaded_models[model_path] = model
            return model
        except Exception as e:
            print(f"  [BiasCorrector] Gagal memuat model pickle {model_path}: {e}")
            return None

    def correct_single_lead_time(self, station, variable, lead_time, raw_val, target_time, var_now=None, var_lag1=None):
        """
        Mengoreksi 1 nilai prediksi untuk lead time tertentu dengan dukungan Point 1 & Point 2:
        - Point 1: Fitur kondisi awal T0 (var_now), trend awal (delta_now), dan forecast jump (forecast_delta).
        - Point 2: Adaptive Gating & Fallback (otomatis passthrough raw jika akurasi koreksi <= 0 atau degradasi).
        
        Args:
            station (str): 'AWQ1' atau 'AWQ2'
            variable (str): e.g. 'DO (mg/L)' atau 'DO (mg-L)'
            lead_time (int): 1 s.d. 24
            raw_val (float): Nilai mentah dari First Model Nowcast
            target_time (pd.Timestamp): Waktu perkiraan jam ke-X
            var_now (float, optional): Nilai observasi aktual pada saat T_0 (forecast issue time)
            var_lag1 (float, optional): Nilai observasi aktual pada saat T_-1
            
        Returns:
            dict: Berisi nilai corrected_value, raw_value, delta, approach, model_name, dll.
        """
        var_clean = variable.replace("/", "-")
        lt_str = f"t+{lead_time}"
        key = (station, var_clean, lt_str)
        
        cfg = self.comparison_data.get(key)
        if not cfg:
            return {
                "corrected_value": float(raw_val),
                "raw_value": float(raw_val),
                "delta": 0.0,
                "approach": "passthrough",
                "model_name": "raw_passthrough",
                "is_corrected": False
            }

        approach = cfg["approach"]
        mae_imp = cfg.get("mae_imp", 0.0)
        r2_score = cfg.get("r2_score", 0.0)

        # =========================================================================
        # POINT 2: Adaptive Gating & Fallback Mechanism
        # =========================================================================
        # Jika evaluasi historis menunjukkan koreksi bias justru memperburuk raw forecast
        # (MAE improvement <= 0% atau R2 <= 0.0), lakukan passthrough raw langsung.
        if mae_imp <= 0.0 or r2_score <= 0.0:
            return {
                "corrected_value": float(raw_val),
                "raw_value": float(raw_val),
                "delta": 0.0,
                "approach": "passthrough_gated",
                "model_name": "raw_optimal_fallback",
                "is_corrected": False,
                "gating_reason": f"Non-positive improvement (mae_imp={mae_imp:.2f}%, r2={r2_score:.2f})"
            }

        model = self.get_model(station, var_clean, lead_time, approach)
        if model is None:
            return {
                "corrected_value": float(raw_val),
                "raw_value": float(raw_val),
                "delta": 0.0,
                "approach": "passthrough_nomodel",
                "model_name": "raw_passthrough",
                "is_corrected": False
            }

        # =========================================================================
        # POINT 1: Enriched Initial Condition T0 & Delta Features
        # =========================================================================
        target_hour = target_time.hour
        sin_h = np.sin(2 * np.pi * target_hour / 24.0)
        cos_h = np.cos(2 * np.pi * target_hour / 24.0)

        base_val = float(var_now) if var_now is not None else float(raw_val)
        lag1_val = float(var_lag1) if var_lag1 is not None else base_val
        delta_now = base_val - lag1_val
        forecast_delta = float(raw_val) - base_val

        # Cek apakah model dilatih dengan 7 fitur (Point 1) atau 4 fitur legacy
        expected_n_features = getattr(model, "n_features_in_", 4)

        if expected_n_features >= 7:
            feature_cols = [f"var_{lead_time}", "var_now", "delta_now", "forecast_delta", "sin_hour", "cos_hour", "hour"]
            X_df = pd.DataFrame([[raw_val, base_val, delta_now, forecast_delta, sin_h, cos_h, target_hour]], columns=feature_cols)
        else:
            feature_cols = [f"var_{lead_time}", "sin_hour", "cos_hour", "hour"]
            X_df = pd.DataFrame([[raw_val, sin_h, cos_h, target_hour]], columns=feature_cols)

        try:
            pred_out = model.predict(X_df)[0]
            if hasattr(pred_out, "item"):
                pred_out = pred_out.item()

            is_error_model = (approach == "error") or (
                approach == "champion"
                and os.path.exists(os.path.join(self.error_dir, station, var_clean, f"BiasCorrection_LT-{lead_time}.pkl"))
            )

            if is_error_model:
                # Model memprediksi error = var - var_X
                raw_corrected = float(raw_val) + float(pred_out)
                model_name = cfg["error_model"]
            else:
                # Model memprediksi var langsung
                raw_corrected = float(pred_out)
                model_name = cfg["direct_model"]

            # Adaptive Shrinkage Weighting (Blend berdasarkan keyakinan MAE improvement)
            # Semakin tinggi mae_imp, semakin besar bobot model koreksi
            alpha = min(1.0, max(0.25, mae_imp / 25.0))
            corrected = alpha * raw_corrected + (1.0 - alpha) * float(raw_val)

            # Guardrail deviasi maksimum koreksi agar tidak merusak sinyal fisik
            max_delta_map = {
                "pH": 0.75,
                "Suhu Air": 2.0,
                "DO": 2.0,
                "Salinitas": 4.0,
                "BOD5": 6.0,
                "COD": 35.0,
            }
            for k_var, max_d in max_delta_map.items():
                if k_var in var_clean:
                    corrected = float(np.clip(corrected, float(raw_val) - max_d, float(raw_val) + max_d))
                    break

            # Physical Domain Clamping
            corrected = self._clamp_physical_bounds(var_clean, corrected)
            delta = corrected - float(raw_val)

            return {
                "corrected_value": float(corrected),
                "raw_value": float(raw_val),
                "delta": float(delta),
                "approach": approach,
                "model_name": model_name,
                "is_corrected": True,
                "shrinkage_alpha": float(alpha)
            }

        except Exception as e:
            # Fallback jika terjadi error inferensi
            print(f"  [BiasCorrector] Error saat inferensi {station} {var_clean} LT-{lead_time}: {e}")
            return {
                "corrected_value": float(raw_val),
                "raw_value": float(raw_val),
                "delta": 0.0,
                "approach": "error_fallback",
                "model_name": "raw_passthrough",
                "is_corrected": False
            }

    def _clamp_physical_bounds(self, var_clean, val):
        """
        Menjamin nilai hasil koreksi berada dalam batas fisik ilmiah yang masuk akal.
        """
        # Variabel non-negatif (konsentrasi)
        non_negative_vars = [
            "DO", "BOD5", "COD", "Salinitas", "TDS", "EC", "Turbidity"
        ]
        for nv in non_negative_vars:
            if nv in var_clean:
                val = max(0.0, val)
                break

        # pH dibatasi rentang 0 s.d. 14
        if "pH" in var_clean:
            val = max(0.0, min(14.0, val))

        # Suhu air dibatasi rentang masuk akal perairan tropis (10 s.d. 45 C)
        if "Suhu Air" in var_clean:
            val = max(10.0, min(45.0, val))

        return val
