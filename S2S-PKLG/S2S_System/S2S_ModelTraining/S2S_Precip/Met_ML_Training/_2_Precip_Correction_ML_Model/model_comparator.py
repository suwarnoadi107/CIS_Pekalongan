"""
Module: model_comparator
-------------------------
Modul pembanding versi model Machine Learning Koreksi Curah Hujan (Precipitation Correction).
Memindai seluruh folder model `PRECIP_MODEL_YYYYMM`, mengevaluasi setiap versi pada benchmark test set,
menentukan model terbaik, mengelola auto-rename ke `best_model_precip/`,
serta menghasilkan laporan komparasi CSV, plot visualisasi,
dan menghasilkan `pekal_result_raw.csv` serta `pklg_ch_corrected.csv`.
"""

import os
import re
import json
import shutil
import pickle
import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

try:
    from .model_config import (
        DEFAULT_DATA_PATH,
        DEFAULT_PEKAL_RESULT_RAW_PATH,
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_CH_CORRECTED_PATH,
        PREDICTORS,
        PREDICTAND,
        LOG_VAL,
        MAX_PRECIP_MM,
        COLS_TO_LOG,
        COLS_TO_SCALE,
        UNSCALED_COLS,
        log_scale,
        inv_log_scale,
        PrecipDataTransformer,
        PrecipPredictorWrapper,
        load_tabular_data,
        resolve_file_path
    )
except (ImportError, ValueError):
    from model_config import (
        DEFAULT_DATA_PATH,
        DEFAULT_PEKAL_RESULT_RAW_PATH,
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_CH_CORRECTED_PATH,
        PREDICTORS,
        PREDICTAND,
        LOG_VAL,
        MAX_PRECIP_MM,
        COLS_TO_LOG,
        COLS_TO_SCALE,
        UNSCALED_COLS,
        log_scale,
        inv_log_scale,
        PrecipDataTransformer,
        PrecipPredictorWrapper,
        load_tabular_data,
        resolve_file_path
    )


# ==============================================================================
# DEFINISI AMBANG BATAS DETEKSI HUJAN (RAINFALL DETECTION THRESHOLDS)
# ==============================================================================
DETECTION_INTERVALS = [
    {"label": "0.5 <= CH < 1.0 mm (Sangat Ringan)", "code": "0.5-1.0mm", "low": 0.5, "high": 1.0},
    {"label": "1.0 <= CH < 2.5 mm (Ringan Bawah)", "code": "1.0-2.5mm", "low": 1.0, "high": 2.5},
    {"label": "2.5 <= CH < 10.0 mm (Ringan)", "code": "2.5-10.0mm", "low": 2.5, "high": 10.0},
    {"label": "10.0 <= CH < 20.0 mm (Sedang Bawah)", "code": "10.0-20.0mm", "low": 10.0, "high": 20.0},
    {"label": "20.0 <= CH < 50.0 mm (Sedang - Lebat)", "code": "20.0-50.0mm", "low": 20.0, "high": 50.0},
    {"label": "CH >= 50.0 mm (Lebat / Ekstrem)", "code": ">=50.0mm", "low": 50.0, "high": float("inf")},
]

CUMULATIVE_THRESHOLDS = [
    {"label": "CH >= 0.5 mm (Deteksi Hujan)", "code": ">=0.5mm", "low": 0.5, "high": float("inf")},
    {"label": "CH >= 1.0 mm", "code": ">=1.0mm", "low": 1.0, "high": float("inf")},
    {"label": "CH >= 2.5 mm", "code": ">=2.5mm", "low": 2.5, "high": float("inf")},
    {"label": "CH >= 10.0 mm", "code": ">=10.0mm", "low": 10.0, "high": float("inf")},
    {"label": "CH >= 20.0 mm", "code": ">=20.0mm", "low": 20.0, "high": float("inf")},
    {"label": "CH >= 50.0 mm (Hujan Lebat)", "code": ">=50.0mm", "low": 50.0, "high": float("inf")},
]


class PrecipModelVersionComparator:
    """
    Kelas pembanding seluruh versi model curah hujan, penentu model pemenang,
    dan pengelola folder best_model_precip.
    """

    def __init__(
        self,
        base_models_dir: Optional[str] = None,
        data_path: str = DEFAULT_DATA_PATH,
        predictors: List[str] = PREDICTORS,
        target_col: str = PREDICTAND,
        random_state: int = 42
    ):
        if base_models_dir is None:
            base_models_dir = os.path.dirname(os.path.abspath(__file__))
        self.base_models_dir = os.path.abspath(base_models_dir)
        self.data_path = os.path.abspath(data_path)
        self.predictors = list(predictors)
        self.target_col = target_col
        self.random_state = random_state

        self.registry_path = os.path.join(self.base_models_dir, "model_version_registry.json")
        self.comparison_report_csv = os.path.join(
            self.base_models_dir, "precip_model_comparison_report.csv"
        )
        self.comparison_plot_png = os.path.join(
            self.base_models_dir, "precip_model_version_comparison_plot.png"
        )
        self.detection_report_csv = os.path.join(
            self.base_models_dir, "precip_detection_scores_report.csv"
        )
        self.detection_plot_png = os.path.join(
            self.base_models_dir, "precip_detection_scores_plot.png"
        )

        self.benchmark_df: Optional[pl.DataFrame] = None
        self.registry: Dict[str, Any] = self._load_registry()
        self.all_detection_evaluations: Dict[str, List[Dict[str, Any]]] = {}

    def _load_registry(self) -> Dict[str, Any]:
        """Memuat registry metadata model."""
        if os.path.exists(self.registry_path):
            try:
                with open(self.registry_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "current_best_version": None,
            "current_best_folder": None,
            "original_name_of_current_best": None,
            "version_history": []
        }

    def _save_registry(self):
        """Menyimpan registry metadata model."""
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(self.registry, f, indent=4)

    def load_benchmark_data(self) -> pl.DataFrame:
        """Memuat dataset benchmark bersih."""
        resolved = resolve_file_path(self.data_path)
        if not os.path.exists(resolved):
            raise FileNotFoundError(f"Dataset benchmark tidak ditemukan di: {self.data_path}")

        raw_df = load_tabular_data(resolved)
        exprs = []

        if "lon" in raw_df.columns:
            exprs.append(pl.col("lon").cast(pl.Float64, strict=False).alias("Longitude"))
        elif "Longitude" in raw_df.columns:
            exprs.append(
                pl.col("Longitude").cast(pl.Utf8)
                .str.replace("°E", "")
                .str.replace("°", "")
                .str.strip_chars()
                .cast(pl.Float64, strict=False)
            )

        if "lat" in raw_df.columns:
            exprs.append(pl.col("lat").cast(pl.Float64, strict=False).alias("Latitude"))
        elif "Latitude" in raw_df.columns:
            exprs.append(
                pl.col("Latitude").cast(pl.Utf8)
                .str.replace("°S", "")
                .str.replace("°", "")
                .str.strip_chars()
                .cast(pl.Float64, strict=False) * -1.0
            )

        for col in [
            "mswep_precip_mm", "chirps_precip_mm", "mswep_precip_3d_acc_mm",
            "chirps_precip_3d_acc_mm", "elev", "relief_10km"
        ]:
            if col in raw_df.columns:
                exprs.append(pl.col(col).cast(pl.Float64, strict=False))

        if "mswx_rh_corrected" in raw_df.columns:
            exprs.append(pl.col("mswx_rh_corrected").cast(pl.Float64, strict=False))
        elif "mswx_relhum_pct" in raw_df.columns:
            exprs.append(pl.col("mswx_relhum_pct").cast(pl.Float64, strict=False).alias("mswx_rh_corrected"))

        if self.target_col in raw_df.columns:
            exprs.append(pl.col(self.target_col).cast(pl.Float64, strict=False))

        processed_df = raw_df.with_columns(exprs)

        null_filter = pl.col(self.target_col).is_not_null()
        for col in self.predictors:
            if col in processed_df.columns:
                null_filter = null_filter & pl.col(col).is_not_null()

        self.benchmark_df = processed_df.filter(null_filter)
        return self.benchmark_df

    def discover_model_folders(self) -> List[Dict[str, str]]:
        """Mendeteksi seluruh folder model curah hujan."""
        discovered = []
        for entry in os.listdir(self.base_models_dir):
            entry_path = os.path.join(self.base_models_dir, entry)
            if not os.path.isdir(entry_path):
                continue

            pkl_path = None
            for fname in ["best_model_precip.pkl", "Ensemble_Precip_Correction_Model.pkl"]:
                candidate = os.path.join(entry_path, fname)
                if os.path.exists(candidate):
                    pkl_path = candidate
                    break

            if pkl_path is not None:
                original_name = entry
                if entry == "best_model_precip":
                    original_name = self.registry.get("original_name_of_current_best", "PRECIP_MODEL_ORIGINAL")
                    if original_name is None:
                        original_name = "PRECIP_MODEL_ORIGINAL"

                discovered.append({
                    "current_folder_name": entry,
                    "folder_path": entry_path,
                    "model_pkl_path": pkl_path,
                    "original_name": original_name
                })

        return discovered

    @staticmethod
    def compute_contingency_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        low: float,
        high: float = float("inf")
    ) -> Dict[str, Any]:
        """
        Menghitung matriks kontingensi 2x2 dan skor verifikasi deteksi hujan:
        POD (Probability of Detection), FAR (False Alarm Ratio),
        CSI (Critical Success Index / Threat Score), HSS (Heidke Skill Score),
        ETS (Equitable Threat Score), dan FBI (Frequency Bias Index).
        """
        if high < float("inf"):
            obs_b = (y_true >= low) & (y_true < high)
            pred_b = (y_pred >= low) & (y_pred < high)
        else:
            obs_b = (y_true >= low)
            pred_b = (y_pred >= low)

        H = int(np.sum(obs_b & pred_b))
        F = int(np.sum((~obs_b) & pred_b))
        M = int(np.sum(obs_b & (~pred_b)))
        C = int(np.sum((~obs_b) & (~pred_b)))
        N = int(len(y_true))

        obs_count = int(np.sum(obs_b))
        pred_count = int(np.sum(pred_b))

        pod = float(H / (H + M)) if (H + M) > 0 else 0.0
        far = float(F / (H + F)) if (H + F) > 0 else 0.0
        csi = float(H / (H + F + M)) if (H + F + M) > 0 else 0.0
        fbi = float((H + F) / (H + M)) if (H + M) > 0 else 0.0

        # Heidke Skill Score (HSS)
        denom_hss = float((H + M) * (M + C) + (H + F) * (F + C))
        hss = float(2.0 * (H * C - F * M) / denom_hss) if denom_hss > 0 else 0.0

        # Equitable Threat Score (ETS)
        H_random = float((H + M) * (H + F) / N) if N > 0 else 0.0
        denom_ets = float(H + F + M - H_random)
        ets = float((H - H_random) / denom_ets) if denom_ets > 0 else 0.0

        return {
            "N": N,
            "obs_count": obs_count,
            "pred_count": pred_count,
            "H": H,
            "F": F,
            "M": M,
            "C": C,
            "POD": round(pod, 4),
            "FAR": round(far, 4),
            "CSI": round(csi, 4),
            "HSS": round(hss, 4),
            "ETS": round(ets, 4),
            "FBI": round(fbi, 4)
        }

    def compute_all_detection_scores(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_label: str
    ) -> List[Dict[str, Any]]:
        """
        Menghitung seluruh metrik deteksi hujan untuk setiap interval ambang batas (threshold).
        """
        records = []
        for item in DETECTION_INTERVALS:
            metrics = self.compute_contingency_metrics(y_true, y_pred, item["low"], item["high"])
            records.append({
                "model_name": model_label,
                "threshold_type": "Interval",
                "threshold_code": item["code"],
                "threshold_label": item["label"],
                **metrics
            })
        for item in CUMULATIVE_THRESHOLDS:
            metrics = self.compute_contingency_metrics(y_true, y_pred, item["low"], item["high"])
            records.append({
                "model_name": model_label,
                "threshold_type": "Cumulative",
                "threshold_code": item["code"],
                "threshold_label": item["label"],
                **metrics
            })
        return records

    def evaluate_model_version(
        self,
        model_info: Dict[str, str],
        test_df: pl.DataFrame,
        y_test_mm: np.ndarray,
        y_test_log: np.ndarray
    ) -> Dict[str, Any]:
        """Mengevaluasi satu versi model pada benchmark test set."""
        pkl_path = model_info["model_pkl_path"]
        folder_name = model_info["current_folder_name"]
        orig_name = model_info["original_name"]

        try:
            with open(pkl_path, "rb") as f:
                raw_obj = pickle.load(f)

            if isinstance(raw_obj, PrecipPredictorWrapper):
                wrapper = raw_obj
            else:
                wrapper = PrecipPredictorWrapper(raw_obj)

            preds_mm = wrapper.predict(test_df)
            preds_log = wrapper.predict_log(test_df)

            mae_mm = float(mean_absolute_error(y_test_mm, preds_mm))
            rmse_mm = float(root_mean_squared_error(y_test_mm, preds_mm))
            r2_mm = float(r2_score(y_test_mm, preds_mm))
            cc_mm = float(pearsonr(y_test_mm, preds_mm)[0]) if np.std(preds_mm) > 0 and np.std(y_test_mm) > 0 else 0.0
            bias_mm = float(np.mean(preds_mm - y_test_mm))

            mae_log = float(mean_absolute_error(y_test_log, preds_log))
            rmse_log = float(root_mean_squared_error(y_test_log, preds_log))
            r2_log = float(r2_score(y_test_log, preds_log))
            cc_log = float(pearsonr(y_test_log, preds_log)[0]) if np.std(preds_log) > 0 and np.std(y_test_log) > 0 else 0.0

            # Hitung skor deteksi hujan untuk seluruh interval ambang batas
            det_records = self.compute_all_detection_scores(y_test_mm, preds_mm, orig_name)
            self.all_detection_evaluations[folder_name] = det_records

            # Ringkasan skor CSI & POD untuk laporan model komparasi
            det_summary: Dict[str, float] = {}
            for rec in det_records:
                code = rec["threshold_code"]
                if rec["threshold_type"] == "Interval":
                    det_summary[f"test_CSI_{code}"] = rec["CSI"]
                    det_summary[f"test_POD_{code}"] = rec["POD"]
                    det_summary[f"test_FAR_{code}"] = rec["FAR"]
                elif code == ">=0.5mm":
                    det_summary["test_CSI_all_rain"] = rec["CSI"]
                    det_summary["test_POD_all_rain"] = rec["POD"]
                    det_summary["test_FAR_all_rain"] = rec["FAR"]
                    det_summary["test_HSS_all_rain"] = rec["HSS"]

            return {
                "folder_name": folder_name,
                "original_name": orig_name,
                "model_pkl_path": pkl_path,
                "test_R2_mm": round(r2_mm, 4),
                "test_RMSE_mm": round(rmse_mm, 4),
                "test_MAE_mm": round(mae_mm, 4),
                "test_Pearson_CC_mm": round(cc_mm, 4),
                "test_Mean_Bias_mm": round(bias_mm, 4),
                "test_R2_log": round(r2_log, 4),
                "test_RMSE_log": round(rmse_log, 4),
                "test_MAE_log": round(mae_log, 4),
                "test_Pearson_CC_log": round(cc_log, 4),
                **det_summary,
                "eval_status": "SUCCESS"
            }
        except Exception as e:
            print(f"[!] Gagal mengevaluasi model pada {folder_name}: {e}")
            return {
                "folder_name": folder_name,
                "original_name": orig_name,
                "model_pkl_path": pkl_path,
                "test_R2_mm": -999.0,
                "test_RMSE_mm": 999.0,
                "test_MAE_mm": 999.0,
                "test_Pearson_CC_mm": 0.0,
                "test_Mean_Bias_mm": 0.0,
                "test_R2_log": -999.0,
                "test_RMSE_log": 999.0,
                "test_MAE_log": 999.0,
                "test_Pearson_CC_log": 0.0,
                "eval_status": f"ERROR: {str(e)}"
            }

    def compare_and_promote_best_model(self, dry_run: bool = False) -> pl.DataFrame:
        """
        Membandingkan seluruh versi model, menentukan pemenang,
        melakukan auto-rename ke best_model_precip, dan menghasilkan pekal_result_raw.csv & pklg_ch_corrected.csv.
        """
        print("================================================================================")
        print("   S2S PEKALONGAN - PRECIPITATION CORRECTION MODEL COMPARATOR & SELECTION")
        print("================================================================================")

        if self.benchmark_df is None:
            self.load_benchmark_data()

        indices = np.arange(len(self.benchmark_df))
        _, test_idx = train_test_split(
            indices, test_size=0.20, random_state=self.random_state, shuffle=True
        )
        test_df = self.benchmark_df[test_idx]

        y_test_mm = test_df.select(self.target_col).to_numpy().ravel()
        y_test_log = log_scale(y_test_mm, LOG_VAL)
        mswep_test = test_df.select("mswep_precip_mm").to_numpy().ravel()

        # Metrik Baseline MSWEP
        mswep_r2 = r2_score(y_test_mm, mswep_test)
        mswep_rmse = root_mean_squared_error(y_test_mm, mswep_test)
        mswep_mae = mean_absolute_error(y_test_mm, mswep_test)
        mswep_cc = pearsonr(y_test_mm, mswep_test)[0] if np.std(mswep_test) > 0 and np.std(y_test_mm) > 0 else 0.0

        # Deteksi seluruh model
        discovered_models = self.discover_model_folders()
        if not discovered_models:
            print("[!] Tidak ada folder model yang ditemukan untuk dibandingkan.")
            return pl.DataFrame()

        print(f"[*] Terdeteksi {len(discovered_models)} versi model:")
        for m in discovered_models:
            print(f"  - Folder: {m['current_folder_name']} (Original Name: {m['original_name']})")

        # Evaluasi seluruh model
        print("\n[*] Mengevaluasi performa model pada test set...")
        eval_results = []
        for m in discovered_models:
            res = self.evaluate_model_version(m, test_df, y_test_mm, y_test_log)
            eval_results.append(res)

        df_comparison = pl.DataFrame(eval_results)
        df_sorted = df_comparison.sort(
            by=["test_R2_log", "test_RMSE_log"],
            descending=[True, False]
        )

        print("\n" + "=" * 80)
        print("📊 TABEL PERBANDINGAN PERFORMA VERSI MODEL CURAH HUJAN")
        print("=" * 80)
        print(df_sorted.select([
            "folder_name", "original_name", "test_R2_mm", "test_RMSE_mm", "test_MAE_mm", "test_Pearson_CC_mm", "test_R2_log", "test_RMSE_log"
        ]))

        # Simpan laporan CSV
        df_sorted.write_csv(self.comparison_report_csv)
        print(f"\n[✓] Laporan perbandingan CSV disimpan di: {self.comparison_report_csv}")

        # Tentukan Pemenang
        winner_row = df_sorted.row(0, named=True)
        winner_folder = winner_row["folder_name"]
        winner_orig_name = winner_row["original_name"]

        print("\n" + "=" * 80)
        print(f"🏆 MODEL PEMENANG TERPILIH: '{winner_orig_name}' (Folder saat ini: '{winner_folder}')")
        print(
            f"   Performa mm  -> R2: {winner_row['test_R2_mm']:.4f} | RMSE: {winner_row['test_RMSE_mm']:.2f} mm | MAE: {winner_row['test_MAE_mm']:.2f} mm | Pearson CC: {winner_row['test_Pearson_CC_mm']:.4f}\n"
            f"   Performa Log -> R2: {winner_row['test_R2_log']:.4f} | RMSE: {winner_row['test_RMSE_log']:.4f} | MAE: {winner_row['test_MAE_log']:.4f}\n"
            f"   vs Baseline  -> R2: {mswep_r2:.4f} | RMSE: {mswep_rmse:.2f} mm | MAE: {mswep_mae:.2f} mm"
        )
        print("=" * 80)

        # Baseline Detection Scores
        mswep_det = self.compute_all_detection_scores(y_test_mm, mswep_test, "Baseline_MSWEP")
        self.all_detection_evaluations["Baseline_MSWEP"] = mswep_det

        # Gabungkan seluruh rekap skor deteksi
        all_det_records = []
        all_det_records.extend(mswep_det)
        for folder_key, det_list in self.all_detection_evaluations.items():
            if folder_key != "Baseline_MSWEP":
                all_det_records.extend(det_list)

        df_detection = pl.DataFrame(all_det_records)
        df_detection.write_csv(self.detection_report_csv)
        print(f"\n[✓] Laporan detil skor deteksi hujan CSV disimpan di: {self.detection_report_csv}")

        # Cetak Tabel Matriks Kontingensi Deteksi Hujan ke Console (Evaluasi terhadap Ground Truth precip_acc_mm)
        print("\n" + "=" * 118)
        print("🌧️ TABEL EVALUASI SKOR DETEKSI HUJAN TERHADAP GROUND TRUTH OBSERVASI (precip_acc_mm)")
        print(f"   Model Terpilih: '{winner_orig_name}' | Acuan Evaluasi: Data Observasi Stasiun AWS ({len(y_test_mm):,} sampel)")
        print("   Catatan: Baseline MSWEP hanyalah data satelit mentah tanpa koreksi sebagai pembanding peningkatan skill.")
        print("=" * 118)
        print(f"{'Kategori Curah Hujan':<36} | {'Obs (AWS)':<9} | {'Prediksi ML (H/F/M)':<21} | {'CSI ML':<8} | {'POD ML':<7} | {'FAR ML':<7} | {'MSWEP CSI':<9}")
        print("-" * 118)

        winner_det_map = {r["threshold_code"]: r for r in self.all_detection_evaluations.get(winner_folder, []) if r["threshold_type"] == "Interval"}
        mswep_det_map = {r["threshold_code"]: r for r in mswep_det if r["threshold_type"] == "Interval"}

        for item in DETECTION_INTERVALS:
            code = item["code"]
            lbl = item["label"]
            w_rec = winner_det_map.get(code, {})
            m_rec = mswep_det_map.get(code, {})

            obs_cnt = w_rec.get("obs_count", 0)
            h = w_rec.get("H", 0)
            f = w_rec.get("F", 0)
            m = w_rec.get("M", 0)
            csi_w = w_rec.get("CSI", 0.0)
            pod_w = w_rec.get("POD", 0.0)
            far_w = w_rec.get("FAR", 0.0)
            csi_m = m_rec.get("CSI", 0.0)

            pred_str = f"{w_rec.get('pred_count', 0)} ({h}/{f}/{m})"
            print(f"{lbl:<36} | {obs_cnt:<9} | {pred_str:<21} | {csi_w:<8.3f} | {pod_w:<7.3f} | {far_w:<7.3f} | {csi_m:<9.3f}")

        print("-" * 118)
        w_all = {r["threshold_code"]: r for r in self.all_detection_evaluations.get(winner_folder, []) if r["threshold_code"] == ">=0.5mm"}
        m_all = {r["threshold_code"]: r for r in mswep_det if r["threshold_code"] == ">=0.5mm"}
        w_rec05 = w_all.get(">=0.5mm", {})
        m_rec05 = m_all.get(">=0.5mm", {})
        pred_str05 = f"{w_rec05.get('pred_count', 0)} ({w_rec05.get('H', 0)}/{w_rec05.get('F', 0)}/{w_rec05.get('M', 0)})"
        print(f"{'CH >= 0.5 mm (Deteksi Semua Hujan)':<36} | {w_rec05.get('obs_count', 0):<9} | {pred_str05:<21} | {w_rec05.get('CSI', 0.0):<8.3f} | {w_rec05.get('POD', 0.0):<7.3f} | {w_rec05.get('FAR', 0.0):<7.3f} | {m_rec05.get('CSI', 0.0):<9.3f}")
        print("=" * 118)

        # Plot perbandingan versi
        self._generate_comparison_plot(
            df_sorted,
            baseline_metrics={"R2": mswep_r2, "RMSE": mswep_rmse, "MAE": mswep_mae}
        )

        # Plot skor deteksi hujan
        self._generate_detection_scores_plot(winner_orig_name, df_detection)

        if not dry_run:
            self._handle_folder_renaming(winner_folder, winner_orig_name)
            # Terapkan model pemenang ke pekal_result_raw.csv & pklg_ch_corrected.csv
            self.generate_pekal_result_raw()
            self.generate_pklg_ch_corrected()
        else:
            print("[*] Mode DRY-RUN: Melewati auto-renaming dan generasi file akhir.")

        return df_sorted

    def _handle_folder_renaming(self, winner_folder: str, winner_orig_name: str):
        """Mengelola auto-rename folder model ke best_model_precip."""
        best_canonical_path = os.path.join(self.base_models_dir, "best_model_precip")
        winner_path = os.path.join(self.base_models_dir, winner_folder)

        if winner_folder == "best_model_precip":
            print("[✓] Model terbaik saat ini sudah berada di 'best_model_precip/'. Tidak perlu rename.")
            self._standardize_pickle_name(best_canonical_path)
            return

        if os.path.exists(best_canonical_path):
            old_best_orig = self.registry.get("original_name_of_current_best") or "PRECIP_MODEL_PREVIOUS"
            old_restore_path = os.path.join(self.base_models_dir, old_best_orig)
            if os.path.exists(old_restore_path) and old_restore_path != best_canonical_path:
                old_restore_path = os.path.join(self.base_models_dir, f"{old_best_orig}_archived")

            print(f"[*] Mengembalikan model sebelumnya '{best_canonical_path}' -> '{old_restore_path}'...")
            shutil.move(best_canonical_path, old_restore_path)

        print(f"[*] Mempromosikan model pemenang '{winner_path}' -> '{best_canonical_path}'...")
        shutil.move(winner_path, best_canonical_path)

        self._standardize_pickle_name(best_canonical_path)

        # Update registry
        self.registry["current_best_version"] = winner_orig_name
        self.registry["current_best_folder"] = "best_model_precip"
        self.registry["original_name_of_current_best"] = winner_orig_name
        self.registry["version_history"].append({
            "promoted_at": datetime.now().isoformat(),
            "model_version": winner_orig_name
        })
        self._save_registry()
        print("[✓] Promosi folder model dan update registry berhasil.")

    def _standardize_pickle_name(self, target_folder: str):
        """Membuat salinan model pickle standar bernama best_model_precip.pkl."""
        canonical_pkl = os.path.join(target_folder, "best_model_precip.pkl")
        ensemble_pkl = os.path.join(target_folder, "Ensemble_Precip_Correction_Model.pkl")

        if os.path.exists(ensemble_pkl) and not os.path.exists(canonical_pkl):
            shutil.copy2(ensemble_pkl, canonical_pkl)
        elif os.path.exists(canonical_pkl) and not os.path.exists(ensemble_pkl):
            shutil.copy2(canonical_pkl, ensemble_pkl)

    def _generate_comparison_plot(
        self,
        df_sorted: pl.DataFrame,
        baseline_metrics: Dict[str, float]
    ):
        """Membuat visualisasi grafik batang perbandingan performa seluruh versi model."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
        plt.subplots_adjust(wspace=0.28)

        models = df_sorted["original_name"].to_list()
        r2_vals = df_sorted["test_R2_mm"].to_list()
        rmse_vals = df_sorted["test_RMSE_mm"].to_list()
        mae_vals = df_sorted["test_MAE_mm"].to_list()

        x = np.arange(len(models))
        bar_width = 0.45

        # Subplot 1: R2 Score (mm)
        ax1 = axes[0]
        bars1 = ax1.bar(x, r2_vals, width=bar_width, color="mediumseagreen", edgecolor="black", alpha=0.85)
        ax1.axhline(baseline_metrics["R2"], color="red", linestyle="--", lw=1.8, label=f"Baseline Satelit Mentah MSWEP ($R^2$={baseline_metrics['R2']:.3f})")
        ax1.set_xticks(x)
        ax1.set_xticklabels(models, rotation=25, ha="right", fontsize=9)
        ax1.set_title("Test Set $R^2$ vs Observasi AWS (precip_acc_mm)", fontsize=11, fontweight="bold")
        ax1.set_ylabel("$R^2$ Score", fontsize=10)
        ax1.grid(axis="y", linestyle=":", alpha=0.6)
        ax1.legend(loc="lower right", fontsize=9)
        for bar in bars1:
            h = bar.get_height()
            ax1.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

        # Subplot 2: RMSE (mm)
        ax2 = axes[1]
        bars2 = ax2.bar(x, rmse_vals, width=bar_width, color="cornflowerblue", edgecolor="black", alpha=0.85)
        ax2.axhline(baseline_metrics["RMSE"], color="red", linestyle="--", lw=1.8, label=f"Baseline Satelit Mentah MSWEP (RMSE={baseline_metrics['RMSE']:.2f} mm)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(models, rotation=25, ha="right", fontsize=9)
        ax2.set_title("Test Set RMSE vs Observasi AWS (precip_acc_mm)", fontsize=11, fontweight="bold")
        ax2.set_ylabel("RMSE (mm)", fontsize=10)
        ax2.grid(axis="y", linestyle=":", alpha=0.6)
        ax2.legend(loc="upper right", fontsize=9)
        for bar in bars2:
            h = bar.get_height()
            ax2.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

        # Subplot 3: MAE (mm)
        ax3 = axes[2]
        bars3 = ax3.bar(x, mae_vals, width=bar_width, color="sandybrown", edgecolor="black", alpha=0.85)
        ax3.axhline(baseline_metrics["MAE"], color="red", linestyle="--", lw=1.8, label=f"Baseline Satelit Mentah MSWEP (MAE={baseline_metrics['MAE']:.2f} mm)")
        ax3.set_xticks(x)
        ax3.set_xticklabels(models, rotation=25, ha="right", fontsize=9)
        ax3.set_title("Test Set MAE vs Observasi AWS (precip_acc_mm)", fontsize=11, fontweight="bold")
        ax3.set_ylabel("MAE (mm)", fontsize=10)
        ax3.grid(axis="y", linestyle=":", alpha=0.6)
        ax3.legend(loc="upper right", fontsize=9)
        for bar in bars3:
            h = bar.get_height()
            ax3.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

        plt.suptitle("S2S Pekalongan - Evaluasi Model ML vs Data Observasi Ground Truth (precip_acc_mm)", fontsize=13, fontweight="bold", y=1.02)
        fig.savefig(self.comparison_plot_png, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[✓] Visualisasi plot komparasi tersimpan di: {self.comparison_plot_png}")

    def _generate_detection_scores_plot(
        self,
        winner_name: str,
        df_detection: pl.DataFrame
    ):
        """Membuat visualisasi grafik khusus skor deteksi hujan multi-ambang batas (CSI, POD, FAR)."""
        df_int = df_detection.filter(pl.col("threshold_type") == "Interval")
        models_in_det = df_int["model_name"].unique().to_list()

        fig, axes = plt.subplots(1, 2, figsize=(18, 6.5))
        plt.subplots_adjust(wspace=0.25)

        categories = [item["code"] for item in DETECTION_INTERVALS]
        labels = [item["label"].split(" (")[0] for item in DETECTION_INTERVALS]

        x = np.arange(len(categories))
        width = 0.35 if len(models_in_det) <= 2 else 0.8 / len(models_in_det)

        # Subplot 1: Critical Success Index (CSI) across categories
        ax1 = axes[0]
        for idx, m_name in enumerate(models_in_det):
            m_sub = df_int.filter(pl.col("model_name") == m_name)
            csi_map = {row["threshold_code"]: row["CSI"] for row in m_sub.to_dicts()}
            csi_vals = [csi_map.get(c, 0.0) for c in categories]

            color = "#1f77b4" if "Baseline" in m_name else "#2ca02c"
            offset = (idx - len(models_in_det) / 2.0 + 0.5) * width
            label_display = f"{m_name} (vs precip_acc_mm)" if "Baseline" not in m_name else f"Raw MSWEP Baseline (vs precip_acc_mm)"
            bars = ax1.bar(x + offset, csi_vals, width, label=label_display, color=color, alpha=0.85, edgecolor="black")
            for bar in bars:
                h = bar.get_height()
                if h > 0.01:
                    ax1.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                                 xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
        ax1.set_ylabel("Critical Success Index (CSI / Threat Score)", fontsize=10)
        ax1.set_title("CSI vs Observasi (precip_acc_mm) per Intensitas (Higher is Better)", fontsize=11, fontweight="bold")
        ax1.grid(axis="y", linestyle=":", alpha=0.6)
        ax1.legend(loc="upper right", fontsize=9)

        # Subplot 2: POD & FAR for winner model vs Baseline MSWEP
        ax2 = axes[1]
        winner_sub = df_int.filter(pl.col("model_name") == winner_name)
        if len(winner_sub) > 0:
            w_map = {row["threshold_code"]: (row["POD"], row["FAR"]) for row in winner_sub.to_dicts()}
            pod_vals = [w_map.get(c, (0.0, 0.0))[0] for c in categories]
            far_vals = [w_map.get(c, (0.0, 0.0))[1] for c in categories]

            bars_pod = ax2.bar(x - width / 2, pod_vals, width, label=f"{winner_name} (POD - Hit Rate)", color="#2ca02c", alpha=0.85, edgecolor="black")
            bars_far = ax2.bar(x + width / 2, far_vals, width, label=f"{winner_name} (FAR - False Alarm)", color="#d62728", alpha=0.85, edgecolor="black")

            for bar in bars_pod:
                h = bar.get_height()
                if h > 0.01:
                    ax2.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                                 xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")
            for bar in bars_far:
                h = bar.get_height()
                if h > 0.01:
                    ax2.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                                 xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
        ax2.set_ylabel("Score Rate (0.0 - 1.0)", fontsize=10)
        ax2.set_title(f"Detection Skill vs Observasi (precip_acc_mm): POD vs FAR ({winner_name})", fontsize=11, fontweight="bold")
        ax2.grid(axis="y", linestyle=":", alpha=0.6)
        ax2.legend(loc="upper right", fontsize=9)

        plt.suptitle("S2S Pekalongan - Verifikasi Deteksi Hujan vs Observasi Ground Truth (precip_acc_mm)", fontsize=13, fontweight="bold", y=1.02)
        fig.savefig(self.detection_plot_png, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[✓] Visualisasi skor deteksi hujan tersimpan di: {self.detection_plot_png}")

    def apply_model_to_dataset(
        self,
        input_csv_path: str,
        output_csv_path: str,
        model_pkl_path: Optional[str] = None,
        dataset_label: str = "Dataset"
    ) -> pl.DataFrame:
        """Menerapkan model curah hujan ke dataset dan menambahkan kolom 'precip_corrected_mm'."""
        if model_pkl_path is None:
            model_pkl_path = os.path.join(self.base_models_dir, "best_model_precip", "best_model_precip.pkl")
            if not os.path.exists(model_pkl_path):
                model_pkl_path = os.path.join(self.base_models_dir, "best_model_precip", "Ensemble_Precip_Correction_Model.pkl")

        if not os.path.exists(model_pkl_path):
            print(f"[!] File model pickle tidak ditemukan di: {model_pkl_path}")
            return pl.DataFrame()

        resolved_in = resolve_file_path(input_csv_path)
        print(f"\n[+] Menerapkan model '{os.path.basename(model_pkl_path)}' ke '{os.path.basename(resolved_in)}' -> '{os.path.basename(output_csv_path)}' ({dataset_label})...")

        with open(model_pkl_path, "rb") as f:
            raw_obj = pickle.load(f)

        if isinstance(raw_obj, PrecipPredictorWrapper):
            wrapper = raw_obj
        else:
            wrapper = PrecipPredictorWrapper(raw_obj)

        raw_df = load_tabular_data(resolved_in)

        exprs = []
        if "lon" in raw_df.columns:
            exprs.append(pl.col("lon").cast(pl.Float64, strict=False).alias("Longitude"))
        elif "Longitude" in raw_df.columns:
            exprs.append(
                pl.col("Longitude").cast(pl.Utf8)
                .str.replace("°E", "")
                .str.replace("°", "")
                .str.strip_chars()
                .cast(pl.Float64, strict=False)
            )

        if "lat" in raw_df.columns:
            exprs.append(pl.col("lat").cast(pl.Float64, strict=False).alias("Latitude"))
        elif "Latitude" in raw_df.columns:
            exprs.append(
                pl.col("Latitude").cast(pl.Utf8)
                .str.replace("°S", "")
                .str.replace("°", "")
                .str.strip_chars()
                .cast(pl.Float64, strict=False) * -1.0
            )

        for col in [
            "mswep_precip_mm", "chirps_precip_mm", "mswep_precip_3d_acc_mm",
            "chirps_precip_3d_acc_mm", "elev", "relief_10km"
        ]:
            if col in raw_df.columns:
                exprs.append(pl.col(col).cast(pl.Float64, strict=False))

        if "mswx_rh_corrected" in raw_df.columns:
            exprs.append(pl.col("mswx_rh_corrected").cast(pl.Float64, strict=False))
        elif "mswx_relhum_pct" in raw_df.columns:
            exprs.append(pl.col("mswx_relhum_pct").cast(pl.Float64, strict=False).alias("mswx_rh_corrected"))

        temp_df = raw_df.with_columns(exprs)

        valid_mask = pl.lit(True)
        for p in self.predictors:
            if p in temp_df.columns:
                valid_mask = valid_mask & temp_df[p].is_not_null()

        valid_subset = temp_df.with_row_index().filter(valid_mask)

        if len(valid_subset) > 0:
            preds_mm = wrapper.predict(valid_subset)
            corrected_array = np.full(len(raw_df), np.nan, dtype=np.float64)
            row_indices = valid_subset.select("index").to_numpy().ravel()
            corrected_array[row_indices] = preds_mm

            out_series = [
                pl.Series("precip_corrected_mm", corrected_array)
            ]

            # Kalkulasi Residual Error: Observasi Aktual (precip_acc_mm) - Prediksi ML (sehingga ML + Error = Observasi)
            if "precip_acc_mm" in raw_df.columns:
                actual_arr = raw_df.select(pl.col("precip_acc_mm").cast(pl.Float64, strict=False)).to_numpy().ravel()
                error_arr = actual_arr - corrected_array
                out_series.append(pl.Series("error_precip_mm", error_arr))

            df_out = raw_df.with_columns(out_series)
        else:
            out_series = [pl.lit(None, dtype=pl.Float64).alias("precip_corrected_mm")]
            if "precip_acc_mm" in raw_df.columns:
                out_series.append(pl.lit(None, dtype=pl.Float64).alias("error_precip_mm"))
            df_out = raw_df.with_columns(out_series)

        out_p = Path(output_csv_path)
        os.makedirs(out_p.parent, exist_ok=True)
        df_out.write_parquet(out_p.with_suffix(".parquet"), compression="zstd")
        print(f"[✓] File berhasil disimpan di: {out_p.with_suffix('.parquet')} ({len(df_out):,} baris)")
        return df_out

    def generate_pekal_result_raw(
        self,
        model_pkl_path: Optional[str] = None,
        output_csv_path: Optional[str] = None
    ) -> pl.DataFrame:
        """
        Menerapkan model curah hujan pemenang ke pekal_precip_raw dan menyimpannya sebagai pekal_result_raw.parquet.
        Hanya menyimpan kolom: date (waktu), lon (longitude), lat (latitude), precip_acc_mm, precip_corrected_mm, error_precip_mm.
        """
        if output_csv_path is None:
            dataset_dir = os.path.dirname(os.path.abspath(self.data_path))
            output_csv_path = os.path.join(dataset_dir, "pekal_result_raw.parquet")

        df_full = self.apply_model_to_dataset(
            input_csv_path=self.data_path,
            output_csv_path=output_csv_path,
            model_pkl_path=model_pkl_path,
            dataset_label="pekal_result_raw.parquet (Full Raw)"
        )

        selected_cols = []
        for col_name in ["date", "lon", "lat", "precip_acc_mm", "precip_corrected_mm", "error_precip_mm"]:
            if col_name in df_full.columns:
                selected_cols.append(col_name)

        df_filtered = df_full.select(selected_cols)
        out_p = Path(output_csv_path)
        df_filtered.write_parquet(out_p.with_suffix(".parquet"), compression="zstd")
        print(f"[✓] pekal_result_raw.parquet berhasil difilter ({len(selected_cols)} kolom: {selected_cols}) -> {out_p.with_suffix('.parquet')}")

        best_folder = os.path.join(self.base_models_dir, "best_model_precip")
        if os.path.exists(best_folder):
            local_path = Path(best_folder) / "pekal_result_raw.parquet"
            df_filtered.write_parquet(local_path, compression="zstd")
            print(f"[✓] Salinan disimpan di: {local_path}")

        return df_filtered

    # Alias
    generate_pekal_precip_corrected = generate_pekal_result_raw

    def generate_pklg_ch_corrected(
        self,
        model_pkl_path: Optional[str] = None,
        input_csv_path: Optional[str] = None,
        output_csv_path: Optional[str] = None
    ) -> Optional[pl.DataFrame]:
        """
        Menerapkan model curah hujan pemenang ke data grid 2,500 titik pklg_rh_corrected.parquet
        dan menyimpannya sebagai pklg_ch_corrected.parquet.
        Hanya menyimpan kolom: date (waktu), lon (longitude), lat (latitude), dan precip_corrected_mm.
        """
        if input_csv_path is None:
            input_csv_path = DEFAULT_PKLG_GRID_PATH
        if output_csv_path is None:
            output_csv_path = DEFAULT_PKLG_CH_CORRECTED_PATH

        resolved_in = resolve_file_path(input_csv_path)
        if not os.path.exists(resolved_in):
            print(f"[!] File masukan grid tidak ditemukan di: {resolved_in}. Melewati pklg_ch_corrected.")
            return None

        df_full = self.apply_model_to_dataset(
            input_csv_path=resolved_in,
            output_csv_path=output_csv_path,
            model_pkl_path=model_pkl_path,
            dataset_label="pklg_ch_corrected.parquet (Full Grid)"
        )

        selected_cols = []
        for col_name in ["date", "lon", "lat", "precip_corrected_mm"]:
            if col_name in df_full.columns:
                selected_cols.append(col_name)

        df_filtered = df_full.select(selected_cols)
        out_p = Path(output_csv_path)
        df_filtered.write_parquet(out_p.with_suffix(".parquet"), compression="zstd")
        print(f"[✓] pklg_ch_corrected.parquet berhasil difilter ({len(selected_cols)} kolom: {selected_cols}) -> {out_p.with_suffix('.parquet')}")

        best_folder = os.path.join(self.base_models_dir, "best_model_precip")
        if os.path.exists(best_folder):
            local_path = Path(best_folder) / "pklg_ch_corrected.parquet"
            df_filtered.write_parquet(local_path, compression="zstd")
            print(f"[✓] Salinan disimpan di: {local_path}")

        return df_filtered

    # Alias
    generate_pklg_precip_corrected = generate_pklg_ch_corrected


if __name__ == "__main__":
    comparator = PrecipModelVersionComparator()
    comparator.compare_and_promote_best_model()
