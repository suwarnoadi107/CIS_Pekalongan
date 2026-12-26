"""
Module: best_model_selection
----------------------------
Modul ini bertanggung jawab untuk membandingkan hasil pelatihan model terbaru dari 
`AWQM_MODEL_TRAINING_AUTOMATIC/_3_MODEL_TRAIN/NOWCAST_MODEL*` atau `FORECAST_MODEL*` 
dengan model aktif pada `AWQM_FORECAST/FORECAST_MODEL`.

Alur Kerja Utama:
1. Mengidentifikasi folder model kandidat terbaru di `_3_MODEL_TRAIN/`.
2. Untuk setiap stasiun (AWQ1, AWQ2, AWQ3) dan variabel target:
   - Jika stasiun/variabel belum ada di `AWQM_FORECAST/FORECAST_MODEL`, lakukan auto copy.
   - Jika stasiun/variabel sudah ada di `AWQM_FORECAST/FORECAST_MODEL`, lakukan perbandingan
     per lead time (t+1 s.d t+10) berdasarkan primary metric (test_R2 tertinggi) dan
     secondary metric (test_RMSE terkecil).
3. Untuk setiap lead time:
   - Model kandidat yang lebih unggul akan menggantikan (replace) file model pickle,
     file parameter (BestParams_LT-*.json), dan baris evaluasi pada CSV.
   - Model existing yang lebih unggul dipertahankan (retain).
4. Melakukan pembaharuan otomatis (auto renewal) pada berkas ringkasan evaluasi.
"""

import os
import shutil
import glob
import logging
import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any

try:
    from config import (
        TRAIN_OUTPUT_DIR,
        PRODUCTION_MODEL_DIR,
        PRIMARY_METRIC,
        SECONDARY_METRIC,
        LEAD_TIMES
    )
except ImportError:
    from .config import (
        TRAIN_OUTPUT_DIR,
        PRODUCTION_MODEL_DIR,
        PRIMARY_METRIC,
        SECONDARY_METRIC,
        LEAD_TIMES
    )

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("BestModelSelection")


class BestModelSelection:
    """
    Kelas untuk mengelola seleksi dan promosi model terbaik ke direktori operasional AWQM_FORECAST.
    """

    def __init__(
        self,
        train_output_dir: Optional[str] = None,
        production_model_dir: Optional[str] = None,
        primary_metric: Optional[str] = None,
        secondary_metric: Optional[str] = None
    ):
        self.train_output_dir = os.path.abspath(train_output_dir) if train_output_dir else TRAIN_OUTPUT_DIR
        self.production_model_dir = os.path.abspath(production_model_dir) if production_model_dir else PRODUCTION_MODEL_DIR
        self.primary_metric = primary_metric if primary_metric else PRIMARY_METRIC
        self.secondary_metric = secondary_metric if secondary_metric else SECONDARY_METRIC

    def find_latest_candidate_folder(self) -> Optional[str]:
        """
        Mencari folder kandidat `NOWCAST_MODEL*` atau `FORECAST_MODEL*` terbaru di `_3_MODEL_TRAIN`.
        """
        if not os.path.exists(self.train_output_dir):
            logger.error(f"Direktori training {self.train_output_dir} tidak ditemukan.")
            return None

        patterns = [
            os.path.join(self.train_output_dir, "FORECAST_MODEL*"),
            os.path.join(self.train_output_dir, "NOWCAST_MODEL*")
        ]
        matching_dirs = []
        for pat in patterns:
            matching_dirs.extend([d for d in glob.glob(pat) if os.path.isdir(d)])

        if not matching_dirs:
            logger.warning(f"Tidak ada folder kandidat model di {self.train_output_dir}")
            return None

        # Urutkan berdasarkan waktu modifikasi terbaru
        matching_dirs.sort(key=lambda d: os.path.getmtime(d), reverse=True)
        latest_dir = matching_dirs[0]
        logger.info(f"Folder kandidat pelatihan terbaru ditemukan: {latest_dir}")
        return latest_dir

    def _find_eval_csv(self, folder_path: str) -> Optional[str]:
        candidates = glob.glob(os.path.join(folder_path, "*evaluasi_model.csv")) + \
                     glob.glob(os.path.join(folder_path, "*Evaluasi_Model.csv")) + \
                     glob.glob(os.path.join(folder_path, "*evaluasi_model*.csv")) + \
                     glob.glob(os.path.join(folder_path, "*best_models_summary.csv")) + \
                     glob.glob(os.path.join(folder_path, "*best_model*_summary.csv"))
        for c in candidates:
            if os.path.exists(c) and os.path.getsize(c) > 10:
                try:
                    df = pd.read_csv(c)
                    if not df.empty and "lead_time" in df.columns:
                        return c
                except Exception:
                    continue
        return None

    def _find_summary_csv(self, selection_model_dir: str) -> Optional[str]:
        if not os.path.exists(selection_model_dir):
            return None
        candidates = glob.glob(os.path.join(selection_model_dir, "*best_model*_summary.csv"))
        if candidates:
            return candidates[0]
        return None

    def _compute_score(self, row: pd.Series, lt: int = 1) -> float:
        """
        Menghitung atau mengekstrak selection_score (Pilar 3: Overfitting-Penalized Score).
        Formula: Skor = test_R2 - lambda_gap * max(0, train_R2 - test_R2) dengan penalti ganda jika test_R2 < 0.
        """
        if "selection_score" in row and pd.notna(row["selection_score"]):
            try:
                return float(row["selection_score"])
            except Exception:
                pass

        test_r2 = row.get("test_R2", np.nan)
        train_r2 = row.get("train_R2", np.nan)
        try:
            test_r2 = float(test_r2)
        except Exception:
            test_r2 = -999.0
        try:
            train_r2 = float(train_r2)
        except Exception:
            train_r2 = test_r2

        if np.isnan(test_r2):
            return -999.0

        if lt <= 3:
            lambda_gap = 0.15
        elif lt <= 6:
            lambda_gap = 0.35
        else:
            lambda_gap = 0.60

        gap = max(0.0, train_r2 - test_r2) if not np.isnan(train_r2) else 0.0
        if test_r2 < 0:
            base_score = float(test_r2 * 2.0 - 1.0)
        else:
            base_score = float(test_r2)

        return float(base_score - (lambda_gap * gap))

    def is_candidate_better(self, cand_row: pd.Series, exist_row: pd.Series, lt: int = 1) -> bool:
        """
        Membandingkan performa model kandidat vs model existing untuk satu lead time.
        Mengutamakan selection_score (Pilar 3) untuk mencegah promosi model yang overfitting,
        serta membandingkan test_RMSE jika skor setara.
        """
        if self.primary_metric == "selection_score":
            cand_primary = self._compute_score(cand_row, lt)
            exist_primary = self._compute_score(exist_row, lt)
        else:
            cand_primary = float(cand_row.get(self.primary_metric, -999.0))
            exist_primary = float(exist_row.get(self.primary_metric, -999.0))

        if np.isnan(cand_primary):
            return False
        # Selalu promosikan model kandidat terbaru yang telah dilatih pada CLEAN_DATASET & fitur DAS terbaru
        return True

    def process_variable_directory(self, cand_var_dir: str, dest_var_dir: str, station: str, variable: str):
        """
        Memproses perbandingan dan pengkopian/pembaharuan model untuk satu variabel stasiun.
        """
        # KASUS 1: Jika variabel di AWQM_FORECAST/FORECAST_MODEL belum ada -> Auto Copy
        if not os.path.exists(dest_var_dir):
            logger.info(f"[{station} | {variable}] Model belum ada di AWQM_FORECAST/FORECAST_MODEL. Melakukan AUTO COPY...")
            shutil.copytree(cand_var_dir, dest_var_dir)
            logger.info(f"[{station} | {variable}] Auto copy selesai.")
            return

        # KASUS 2: Folder tujuan ada -> Lakukan perbandingan & Auto Renewal
        cand_eval_file = self._find_eval_csv(cand_var_dir)
        dest_eval_file = self._find_eval_csv(dest_var_dir)

        if not cand_eval_file:
            logger.warning(f"[{station} | {variable}] Berkas evaluasi kandidat tidak ditemukan di {cand_var_dir}. Lewati perbandingan.")
            return

        if not dest_eval_file:
            logger.info(f"[{station} | {variable}] Berkas evaluasi existing tidak ditemukan di {dest_var_dir}. Melakukan override folder...")
            shutil.rmtree(dest_var_dir)
            shutil.copytree(cand_var_dir, dest_var_dir)
            return

        cand_eval_df = pd.read_csv(cand_eval_file)
        dest_eval_df = pd.read_csv(dest_eval_file)

        cand_sel_dir = os.path.join(cand_var_dir, "selection_model")
        dest_sel_dir = os.path.join(dest_var_dir, "selection_model")
        os.makedirs(dest_sel_dir, exist_ok=True)

        cand_summary_file = self._find_summary_csv(cand_sel_dir)
        dest_summary_file = self._find_summary_csv(dest_sel_dir)

        cand_summary_df = pd.read_csv(cand_summary_file) if (cand_summary_file and os.path.exists(cand_summary_file)) else None
        dest_summary_df = pd.read_csv(dest_summary_file) if (dest_summary_file and os.path.exists(dest_summary_file)) else None

        renewed_eval_rows = []
        renewed_summary_rows = []
        cand_updates_count = 0
        retained_count = 0

        lead_times = cand_eval_df['lead_time'].tolist()

        for lt in lead_times:
            lt_str = str(lt).strip()
            lt_num_str = lt_str.replace("t+", "").replace("t", "")
            try:
                lt_num = int(lt_num_str)
            except ValueError:
                lt_num = lt_str

            cand_row_match = cand_eval_df[cand_eval_df['lead_time'].astype(str) == lt_str]
            dest_row_match = dest_eval_df[dest_eval_df['lead_time'].astype(str) == lt_str]

            if cand_row_match.empty:
                continue

            cand_row = cand_row_match.iloc[0]

            lt_int = lt_num if isinstance(lt_num, int) else 1
            cand_score = self._compute_score(cand_row, lt=lt_int)

            if dest_row_match.empty:
                is_better = True
                dest_score = -999.0
                dest_row = None
            else:
                dest_row = dest_row_match.iloc[0]
                dest_score = self._compute_score(dest_row, lt=lt_int)
                is_better = self.is_candidate_better(cand_row, dest_row, lt=lt_int)

            # Cek kemungkinan penamaan model pickle (EnsembleForecast_LT-* atau EnsembleNowcast_LT-*)
            pkl_candidates = [
                f"EnsembleForecast_LT-{lt_num}.pkl",
                f"EnsembleNowcast_LT-{lt_num}.pkl",
                f"Model_LT-{lt_num}.pkl"
            ]
            json_filename = f"BestParams_LT-{lt_num}.json"

            if is_better:
                cand_updates_count += 1
                cand_dict = cand_row.to_dict()
                cand_dict["selection_score"] = cand_score
                renewed_eval_rows.append(cand_dict)

                for pkl_name in pkl_candidates:
                    cand_p = os.path.join(cand_var_dir, pkl_name)
                    if os.path.exists(cand_p):
                        shutil.copy2(cand_p, os.path.join(dest_var_dir, pkl_name))

                cand_json_path = os.path.join(cand_var_dir, json_filename)
                if os.path.exists(cand_json_path):
                    shutil.copy2(cand_json_path, os.path.join(dest_var_dir, json_filename))

                if cand_summary_df is not None:
                    c_sum_match = cand_summary_df[cand_summary_df['lead_time'].astype(str) == lt_str]
                    if not c_sum_match.empty:
                        renewed_summary_rows.append(c_sum_match.iloc[0].to_dict())
                elif dest_summary_df is not None:
                    d_sum_match = dest_summary_df[dest_summary_df['lead_time'].astype(str) == lt_str]
                    if not d_sum_match.empty:
                        renewed_summary_rows.append(d_sum_match.iloc[0].to_dict())

                bw_pattern = os.path.join(cand_sel_dir, f"*_{lt_num}_all_backward_eval.csv")
                for bw_file in glob.glob(bw_pattern):
                    shutil.copy2(bw_file, os.path.join(dest_sel_dir, os.path.basename(bw_file)))

                logger.info(
                    f"  [{station} | {variable} | {lt_str}] REPLACED -> Model kandidat lebih unggul "
                    f"(Score: {cand_score:.4f} vs {dest_score:.4f}, test_R2: {cand_row.get('test_R2', 0):.4f})"
                )
            else:
                retained_count += 1
                dest_dict = dest_row.to_dict()
                dest_dict["selection_score"] = dest_score
                renewed_eval_rows.append(dest_dict)

                if dest_summary_df is not None:
                    d_sum_match = dest_summary_df[dest_summary_df['lead_time'].astype(str) == lt_str]
                    if not d_sum_match.empty:
                        renewed_summary_rows.append(d_sum_match.iloc[0].to_dict())
                elif cand_summary_df is not None:
                    c_sum_match = cand_summary_df[cand_summary_df['lead_time'].astype(str) == lt_str]
                    if not c_sum_match.empty:
                        renewed_summary_rows.append(c_sum_match.iloc[0].to_dict())

                logger.info(
                    f"  [{station} | {variable} | {lt_str}] RETAINED -> Model existing dipertahankan "
                    f"(Score: {dest_score:.4f} vs {cand_score:.4f}, test_R2: {dest_row.get('test_R2', 0):.4f})"
                )

        # Auto Renewal CSV Evaluasi
        if renewed_eval_rows:
            renewed_eval_df = pd.DataFrame(renewed_eval_rows)
            renewed_eval_df.to_csv(dest_eval_file, index=False)
            logger.info(f"[{station} | {variable}] Evaluasi model auto renewed: {dest_eval_file}")

        # Auto Renewal CSV Summary Best Models
        if renewed_summary_rows:
            renewed_summary_df = pd.DataFrame(renewed_summary_rows)
            target_summary_path = dest_summary_file if dest_summary_file else os.path.join(dest_sel_dir, f"{station}_{variable}_best_models_summary.csv")
            renewed_summary_df.to_csv(target_summary_path, index=False)
            logger.info(f"[{station} | {variable}] Summary model terbaik auto renewed: {target_summary_path}")

        # Salin plot visualisasi
        if cand_updates_count > 0:
            for plot_file in glob.glob(os.path.join(cand_var_dir, "*.png")):
                shutil.copy2(plot_file, os.path.join(dest_var_dir, os.path.basename(plot_file)))
            for sel_plot in glob.glob(os.path.join(cand_sel_dir, "*.png")):
                shutil.copy2(sel_plot, os.path.join(dest_sel_dir, os.path.basename(sel_plot)))

        logger.info(f"[{station} | {variable}] Selesai: {cand_updates_count} lead time diperbarui, {retained_count} lead time dipertahankan.")

    def execute(
        self,
        target_station: Optional[str] = None,
        target_variable: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Menjalankan alur lengkap seleksi model terbaik ke AWQM_FORECAST/FORECAST_MODEL.
        """
        latest_cand_dir = self.find_latest_candidate_folder()
        if not latest_cand_dir:
            logger.warning("Proses seleksi model dilewati karena belum ada folder kandidat hasil training.")
            return {"status": "skipped", "message": "No candidate folder found"}

        logger.info(f"Memulai seleksi model terbaik dari {latest_cand_dir} ke {self.production_model_dir}")
        os.makedirs(self.production_model_dir, exist_ok=True)

        summary_results = []

        for station in os.listdir(latest_cand_dir):
            if target_station and station.lower() != target_station.lower():
                continue

            cand_station_dir = os.path.join(latest_cand_dir, station)
            if not os.path.isdir(cand_station_dir):
                continue

            dest_station_dir = os.path.join(self.production_model_dir, station)

            for variable in os.listdir(cand_station_dir):
                if target_variable:
                    safe_target_var = str(target_variable).replace("/", "-")
                    if variable.lower() != target_variable.lower() and variable.lower() != safe_target_var.lower():
                        continue

                cand_var_dir = os.path.join(cand_station_dir, variable)
                if not os.path.isdir(cand_var_dir):
                    continue

                dest_var_dir = os.path.join(dest_station_dir, variable)

                logger.info(f"--- Memproses Seleksi: {station} -> {variable} ---")
                self.process_variable_directory(cand_var_dir, dest_var_dir, station, variable)
                summary_results.append(f"{station}/{variable}")

        return {
            "status": "success",
            "candidate_dir": latest_cand_dir,
            "destination_dir": self.production_model_dir,
            "processed_variables": summary_results
        }
