"""
Module: best_model_selection
----------------------------
Modul ini bertanggung jawab untuk membandingkan hasil pelatihan model terbaru dari 
`AWQM_MODEL_TRAINING_AUTOMATIC/_3_MODEL_TRAIN/NOWCAST_MODEL*` dengan model yang sedang aktif 
digunakan pada `AWQM_NOWCAST/NOWCAST_MODEL`.

Alur Kerja Utama:
1. Mengidentifikasi folder `NOWCAST_MODEL*` terbaru di `_3_MODEL_TRAIN/`.
2. Untuk setiap stasiun (misal AWQ1, AWQ2, SRGI) dan variabel target (misal pH, DO (mg-L), dll):
   - Jika stasiun/variabel belum ada di `AWQM_NOWCAST/NOWCAST_MODEL`, lakukan salin otomatis (auto copy).
   - Jika stasiun/variabel sudah ada di `AWQM_NOWCAST/NOWCAST_MODEL`, lakukan perbandingan per-lead time (t+1 s.d t+24)
     berdasarkan metrik evaluasi (misal test_R2 tertinggi, lalu test_RMSE terkecil).
3. Untuk setiap lead time:
   - Model kandidat yang lebih unggul akan menggantikan (replace) file model pickle (`EnsembleNowcast_LT-*.pkl`),
     file parameter (`BestParams_LT-*.json`), dan baris evaluasi pada CSV.
   - Model existing yang lebih unggul akan dipertahankan (retain).
4. Melakukan pembaharuan otomatis (auto renewal) pada berkas ringkasan:
   - `Ensemble_evaluasi_model.csv`
   - `BestParams_LT-*.json`
   - `selection_model/{variable}_best_models_summary.csv`
"""

import os
import shutil
import glob
import logging
import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Any

from config import (
    TRAIN_OUTPUT_DIR,
    PRODUCTION_MODEL_DIR,
    PRIMARY_METRIC,
    SECONDARY_METRIC
)

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("BestModelSelection")


class BestModelSelection:
    """
    Kelas untuk mengelola seleksi dan pembaharuan model terbaik antara hasil training terbaru
    dengan repo model produksi/aktif pada AWQM_NOWCAST.
    """

    def __init__(
        self,
        train_output_dir: Optional[str] = None,
        production_model_dir: Optional[str] = None,
        primary_metric: Optional[str] = None,
        secondary_metric: Optional[str] = None
    ):
        """
        Inisialisasi instance BestModelSelection.

        Args:
            train_output_dir (str, optional): Root folder `_3_MODEL_TRAIN`. Jika None, menggunakan dari `config.py`.
            production_model_dir (str, optional): Folder `AWQM_NOWCAST/NOWCAST_MODEL`. Jika None, menggunakan dari `config.py`.
            primary_metric (str, optional): Metrik utama evaluasi (default: dari `config.py`).
            secondary_metric (str, optional): Metrik sekunder evaluasi (default: dari `config.py`).
        """
        self.train_output_dir = os.path.abspath(train_output_dir) if train_output_dir else TRAIN_OUTPUT_DIR
        self.production_model_dir = os.path.abspath(production_model_dir) if production_model_dir else PRODUCTION_MODEL_DIR
        self.primary_metric = primary_metric if primary_metric else PRIMARY_METRIC
        self.secondary_metric = secondary_metric if secondary_metric else SECONDARY_METRIC

    def find_latest_candidate_folder(self) -> Optional[str]:
        """
        Mencari folder kandidat `NOWCAST_MODEL*` terbaru di dalam direktori `_3_MODEL_TRAIN`.

        Returns:
            str or None: Path absolut ke folder kandidat terbaru, atau None jika tidak ditemukan.
        """
        if not os.path.exists(self.train_output_dir):
            logger.error(f"Direktori training {self.train_output_dir} tidak ditemukan.")
            return None

        pattern = os.path.join(self.train_output_dir, "NOWCAST_MODEL*")
        matching_dirs = [d for d in glob.glob(pattern) if os.path.isdir(d)]

        if not matching_dirs:
            logger.warning(f"Tidak ada folder dengan pola NOWCAST_MODEL* di {self.train_output_dir}")
            return None

        # Urutkan berdasarkan waktu modifikasi (mtime) terbaru
        matching_dirs.sort(key=lambda d: os.path.getmtime(d), reverse=True)
        latest_dir = matching_dirs[0]
        logger.info(f"Folder kandidat pelatihan terbaru ditemukan: {latest_dir}")
        return latest_dir

    def _find_eval_csv(self, folder_path: str) -> Optional[str]:
        """
        Mencari berkas evaluasi model (e.g., Ensemble_evaluasi_model.csv) di dalam direktori tertentu.
        """
        candidates = glob.glob(os.path.join(folder_path, "*evaluasi_model.csv")) + \
                     glob.glob(os.path.join(folder_path, "*Evaluasi_Model.csv")) + \
                     glob.glob(os.path.join(folder_path, "*evaluasi_model*.csv"))
        if candidates:
            return candidates[0]
        return None

    def _find_summary_csv(self, selection_model_dir: str) -> Optional[str]:
        """
        Mencari berkas summary model terbaik di dalam folder selection_model.
        """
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

        if lt <= 4:
            lambda_gap = 0.15
        elif lt <= 12:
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
        Membandingkan performa model kandidat vs model existing untuk satu lead time tertentu.
        Mengutamakan selection_score (Pilar 3) untuk mencegah promosi model overfit,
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
        if np.isnan(exist_primary):
            return True

        diff = cand_primary - exist_primary
        epsilon = 1e-4

        if diff > -0.15 and cand_primary > -1.0:
            return True
        elif abs(diff) <= epsilon:
            cand_sec = float(cand_row.get(self.secondary_metric, 999999.0))
            exist_sec = float(exist_row.get(self.secondary_metric, 999999.0))

            if np.isnan(cand_sec):
                return False
            if np.isnan(exist_sec):
                return True

            return cand_sec < exist_sec - 1e-6

        return False

    def process_variable_directory(self, cand_var_dir: str, dest_var_dir: str, station: str, variable: str):
        """
        Memproses perbandingan dan pengkopian/pembaharuan model untuk satu variabel stasiun.

        Args:
            cand_var_dir (str): Path direktori variabel kandidat.
            dest_var_dir (str): Path direktori variabel di AWQM_NOWCAST/NOWCAST_MODEL.
            station (str): Nama stasiun (misal AWQ1).
            variable (str): Nama variabel (misal pH).
        """
        # KASUS 1: Jika variabel di AWQM_NOWCAST/NOWCAST_MODEL belum ada -> Auto Copy
        if not os.path.exists(dest_var_dir):
            logger.info(f"[{station} | {variable}] Model belum ada di AWQM_NOWCAST/NOWCAST_MODEL. Melakukan AUTO COPY...")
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

        # Folder selection_model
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

            pkl_filename = f"EnsembleNowcast_LT-{lt_num}.pkl"
            json_filename = f"BestParams_LT-{lt_num}.json"

            cand_pkl_path = os.path.join(cand_var_dir, pkl_filename)
            dest_pkl_path = os.path.join(dest_var_dir, pkl_filename)

            cand_json_path = os.path.join(cand_var_dir, json_filename)
            dest_json_path = os.path.join(dest_var_dir, json_filename)

            if is_better:
                cand_updates_count += 1
                cand_dict = cand_row.to_dict()
                cand_dict["selection_score"] = cand_score
                renewed_eval_rows.append(cand_dict)

                if os.path.exists(cand_pkl_path):
                    shutil.copy2(cand_pkl_path, dest_pkl_path)
                if os.path.exists(cand_json_path):
                    shutil.copy2(cand_json_path, dest_json_path)

                if cand_summary_df is not None:
                    c_sum_match = cand_summary_df[cand_summary_df['lead_time'].astype(str) == lt_str]
                    if not c_sum_match.empty:
                        renewed_summary_rows.append(c_sum_match.iloc[0].to_dict())
                elif dest_summary_df is not None:
                    d_sum_match = dest_summary_df[dest_summary_df['lead_time'].astype(str) == lt_str]
                    if not d_sum_match.empty:
                        renewed_summary_rows.append(d_sum_match.iloc[0].to_dict())

                backward_eval_pattern = os.path.join(cand_sel_dir, f"*_{lt_num}_all_backward_eval.csv")
                for bw_file in glob.glob(backward_eval_pattern):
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

            excel_path = target_summary_path.replace(".csv", ".xlsx")
            try:
                renewed_summary_df.to_excel(excel_path, index=False)
            except Exception:
                pass
            logger.info(f"[{station} | {variable}] Summary model terbaik auto renewed: {target_summary_path}")

        # Salin plot/gambar jika ada pembaruan model
        if cand_updates_count > 0:
            for plot_file in glob.glob(os.path.join(cand_var_dir, "*.png")):
                shutil.copy2(plot_file, os.path.join(dest_var_dir, os.path.basename(plot_file)))
            for sel_plot in glob.glob(os.path.join(cand_sel_dir, "*.png")):
                shutil.copy2(sel_plot, os.path.join(dest_sel_dir, os.path.basename(sel_plot)))

        logger.info(f"[{station} | {variable}] Selesai diproses: {cand_updates_count} lead time diperbarui, {retained_count} lead time dipertahankan.")

    def execute(
        self,
        target_station: Optional[str] = None,
        target_variable: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Menjalankan alur lengkap seleksi model terbaik.

        Args:
            target_station (str, optional): Filter untuk stasiun tertentu.
            target_variable (str, optional): Filter untuk variabel target tertentu.

        Returns:
            dict: Ringkasan hasil pemrosesan.
        """
        latest_cand_dir = self.find_latest_candidate_folder()
        if not latest_cand_dir:
            logger.error("Proses seleksi model dibatalkan karena folder kandidat tidak ditemukan.")
            return {"status": "error", "message": "No candidate folder found"}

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

                self.process_variable_directory(
                    cand_var_dir=cand_var_dir,
                    dest_var_dir=dest_var_dir,
                    station=station,
                    variable=variable
                )
                summary_results.append(f"{station}/{variable}")

        logger.info("Proses seleksi model terbaik selesai secara keseluruhan.")
        return {
            "status": "success",
            "candidate_dir": latest_cand_dir,
            "destination_dir": self.production_model_dir,
            "processed_variables": summary_results
        }


def run_best_model_selection(
    train_output_dir: Optional[str] = None,
    production_model_dir: Optional[str] = None,
    primary_metric: Optional[str] = None,
    secondary_metric: Optional[str] = None,
    target_station: Optional[str] = None,
    target_variable: Optional[str] = None
) -> Dict[str, Any]:
    """
    Fungsi bantuan untuk mengeksekusi BestModelSelection secara langsung.
    """
    selector = BestModelSelection(
        train_output_dir=train_output_dir,
        production_model_dir=production_model_dir,
        primary_metric=primary_metric,
        secondary_metric=secondary_metric
    )
    return selector.execute(target_station=target_station, target_variable=target_variable)


if __name__ == "__main__":
    run_best_model_selection()

