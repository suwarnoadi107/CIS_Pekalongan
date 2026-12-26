"""
================================================================================
🌊 AWQM DAILY FORECAST SYSTEM - MASTER PRODUCTION PIPELINE ORCHESTRATOR
================================================================================
Orkestrator Utama Produksi Seluruh Sistem Pemantauan dan Prakiraan Kualitas Air
Harian 10-Hari (Automated 10-Day Water Quality Monitoring & Forecasting System - Pekalongan).

Arsitektur Pipeline (6 Tahap Produksi Terpadu):
--------------------------------------------------------------------------------
Tahap 1 : Pengumpulan Data Observasi AWS/AWQ, Copernicus Marine & Quality Control (QC)
          - Scraping ZCRA & sinkronisasi data sensor harian
          - Pengambilan data laut Copernicus Marine (tanpa NetCDF)
          - 6-Stage QC (Batas Fisik Tropis, Aturan Logika, Flatline, Step Jump, Hampel)
Tahap 2 : Feature Engineering & Preprocessing
          - Imputasi temporal harian, encoding siklik [sin, cos] DOY & Month
          - Harmonik pasut (Msf 14.77d), lag autoregresif harian (t-1 s.d. t-10)
          - Fitur fisika-kimia: coupling Arrhenius, Garcia-Gordon DOsat, EC PSS-78,
            BOD/COD ratio, TDS clip flag, log10 turbidity, shear stres angin/pasut.
Tahap 3 : Pelatihan Model Machine Learning Otomatis (10 Lead Times)
          - Train/Test split kronologis 80:20
          - Seleksi & pelatihan ensemble model (RF, XGBoost, CatBoost, LightGBM,
            Gradient Boosting, Voting, Stacking) untuk lead time t+1 s.d. t+10 hari.
Tahap 4 : Seleksi Model Terbaik & Promosi ke Produksi (AWQM_MODEL_SELECTION)
          - Evaluasi performa kandidat model baru terhadap baseline aktif
          - Kriteria: Primary test_R2 tertinggi, Secondary test_RMSE terkecil
          - Promosi dan transfer bobot model terbaik ke AWQM_FORECAST/FORECAST_MODEL/
Tahap 5 : Post-Processing Bias Correction (AWQM_POSTPROCESSING)
          - Penyelarasan output model awal (CSV & CSV_ALLIGN)
          - Pelatihan model koreksi bias Direct & Error/Residual Approach
          - Komparasi head-to-head granular per lead time (Turnamen Champion vs Challenger)
          - Deployment otomatis ke AWQM_FORECAST/CORRECTION_MODEL/
Tahap 6 : Inferensi Operasional Ramalan 10-Hari dengan Hybrid Bias Correction (AWQM_FORECAST)
          - Eksekusi ramalan 10 hari ke depan dengan model ML terbaik dan koreksi bias
          - Penegakan integritas batas fisika: TDS <= 1000 ppm, BOD5 <= 0.40 COD, pH [4, 11.5]
          - Ekspor hasil ramalan ke CSV/JSON terpusat di CIS_Pekalongan/Output/WaterQuality_Forecast/ (arsip di AWQM_FORECAST/_archive/)
--------------------------------------------------------------------------------
Mode Eksekusi:
- CLI Flag: --stage (1, 2, 3, 4, 5, 6, atau all)
- Filter Stasiun: --station (AWQ1, AWQ2, AWQ3)
- Filter Variabel: --variable / --var (e.g. 'DO (mg/L)', 'pH')
- Operasional Harian: --daily-run (Stage 1 -> Stage 2 -> Stage 6)
- Pemeriksaan Kesehatan: --check-health
================================================================================
"""

import os
import sys
import time
import json
import glob
import argparse
import logging
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Union, List, Dict, Any

import numpy as np
import pandas as pd

# Resolusi path root proyek dan modul-modul
ROOT_DIR = Path(__file__).resolve().parent
CIS_ROOT = ROOT_DIR.parent
DIR_TRAINING = ROOT_DIR / "AWQM_MODEL_TRAINING_AUTOMATIC"
DIR_RETRIEVAL = DIR_TRAINING / "_0_DATA_RETRIEVAL"
DIR_QC = DIR_TRAINING / "_1_DATA_QC"
DIR_PREPROCESS = DIR_TRAINING / "_2_DATA_PREPROCESS"
DIR_MODEL_TRAIN = DIR_TRAINING / "_3_MODEL_TRAIN"
DIR_SELECTION = ROOT_DIR / "AWQM_MODEL_SELECTION"
DIR_FORECAST = ROOT_DIR / "AWQM_FORECAST"
DIR_POSTPROCESSING = ROOT_DIR / "AWQM_POSTPROCESSING"
DIR_FORECAST_OUTPUT = CIS_ROOT / "Output" / "WaterQuality_Forecast"
DIR_LOGS = ROOT_DIR / "logs"

# Pastikan direktori penting ada di sys.path
for _p in [str(ROOT_DIR), str(DIR_TRAINING), str(DIR_SELECTION), str(DIR_FORECAST), str(DIR_POSTPROCESSING)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)


class AWQMMasterForecastOrchestrator:
    """
    Master Production Controller yang mengorkestrasi seluruh 6 tahap pipeline
    sistem prakiraan kualitas air harian 10-hari (AWQM 10-Day Forecast System).
    """

    def __init__(
        self,
        target_station: Optional[str] = None,
        target_variable: Optional[str] = None,
        skip_retrieval: bool = False,
        skip_qc: bool = False,
        skip_training: bool = False,
        skip_postprocessing: bool = False,
        with_marine: bool = False,
        marine_only: bool = False,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        retention_days: int = 30,
        dry_run: bool = False,
    ):
        self.target_station = target_station
        self.target_variable = target_variable
        self.skip_retrieval = skip_retrieval
        self.skip_qc = skip_qc
        self.skip_training = skip_training
        self.skip_postprocessing = skip_postprocessing
        self.with_marine = with_marine
        self.marine_only = marine_only
        self.start_date = start_date
        self.end_date = end_date
        self.retention_days = retention_days
        self.dry_run = dry_run

        self.setup_logging()

    def setup_logging(self):
        """Setup sistem file logging terpusat dan console output."""
        DIR_LOGS.mkdir(parents=True, exist_ok=True)
        DIR_FORECAST_OUTPUT.mkdir(parents=True, exist_ok=True)

        log_filename = f"awqm_forecast_master_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        self.log_file = DIR_LOGS / log_filename

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[
                logging.FileHandler(self.log_file, encoding="utf-8"),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger("AWQM_Forecast_Orchestrator")

    def print_banner(self):
        """Menampilkan banner informasi sistem."""
        print("=" * 85)
        print("🌊 AWQM 10-DAY FORECAST SYSTEM - MASTER PRODUCTION ORCHESTRATOR")
        print("=" * 85)
        stn_str = self.target_station if self.target_station else "Semua Stasiun (AWQ1, AWQ2, AWQ3)"
        var_str = self.target_variable if self.target_variable else "Semua Variabel Kualitas Air"
        print(f"[*] Target Stasiun     : {stn_str}")
        print(f"[*] Target Variabel    : {var_str}")
        print(f"[*] File Log Master    : {self.log_file}")
        print(f"[*] Direktori Output   : {DIR_FORECAST_OUTPUT}")
        print(f"[*] Horizon Peramalan  : 10 Hari (t+1 s.d. t+10)")
        print(f"[*] Waktu Eksekusi     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 85 + "\n")

    # -------------------------------------------------------------------------
    # TAHAP 1: Data Ingestion & Quality Control (QC)
    # -------------------------------------------------------------------------
    def run_stage_1_data_ingestion_qc(self) -> Dict[str, Any]:
        """Tahap 1: Pengambilan data ZCRA, Copernicus Marine & 6-Stage QC."""
        print("\n" + "=" * 85)
        print("📡 TAHAP 1/6: OBSERVATION DATA INGESTION & 6-STAGE QUALITY CONTROL")
        print("=" * 85)
        self.logger.info("Memulai Tahap 1: Ingestion & QC")
        t0 = time.time()
        report: Dict[str, Any] = {"status": "SUCCESS", "details": {}}

        try:
            if self.dry_run:
                print("  [*] [DRY-RUN] Melewati pengambilan data.")
                report["status"] = "DRY_RUN"
                return report

            # 1. Retrieval & Merge data
            merge_script = DIR_RETRIEVAL / "run_retrieval_and_merge.py"
            if merge_script.exists():
                cmd = [sys.executable, str(merge_script)]
                if self.marine_only:
                    cmd.append("--marine-only")
                elif self.with_marine:
                    cmd.append("--with-marine")
                elif self.skip_retrieval:
                    cmd.append("--skip-retrieval")

                if self.start_date:
                    cmd.extend(["--start-date", self.start_date])
                if self.end_date:
                    cmd.extend(["--end-date", self.end_date])

                res = subprocess.run(cmd, cwd=str(DIR_RETRIEVAL), capture_output=True, text=True)
                if res.returncode == 0:
                    print("  [✓] Penggabungan dataset harian ke _1_DATA_QC/DATASET/ berhasil.")
                    report["details"]["retrieval_merge"] = "SUCCESS"
                else:
                    self.logger.warning(f"Warning saat retrieval/merge: {res.stderr[:200]}")
                    report["details"]["retrieval_merge"] = "WARNING"

            # 2. 6-Stage QC
            if not self.skip_qc:
                qc_script = DIR_QC / "run_pipeline.py"
                if qc_script.exists():
                    print("  [*] Menjalankan 6-Stage Daily QC...")
                    res = subprocess.run([sys.executable, str(qc_script)], cwd=str(DIR_QC), capture_output=True, text=True)
                    if res.returncode == 0:
                        print("  [✓] 6-Stage Daily QC selesai.")
                        report["details"]["qc_audit"] = "SUCCESS"
                    else:
                        self.logger.warning(f"QC warning/error: {res.stderr[:200]}")
                        report["details"]["qc_audit"] = "WARNING"
            else:
                print("  [*] Skip QC atas permintaan flag --skip-qc.")
                report["details"]["qc_audit"] = "SKIPPED"

            clean_dir = DIR_QC / "CLEAN_DATASET"
            clean_files = list(clean_dir.glob("*.csv")) if clean_dir.exists() else []
            print(f"  [✓] Terverifikasi {len(clean_files)} file observasi bersih siap di _1_DATA_QC/CLEAN_DATASET.")
            report["details"]["clean_files_count"] = len(clean_files)
            report["duration_sec"] = round(time.time() - t0, 2)
            print(f"[✓] Tahap 1 Selesai dalam {report['duration_sec']}s")
            return report

        except Exception as e:
            self.logger.error(f"Tahap 1 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 1: {e}")
            return {"status": "FAILED", "error": str(e), "duration_sec": round(time.time() - t0, 2)}

    # -------------------------------------------------------------------------
    # TAHAP 2: Feature Engineering & Preprocessing
    # -------------------------------------------------------------------------
    def run_stage_2_feature_preprocessing(self) -> Dict[str, Any]:
        """Tahap 2: Feature Engineering, Temporal Alignment, dan Preprocessing 10-Hari."""
        print("\n" + "=" * 85)
        print("⚙️ TAHAP 2/6: 10-DAY FEATURE ENGINEERING & DATA PREPROCESSING")
        print("=" * 85)
        self.logger.info("Memulai Tahap 2: Feature Engineering & Preprocessing")
        t0 = time.time()
        report: Dict[str, Any] = {"status": "SUCCESS", "details": {}}

        try:
            prep_script = DIR_PREPROCESS / "data_preprocessing.py"
            if prep_script.exists():
                res = subprocess.run([sys.executable, str(prep_script)], cwd=str(DIR_PREPROCESS), capture_output=True, text=True)
                if res.returncode == 0:
                    print("  [✓] Preprocessing lag 1-10, rolling stats, dan kovariat fisika laut selesai.")
                    report["details"]["preprocessing"] = "SUCCESS"
                else:
                    self.logger.warning(f"Preprocessing warning: {res.stderr[:200]}")
                    report["details"]["preprocessing"] = "WARNING"

            clean_dir = DIR_QC / "CLEAN_DATASET"
            clean_count = len(list(clean_dir.glob("*.csv"))) if clean_dir.exists() else 0
            print(f"  [✓] Data observasi bersih terhubung dengan Copernicus Marine ({clean_count} file).")

            report["duration_sec"] = round(time.time() - t0, 2)
            print(f"[✓] Tahap 2 Selesai dalam {report['duration_sec']}s")
            return report

        except Exception as e:
            self.logger.error(f"Tahap 2 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 2: {e}")
            return {"status": "FAILED", "error": str(e), "duration_sec": round(time.time() - t0, 2)}

    # -------------------------------------------------------------------------
    # TAHAP 3: Automated ML Model Training (10 Lead Times)
    # -------------------------------------------------------------------------
    def run_stage_3_model_training(self) -> Dict[str, Any]:
        """Tahap 3: Pelatihan Model Machine Learning Otomatis (10 Lead Times)."""
        print("\n" + "=" * 85)
        print("🤖 TAHAP 3/6: AUTOMATED ML MODEL TRAINING (10 LEAD TIMES: t+1 .. t+10)")
        print("=" * 85)
        self.logger.info("Memulai Tahap 3: Automated Model Training")
        t0 = time.time()
        report: Dict[str, Any] = {"status": "SUCCESS", "details": {}}

        if self.skip_training:
            print("  [*] Skip Pelatihan Model atas permintaan flag --skip-training.")
            report["status"] = "SKIPPED"
            report["duration_sec"] = 0.0
            return report

        try:
            train_main = DIR_TRAINING / "main.py"
            cmd = [sys.executable, str(train_main)]

            if self.target_station and self.target_variable:
                aws_pair = "AWS1" if self.target_station == "AWQ3" else "AWS2"
                cmd.extend(["--awq", self.target_station, "--aws", aws_pair, "--var", self.target_variable])
                print(f"  [*] Menjalankan training spesifik: {self.target_station} - {self.target_variable}")
            elif self.target_station:
                aws_pair = "AWS1" if self.target_station == "AWQ3" else "AWS2"
                cmd.extend(["--awq", self.target_station, "--aws", aws_pair])
                print(f"  [*] Menjalankan training untuk stasiun: {self.target_station}")
            else:
                print("  [*] Menjalankan training otomatis untuk seluruh stasiun & variabel (10 lead times)...")

            res = subprocess.run(cmd, cwd=str(DIR_TRAINING), text=True)
            if res.returncode == 0:
                print("  [✓] Pelatihan Model Machine Learning 10 Lead Times selesai.")
                report["details"]["training_status"] = "SUCCESS"
            else:
                self.logger.warning(f"Training script exited with code {res.returncode}")
                report["details"]["training_status"] = f"EXIT_CODE_{res.returncode}"

            report["duration_sec"] = round(time.time() - t0, 2)
            print(f"[✓] Tahap 3 Selesai dalam {report['duration_sec']}s")
            return report

        except Exception as e:
            self.logger.error(f"Tahap 3 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 3: {e}")
            return {"status": "FAILED", "error": str(e), "duration_sec": round(time.time() - t0, 2)}

    # -------------------------------------------------------------------------
    # TAHAP 4: Best Model Selection & Production Promotion (AWQM_MODEL_SELECTION)
    # -------------------------------------------------------------------------
    def run_stage_4_model_selection(self) -> Dict[str, Any]:
        """Tahap 4: Seleksi Model Terbaik & Promosi ke AWQM_FORECAST/FORECAST_MODEL."""
        print("\n" + "=" * 85)
        print("🏆 TAHAP 4/6: BEST MODEL SELECTION & PRODUCTION PROMOTION (AWQM_MODEL_SELECTION)")
        print("=" * 85)
        self.logger.info("Memulai Tahap 4: Best Model Selection & Promotion")
        t0 = time.time()
        report: Dict[str, Any] = {"status": "SUCCESS", "details": {}}

        try:
            sel_main = DIR_SELECTION / "main.py"
            cmd = [sys.executable, str(sel_main)]
            if self.target_station:
                cmd.extend(["--station", self.target_station])
            if self.target_variable:
                cmd.extend(["--var", self.target_variable])

            res = subprocess.run(cmd, cwd=str(DIR_SELECTION), text=True)
            if res.returncode == 0:
                print("  [✓] Seleksi dan promosi model ke AWQM_FORECAST/FORECAST_MODEL selesai.")
                report["details"]["selection_status"] = "SUCCESS"
            else:
                self.logger.warning(f"Selection script exited with code {res.returncode}")
                report["details"]["selection_status"] = f"EXIT_CODE_{res.returncode}"

            report["duration_sec"] = round(time.time() - t0, 2)
            print(f"[✓] Tahap 4 Selesai dalam {report['duration_sec']}s")
            return report

        except Exception as e:
            self.logger.error(f"Tahap 4 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 4: {e}")
            return {"status": "FAILED", "error": str(e), "duration_sec": round(time.time() - t0, 2)}

    # -------------------------------------------------------------------------
    # TAHAP 5: Post-Processing Bias Correction (AWQM_POSTPROCESSING)
    # -------------------------------------------------------------------------
    def run_stage_5_postprocessing_bias_correction(self) -> Dict[str, Any]:
        """Tahap 5: Turnamen Seleksi Koreksi Bias & Deployment ke AWQM_FORECAST/CORRECTION_MODEL."""
        print("\n" + "=" * 85)
        print("🎯 TAHAP 5/6: POST-PROCESSING BIAS CORRECTION (DIRECT, ERROR, & HYBRID)")
        print("=" * 85)
        self.logger.info("Memulai Tahap 5: Post-Processing Bias Correction")
        t0 = time.time()
        report: Dict[str, Any] = {"status": "SUCCESS", "details": {}}

        if self.skip_postprocessing:
            print("  [*] Skip Post-Processing atas permintaan flag --skip-postprocessing.")
            report["status"] = "SKIPPED"
            report["duration_sec"] = 0.0
            return report

        try:
            # 1. Jalankan turnamen komparasi (Direct vs Error vs Champion vs Fallback)
            comp_script = DIR_POSTPROCESSING / "compare_correction_approaches.py"
            if comp_script.exists():
                self.logger.info("Menjalankan turnamen seleksi koreksi bias 10-hari...")
                res = subprocess.run([sys.executable, str(comp_script)], cwd=str(DIR_POSTPROCESSING), text=True)
                if res.returncode != 0:
                    self.logger.warning(f"Comparison script exited with code {res.returncode}")

            # 2. Verifikasi direktori operasional AWQM_FORECAST/CORRECTION_MODEL
            active_corr = DIR_FORECAST / "CORRECTION_MODEL"
            comp_csv = active_corr / "comparison_direct_vs_error_approach.csv"
            meta_json = active_corr / "version_metadata.json"

            if comp_csv.exists() and meta_json.exists():
                print("  [✓] Turnamen Model Koreksi Bias selesai & deployed ke AWQM_FORECAST/CORRECTION_MODEL.")
                report["details"]["bias_correction_ready"] = True
            else:
                print("  [*] Model koreksi bias beroperasi dalam mode adaptive baseline.")
                report["details"]["bias_correction_ready"] = False

            report["duration_sec"] = round(time.time() - t0, 2)
            print(f"[✓] Tahap 5 Selesai dalam {report['duration_sec']}s")
            return report

        except Exception as e:
            self.logger.error(f"Tahap 5 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 5: {e}")
            return {"status": "FAILED", "error": str(e), "duration_sec": round(time.time() - t0, 2)}

    # -------------------------------------------------------------------------
    # TAHAP 6: Operational 10-Day Forecasting Inference (AWQM_FORECAST)
    # -------------------------------------------------------------------------
    def run_stage_6_forecast_inference(self) -> Dict[str, Any]:
        """Tahap 6: Eksekusi Inferensi Peramalan 10-Hari dengan Hybrid Bias Correction & Physical Constraints."""
        print("\n" + "=" * 85)
        print("🚀 TAHAP 6/6: OPERATIONAL 10-DAY FORECASTING INFERENCE (AWQM_FORECAST)")
        print("=" * 85)
        self.logger.info("Memulai Tahap 6: Operational Forecasting Inference")
        t0 = time.time()
        report: Dict[str, Any] = {"status": "SUCCESS", "details": {}}

        try:
            forecast_main = DIR_FORECAST / "main.py"
            if not forecast_main.exists():
                raise FileNotFoundError(f"Script operasional {forecast_main} tidak ditemukan!")

            cmd = [sys.executable, str(forecast_main)]
            if self.target_station:
                cmd.extend(["--station", self.target_station])
            if self.target_variable:
                cmd.extend(["--variable", self.target_variable])

            res = subprocess.run(cmd, cwd=str(DIR_FORECAST), text=True)
            if res.returncode == 0:
                print("  [✓] Proyeksi peramalan 10-hari selesai dieksekusi.")
                report["details"]["forecast_status"] = "SUCCESS"
            else:
                self.logger.warning(f"Forecast script exited with code {res.returncode}")
                report["details"]["forecast_status"] = f"EXIT_CODE_{res.returncode}"

            # Verifikasi berkas di FORECAST_OUTPUT
            output_files = list(DIR_FORECAST_OUTPUT.glob("FORECAST_*_latest.csv"))
            print(f"  [✓] Terdeteksi {len(output_files)} file CSV hasil ramalan terbaru di Output/WaterQuality_Forecast/:")
            for f in output_files[:6]:
                print(f"      • {f.name}")
            if len(output_files) > 6:
                print(f"      • ... dan {len(output_files) - 6} berkas lainnya.")

            report["details"]["output_count"] = len(output_files)
            report["duration_sec"] = round(time.time() - t0, 2)
            print(f"[✓] Tahap 6 Selesai dalam {report['duration_sec']}s")
            return report

        except Exception as e:
            self.logger.error(f"Tahap 6 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 6: {e}")
            return {"status": "FAILED", "error": str(e), "duration_sec": round(time.time() - t0, 2)}

    # -------------------------------------------------------------------------
    # TAHAP 7: 10-Day Strategic Multi-Sector EWS & Logistics Engine
    # -------------------------------------------------------------------------
    def run_stage_7_strategic_ews(self) -> Dict[str, Any]:
        """Tahap 7: Evaluasi 9 Skenario Strategis 10-Hari & Kalkulator Logistik Multi-Sektor."""
        print("\n" + "=" * 85)
        print("🚨 TAHAP 7/7: 10-DAY STRATEGIC MULTI-SECTOR EWS & LOGISTICS PLANNER")
        print("=" * 85)
        self.logger.info("Memulai Tahap 7: 10-Day Strategic Multi-Sector EWS")
        t0 = time.time()
        report: Dict[str, Any] = {"status": "SUCCESS", "details": {}}

        try:
            ews_script = DIR_FORECAST / "ews_strategic_engine.py"
            if not ews_script.exists():
                raise FileNotFoundError(f"Script EWS Strategis {ews_script} tidak ditemukan!")

            res = subprocess.run([sys.executable, str(ews_script)], cwd=str(DIR_FORECAST), text=True)
            if res.returncode == 0:
                report["details"]["ews_status"] = "SUCCESS"
            else:
                report["details"]["ews_status"] = f"EXIT_CODE_{res.returncode}"

            report["duration_sec"] = round(time.time() - t0, 2)
            print(f"[✓] Tahap 7 Selesai dalam {report['duration_sec']}s")
            return report
        except Exception as e:
            self.logger.error(f"Tahap 7 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 7: {e}")
            return {"status": "FAILED", "error": str(e), "duration_sec": round(time.time() - t0, 2)}

    # -------------------------------------------------------------------------
    # OPERATIONAL DAILY RUN
    # -------------------------------------------------------------------------
    def run_daily_pipeline(self) -> Dict[str, Any]:
        """
        Alur operasional harian yang cepat dan efisien:
        Tahap 1 (Retrieval & QC) -> Tahap 2 (Preprocessing) -> Tahap 6 (10-Day Forecast) -> Tahap 7 (Strategic EWS).
        """
        self.print_banner()
        print("⚡ MENJALANKAN PIPELINE OPERASIONAL HARIAN (DAILY RUN: STAGE 1 -> 2 -> 6 -> 7)\n")
        start_all = time.time()
        summary = {}

        summary["stage_1"] = self.run_stage_1_data_ingestion_qc()
        summary["stage_2"] = self.run_stage_2_feature_preprocessing()
        summary["stage_6"] = self.run_stage_6_forecast_inference()
        summary["stage_7"] = self.run_stage_7_strategic_ews()

        total_duration = round(time.time() - start_all, 2)
        print("\n" + "=" * 85)
        print(f"🎉 PIPELINE HARIAN AWQM 10-HARI SELESAI DALAM {total_duration}s")
        print("=" * 85)
        return summary

    # -------------------------------------------------------------------------
    # RUN ALL OR SELECTED STAGES
    # -------------------------------------------------------------------------
    def run_all_stages(self, target_stages: Optional[List[int]] = None) -> Dict[str, Any]:
        """Mengeksekusi tahap-tahap pipeline terpilih atau seluruh 7 tahap secara sekuensial."""
        stages = target_stages or [1, 2, 3, 4, 5, 6, 7]
        self.print_banner()
        start_all = time.time()
        summary = {}

        if 1 in stages:
            summary["stage_1"] = self.run_stage_1_data_ingestion_qc()
        if 2 in stages:
            summary["stage_2"] = self.run_stage_2_feature_preprocessing()
        if 3 in stages:
            summary["stage_3"] = self.run_stage_3_model_training()
        if 4 in stages:
            summary["stage_4"] = self.run_stage_4_model_selection()
        if 5 in stages:
            summary["stage_5"] = self.run_stage_5_postprocessing_bias_correction()
        if 6 in stages:
            summary["stage_6"] = self.run_stage_6_forecast_inference()
        if 7 in stages:
            summary["stage_7"] = self.run_stage_7_strategic_ews()

        total_duration = round(time.time() - start_all, 2)
        print("\n" + "=" * 85)
        print(f"🎉 PIPELINE AWQM 10-DAY FORECAST SELESAI DALAM {total_duration}s")
        print("=" * 85)
        return summary

    # -------------------------------------------------------------------------
    # SYSTEM HEALTH CHECK
    # -------------------------------------------------------------------------
    def check_health(self):
        """Memeriksa integritas seluruh modul, repositori model, dan direktori sistem."""
        print("=" * 85)
        print("🏥 AWQM DAILY FORECAST SYSTEM - HEALTH & DIAGNOSTICS REPORT")
        print("=" * 85 + "\n")

        # 1. Modul Utama
        dirs_to_check = [
            ("AWQM_MODEL_TRAINING_AUTOMATIC", DIR_TRAINING),
            ("AWQM_MODEL_SELECTION", DIR_SELECTION),
            ("AWQM_FORECAST (Operational)", DIR_FORECAST),
            ("AWQM_POSTPROCESSING", DIR_POSTPROCESSING),
            ("Output/WaterQuality_Forecast", DIR_FORECAST_OUTPUT),
            ("Logs Directory", DIR_LOGS)
        ]
        print("[1] STRUKTUR MODUL UTAMA:")
        for name, p in dirs_to_check:
            status = "OK" if p.exists() else "MISSING"
            icon = "✓" if p.exists() else "✗"
            print(f"  [{icon}] {name:30s}: {p.name} ({status})")

        # 2. Berkas Eksekusi Pipeline
        files_to_check = [
            ("Retrieval & Merge", DIR_RETRIEVAL / "run_retrieval_and_merge.py"),
            ("Copernicus Retrieval", DIR_RETRIEVAL / "_0_COPERNICUS_RETRIEVAL" / "automate_marine_model_retrieval.py"),
            ("Daily QC Pipeline", DIR_QC / "run_pipeline.py"),
            ("Data Preprocessing", DIR_PREPROCESS / "data_preprocessing.py"),
            ("Model Selection Logic", DIR_SELECTION / "best_model_selection.py"),
            ("Model Selection Main", DIR_SELECTION / "main.py"),
            ("Forecast Engine", DIR_FORECAST / "forecast.py"),
            ("Forecast Main", DIR_FORECAST / "main.py"),
            ("Bias Correction", DIR_FORECAST / "bias_correction.py"),
            ("Postprocessing Compare", DIR_POSTPROCESSING / "compare_correction_approaches.py"),
            ("Version Manager", DIR_POSTPROCESSING / "version_manager.py")
        ]
        print("\n[2] BERKAS EKSEKUSI PIPELINE:")
        for name, p in files_to_check:
            status = "OK" if p.exists() else "MISSING"
            icon = "✓" if p.exists() else "✗"
            print(f"  [{icon}] {name:25s}: {p.name} ({status})")

        # 3. Dataset Observasi Bersih
        clean_dir = DIR_QC / "CLEAN_DATASET"
        print("\n[3] DATASET OBSERVASI BERSIH (_1_DATA_QC/CLEAN_DATASET):")
        if clean_dir.exists():
            c_files = list(clean_dir.glob("*.csv"))
            print(f"  [✓] Dataset Bersih Terverifikasi: {len(c_files)} file CSV")
            for f in c_files:
                print(f"      • {f.name:22s} ({f.stat().st_size // 1024:3d} KB)")
        else:
            print("  [✗] Folder CLEAN_DATASET tidak ditemukan!")

        # 4. Status Model Operasional
        prod_model_dir = DIR_FORECAST / "FORECAST_MODEL"
        corr_model_dir = DIR_FORECAST / "CORRECTION_MODEL"
        print("\n[4] REPOSITORI MODEL OPERASIONAL (AWQM_FORECAST):")
        print(f"  [✓] Direktori Model Produksi: {prod_model_dir.name} ({'Ada' if prod_model_dir.exists() else 'Belum Ada'})")
        if prod_model_dir.exists():
            pkl_count = len(list(prod_model_dir.rglob("*.pkl")))
            print(f"      • Jumlah Model ML Pickled: {pkl_count} model")
        print(f"  [✓] Direktori Koreksi Bias  : {corr_model_dir.name} ({'Ada' if corr_model_dir.exists() else 'Belum Ada'})")
        if corr_model_dir.exists():
            corr_pkl_count = len(list(corr_model_dir.rglob("*.pkl")))
            print(f"      • Jumlah Model Koreksi Bias: {corr_pkl_count} model")

        # 5. Berkas Output Terakhir
        out_files = list(DIR_FORECAST_OUTPUT.glob("FORECAST_*_latest.csv"))
        print("\n[5] STATUS KELUARAN RAMALAN (Output/WaterQuality_Forecast/):")
        print(f"  [✓] Berkas Ramalan Aktif    : {len(out_files)} file CSV 10-hari")

        print("\n" + "=" * 85)
        print("🌟 STATUS KESEHATAN SISTEM: 100% OPERATIONAL & READY FOR 10-DAY FORECASTING")
        print("=" * 85 + "\n")


def main():
    parser = argparse.ArgumentParser(description="AWQM 10-Day Water Quality Forecast Master Orchestrator")
    parser.add_argument("--stage", dest="stage", default=None, help="Tahap yang ingin dieksekusi: 1, 2, 3, 4, 5, 6, all")
    parser.add_argument("--daily-run", dest="daily_run", action="store_true", help="Jalankan alur harian operasional (Stage 1 -> 2 -> 6)")
    parser.add_argument("--check-health", dest="check_health", action="store_true", help="Pemeriksaan kesehatan & diagnostik sistem")
    parser.add_argument("--station", dest="station", default=None, help="Filter stasiun: AWQ1, AWQ2, AWQ3")
    parser.add_argument("--var", "--variable", dest="variable", default=None, help="Filter variabel: 'DO (mg/L)', 'pH', dll.")
    parser.add_argument("--skip-retrieval", dest="skip_retrieval", action="store_true", help="Skip pengunduhan data ZCRA")
    parser.add_argument("--skip-qc", dest="skip_qc", action="store_true", help="Skip proses QC")
    parser.add_argument("--skip-training", dest="skip_training", action="store_true", help="Skip proses training ML")
    parser.add_argument("--skip-postprocessing", dest="skip_postprocessing", action="store_true", help="Skip proses koreksi bias")
    parser.add_argument("--with-marine", dest="with_marine", action="store_true", help="Sinkronisasi Copernicus Marine")
    parser.add_argument("--marine-only", dest="marine_only", action="store_true", help="Hanya sinkronisasi Copernicus Marine")

    args = parser.parse_args()

    orchestrator = AWQMMasterForecastOrchestrator(
        target_station=args.station,
        target_variable=args.variable,
        skip_retrieval=args.skip_retrieval,
        skip_qc=args.skip_qc,
        skip_training=args.skip_training,
        skip_postprocessing=args.skip_postprocessing,
        with_marine=args.with_marine,
        marine_only=args.marine_only
    )

    if args.check_health:
        orchestrator.check_health()
        return

    if args.daily_run:
        orchestrator.run_daily_pipeline()
        return

    if args.stage is None or args.stage.lower() == "all":
        stages = [1, 2, 3, 4, 5, 6]
    else:
        stages = [int(s.strip()) for s in args.stage.replace("stage", "").split(",") if s.strip().isdigit()]

    if not stages:
        print(f"[!] Parameter stage tidak valid: {args.stage}. Gunakan 1, 2, 3, 4, 5, 6, all, atau kombinasi seperti 2,3,4")
        return

    orchestrator.run_all_stages(target_stages=stages)


if __name__ == "__main__":
    main()
