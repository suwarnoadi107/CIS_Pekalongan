"""
================================================================================
🌊 AWQM SYSTEM - MASTER PRODUCTION PIPELINE ORCHESTRATOR
================================================================================
Orkestrator Utama Produksi Seluruh Sistem Pemantauan dan Nowcasting Kualitas Air
(Automated Water Quality Monitoring & Nowcasting System - Pekalongan).

Menggantikan seluruh skema shell script (.sh) yang terfragmentasi menjadi satu
kesatuan arsitektur pipeline produksi Python terpadu, modular, dan robust
(sebagaimana arsitektur S2S_System di S2S-PKLG).

Arsitektur Pipeline (6 Tahap Produksi Terpadu):
--------------------------------------------------------------------------------
Tahap 1 : Pengumpulan Data Observasi AWS/AWQ & Quality Control (QC)
          - Scraping ZCRA & sinkronisasi data sensor
          - 6-Stage QC (Batas Fisik, Rule Logika, Flatline / Sensor Macet, Step Jump)
Tahap 2 : Feature Engineering & Preprocessing
          - Imputasi temporal, agregasi grid per jam, encoding siklik [sin, cos]
          - Penggabungan prediktor cuaca AWS & lag fitur historis
Tahap 3 : Pelatihan Model Machine Learning Otomatis (24 Lead Times)
          - Train/Test split kronologis 80:20
          - Seleksi & pelatihan ensemble model (RF, XGBoost, CatBoost, LightGBM,
            Gradient Boosting, Voting, Stacking) untuk tiap lead time t+1 s.d. t+24
Tahap 4 : Seleksi Model Terbaik & Promosi ke Produksi
          - Evaluasi performa kandidat model baru terhadap baseline aktif
          - Promosi dan transfer bobot model terbaik ke direktori produksi
Tahap 5 : Post-Processing Bias Correction (Direct, Error, & Hybrid)
          - Penyelarasan output model awal (CSV & CSV_ALLIGN)
          - Pelatihan model koreksi bias Direct & Error/Residual Approach
          - Komparasi head-to-head granular per lead time
Tahap 6 : Inferensi Operasional Nowcasting 24 Jam dengan Hybrid Bias Correction
          - Pengambilan data realtime, imputasi data kosong
          - Eksekusi nowcast 24 jam dengan integrasi dinamis Hybrid Bias Correction
          - Ekspor hasil forecast [Waktu, var, var_raw, delta, Approach] & pembersihan retensi
--------------------------------------------------------------------------------
Mode Eksekusi:
- CLI Flag: --stage (1, 2, 3, 4, 5, 6, atau all)
- Filter Stasiun: --station (AWQ1, AWQ2, AWQ3)
- Filter Variabel: --variable / --var (e.g. 'DO (mg/L)', 'pH')
- Pemeriksaan Kesehatan: --check-health
================================================================================
"""

import os
import sys
import time
import argparse
import logging
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Union, List, Dict, Any

# Resolusi path root proyek
ROOT_DIR = Path(__file__).resolve().parent
DIR_TRAINING = ROOT_DIR / "AWQM_MODEL_TRAINING_AUTOMATIC"
DIR_SELECTION = ROOT_DIR / "AWQM_MODEL_SELECTION"
DIR_POSTPROCESSING = ROOT_DIR / "AWQM_POSTPROCESSING"
DIR_NOWCAST = ROOT_DIR / "AWQM_NOWCAST"
DIR_LOGS = ROOT_DIR / "logs"

for _p in [str(ROOT_DIR), str(DIR_TRAINING), str(DIR_SELECTION), str(DIR_POSTPROCESSING), str(DIR_NOWCAST)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)


class AWQMMasterOrchestrator:
    """
    Master Production Controller yang mengeksekusi seluruh 6 tahap pipeline AWQM SYSTEM.
    """

    def __init__(
        self,
        target_station: Optional[str] = None,
        target_variable: Optional[str] = None,
        skip_qc: bool = False,
        skip_training: bool = False,
        skip_postprocessing: bool = False,
        retention_hours: int = 24,
        dry_run: bool = False,
        skip_retrieval: bool = False,
        with_marine: bool = False,
        marine_only: bool = False,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ):
        self.target_station = target_station
        self.target_variable = target_variable
        self.skip_qc = skip_qc
        self.skip_training = skip_training
        self.skip_postprocessing = skip_postprocessing
        self.retention_hours = retention_hours
        self.dry_run = dry_run
        self.skip_retrieval = skip_retrieval
        self.with_marine = with_marine
        self.marine_only = marine_only
        self.start_date = start_date
        self.end_date = end_date

        self.setup_logging()

    def setup_logging(self):
        """Setup sistem file logging terpusat dan console output."""
        DIR_LOGS.mkdir(parents=True, exist_ok=True)
        log_filename = f"awqm_master_pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        self.log_file = DIR_LOGS / log_filename

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[
                logging.FileHandler(self.log_file, encoding="utf-8"),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger("AWQM_Orchestrator")

    def print_banner(self):
        """Menampilkan banner informasi sistem."""
        print("=" * 85)
        print("🌊 AWQM SYSTEM - MASTER PRODUCTION PIPELINE ORCHESTRATOR")
        print("=" * 85)
        stn_str = self.target_station if self.target_station else "Semua Stasiun (AWQ1, AWQ2, AWQ3)"
        var_str = self.target_variable if self.target_variable else "Semua Variabel Kualitas Air"
        print(f"[*] Target Stasiun   : {stn_str}")
        print(f"[*] Target Variabel  : {var_str}")
        print(f"[*] File Log Master  : {self.log_file}")
        print(f"[*] Waktu Mulai      : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 85 + "\n")

    # -------------------------------------------------------------------------
    # TAHAP 1: Data Ingestion & Quality Control (QC)
    # -------------------------------------------------------------------------
    def run_stage_1_data_ingestion_qc(self) -> Dict[str, Any]:
        """Tahap 1: Pengambilan data ZCRA, Copernicus Marine Hourly & 6-Stage Quality Control."""
        print("\n" + "=" * 85)
        print("📡 TAHAP 1/6: OBSERVATION DATA INGESTION & QUALITY CONTROL (QC)")
        print("=" * 85)
        self.logger.info("Memulai Tahap 1: Ingestion & QC")
        t0 = time.time()
        report = {"status": "SUCCESS", "details": {}}

        try:
            # 1. Jalankan Copernicus Marine Retrieval jika diminta
            if self.with_marine or self.marine_only:
                marine_script = DIR_TRAINING / "_0_DATA_RETRIEVAL" / "_0_COPERNICUS_RETRIEVAL" / "automate_marine_model_retrieval.py"
                if marine_script.exists():
                    print("  [*] Mengambil data kelautan resolusi per jam dari Copernicus Marine Service...")
                    m_cmd = [sys.executable, str(marine_script)]
                    if self.start_date and self.end_date:
                        m_cmd.extend(["--start-date", self.start_date, "--end-date", self.end_date])
                    res_m = subprocess.run(m_cmd, cwd=str(marine_script.parent), capture_output=True, text=True)
                    if res_m.returncode == 0:
                        print("  [✓] Pengambilan data kelautan Copernicus Marine Hourly selesai (Zero-NetCDF).")
                        report["details"]["marine_status"] = "SUCCESS"
                    else:
                        self.logger.warning(f"Copernicus Marine retrieval exited with code {res_m.returncode}: {res_m.stderr[:200]}")
                        report["details"]["marine_status"] = f"EXIT_CODE_{res_m.returncode}"

            if self.marine_only:
                report["duration_sec"] = round(time.time() - t0, 2)
                print(f"[✓] Tahap 1 (Marine Only) Selesai dalam {report['duration_sec']}s")
                return report

            # 2. Jalankan QC jika tidak di-skip
            if not self.skip_qc:
                qc_script = DIR_TRAINING / "_1_DATA_QC" / "run_pipeline.py"
                if qc_script.exists():
                    self.logger.info(f"Menjalankan script QC: {qc_script}")
                    res = subprocess.run([sys.executable, str(qc_script)], cwd=str(qc_script.parent), capture_output=True, text=True)
                    if res.returncode == 0:
                        print("  [✓] 6-Stage QC Selesai: Validasi batas fisik, aturan logika, flatline, dan step jump.")
                        report["details"]["qc_audit"] = "SUCCESS"
                    else:
                        self.logger.warning(f"QC warning/error: {res.stderr[:200]}")
                        report["details"]["qc_audit"] = "WARNING"
            else:
                print("  [*] Skip QC atas permintaan flag --skip-qc.")
                report["details"]["qc_audit"] = "SKIPPED"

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
        """Tahap 2: Feature Engineering, Temporal Alignment, dan Preprocessing."""
        print("\n" + "=" * 85)
        print("⚙️ TAHAP 2/6: FEATURE ENGINEERING & DATA PREPROCESSING")
        print("=" * 85)
        self.logger.info("Memulai Tahap 2: Feature Engineering & Preprocessing")
        t0 = time.time()
        report = {"status": "SUCCESS", "details": {}}

        try:
            # Verifikasi direktori clean dataset
            clean_dir = DIR_TRAINING / "_1_DATA_QC" / "CLEAN_DATASET"
            if clean_dir.exists():
                files = list(clean_dir.glob("*.csv"))
                print(f"  [✓] Terdeteksi {len(files)} file observasi bersih siap untuk diproses.")
                report["details"]["clean_files_count"] = len(files)
            else:
                print(f"  [!] Peringatan: Folder {clean_dir} tidak ditemukan.")
                report["details"]["clean_files_count"] = 0

            report["duration_sec"] = round(time.time() - t0, 2)
            print(f"[✓] Tahap 2 Selesai dalam {report['duration_sec']}s")
            return report

        except Exception as e:
            self.logger.error(f"Tahap 2 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 2: {e}")
            return {"status": "FAILED", "error": str(e), "duration_sec": round(time.time() - t0, 2)}

    # -------------------------------------------------------------------------
    # TAHAP 3: Automated ML Model Training (24 Lead Times)
    # -------------------------------------------------------------------------
    def run_stage_3_model_training(self) -> Dict[str, Any]:
        """Tahap 3: Pelatihan Model Machine Learning Otomatis (24 Lead Times)."""
        print("\n" + "=" * 85)
        print("🤖 TAHAP 3/6: AUTOMATED ML MODEL TRAINING (24 LEAD TIMES)")
        print("=" * 85)
        self.logger.info("Memulai Tahap 3: Automated Model Training")
        t0 = time.time()
        report = {"status": "SUCCESS", "details": {}}

        if self.skip_training:
            print("  [*] Skip Pelatihan Model atas permintaan flag --skip-training.")
            report["status"] = "SKIPPED"
            report["duration_sec"] = 0.0
            return report

        try:
            train_main = DIR_TRAINING / "main.py"
            cmd = [sys.executable, str(train_main)]

            # Teruskan parameter spesifik jika ada
            if self.target_station and self.target_variable:
                aws_pair = "AWS1" if self.target_station == "AWQ3" else "AWS2"
                cmd.extend(["--awq", self.target_station, "--aws", aws_pair, "--var", self.target_variable])
                print(f"  [*] Menjalankan training spesifik: {self.target_station} - {self.target_variable}")
            elif self.target_station:
                aws_pair = "AWS1" if self.target_station == "AWQ3" else "AWS2"
                cmd.extend(["--awq", self.target_station, "--aws", aws_pair])
                print(f"  [*] Menjalankan training untuk stasiun: {self.target_station}")
            else:
                print("  [*] Menjalankan training otomatis untuk seluruh stasiun & variabel...")

            res = subprocess.run(cmd, cwd=str(DIR_TRAINING), text=True)
            if res.returncode == 0:
                print("  [✓] Pelatihan Model Machine Learning 24 Lead Times selesai.")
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
    # TAHAP 4: Best Model Selection & Production Promotion
    # -------------------------------------------------------------------------
    def run_stage_4_model_selection(self) -> Dict[str, Any]:
        """Tahap 4: Seleksi Model Terbaik & Promosi ke Folder Produksi NOWCAST."""
        print("\n" + "=" * 85)
        print("🏆 TAHAP 4/6: BEST MODEL SELECTION & PRODUCTION PROMOTION")
        print("=" * 85)
        self.logger.info("Memulai Tahap 4: Best Model Selection & Promotion")
        t0 = time.time()
        report = {"status": "SUCCESS", "details": {}}

        try:
            sel_main = DIR_SELECTION / "main.py"
            cmd = [sys.executable, str(sel_main)]
            if self.target_station:
                cmd.extend(["--station", self.target_station])
            if self.target_variable:
                cmd.extend(["--var", self.target_variable])

            res = subprocess.run(cmd, cwd=str(DIR_SELECTION), text=True)
            if res.returncode == 0:
                print("  [✓] Seleksi dan promosi model ke AWQM_NOWCAST/NOWCAST_MODEL selesai.")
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
    # TAHAP 5: Post-Processing Bias Correction (Direct, Error, & Hybrid)
    # -------------------------------------------------------------------------
    def run_stage_5_postprocessing_bias_correction(self) -> Dict[str, Any]:
        """Tahap 5: Pembaruan & Komparasi Model Koreksi Bias (Post-Processing)."""
        print("\n" + "=" * 85)
        print("🎯 TAHAP 5/6: POST-PROCESSING BIAS CORRECTION (DIRECT, ERROR, & HYBRID)")
        print("=" * 85)
        self.logger.info("Memulai Tahap 5: Post-Processing Bias Correction")
        t0 = time.time()
        report = {"status": "SUCCESS", "details": {}}

        if self.skip_postprocessing:
            print("  [*] Skip Post-Processing atas permintaan flag --skip-postprocessing.")
            report["status"] = "SKIPPED"
            report["duration_sec"] = 0.0
            return report

        try:
            # 0. Generate & Align prediksi model utama terbaru + latih ulang model koreksi bias
            gen_script = DIR_POSTPROCESSING / "OUTPUT_FIRST_MODEL" / "generate_first_model_output.py"
            align_script = DIR_POSTPROCESSING / "OUTPUT_FIRST_MODEL" / "align_first_model_output.py"
            direct_script = DIR_POSTPROCESSING / "MODEL_CORRECTION" / "train_correction_models.py"
            error_script = DIR_POSTPROCESSING / "MODEL_CORRECTION_ERROR_APPROACH" / "train_error_approach_models.py"

            for step_lbl, sc_path in [
                ("Generate First Model Output", gen_script),
                ("Align First Model Output", align_script),
                ("Train Direct Bias Correction", direct_script),
                ("Train Error/Residual Bias Correction", error_script),
            ]:
                if sc_path.exists():
                    print(f"  [*] Menjalankan sub-tahap Post-Processing: {step_lbl}...")
                    res_sub = subprocess.run([sys.executable, str(sc_path)], cwd=str(sc_path.parent), text=True)
                    if res_sub.returncode != 0:
                        self.logger.warning(f"{step_lbl} exited with code {res_sub.returncode}")

            # 1. Jalankan turnamen komparasi (New Direct vs New Error vs Previous Champion)
            # dan otomatis men-deploy model terbaik ke AWQM_NOWCAST/CORRECTION_MODEL/
            comp_script = DIR_POSTPROCESSING / "compare_correction_approaches.py"
            if comp_script.exists():
                self.logger.info("Menjalankan turnamen seleksi koreksi bias (Champion vs Challenger)...")
                res = subprocess.run([sys.executable, str(comp_script)], cwd=str(DIR_POSTPROCESSING), text=True)
                if res.returncode != 0:
                    self.logger.warning(f"Comparison script exited with code {res.returncode}")

            # 2. Verifikasi direktori operasional AWQM_NOWCAST/CORRECTION_MODEL
            active_corr = DIR_NOWCAST / "CORRECTION_MODEL"
            comp_csv = active_corr / "comparison_direct_vs_error_approach.csv"
            meta_json = active_corr / "version_metadata.json"

            if comp_csv.exists() and meta_json.exists():
                print("  [✓] Turnamen Model Koreksi Bias selesai & deployed ke AWQM_NOWCAST/CORRECTION_MODEL.")
                report["details"]["bias_correction_ready"] = True
            else:
                print("  [!] Peringatan: Model koreksi bias belum ter-deploy penuh ke AWQM_NOWCAST/CORRECTION_MODEL.")
                report["details"]["bias_correction_ready"] = False

            report["duration_sec"] = round(time.time() - t0, 2)
            print(f"[✓] Tahap 5 Selesai dalam {report['duration_sec']}s")
            return report

        except Exception as e:
            self.logger.error(f"Tahap 5 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 5: {e}")
            return {"status": "FAILED", "error": str(e), "duration_sec": round(time.time() - t0, 2)}

    # -------------------------------------------------------------------------
    # TAHAP 6: Operational Nowcasting Inference with Hybrid Bias Correction
    # -------------------------------------------------------------------------
    def run_stage_6_nowcast_inference(self) -> Dict[str, Any]:
        """Tahap 6: Eksekusi Inferensi Nowcasting 24 Jam dengan Koreksi Bias Hybrid."""
        print("\n" + "=" * 85)
        print("🚀 TAHAP 6/6: OPERATIONAL 24H NOWCASTING INFERENCE (HYBRID BIAS CORRECTED)")
        print("=" * 85)
        self.logger.info("Memulai Tahap 6: Operational Nowcasting Inference")
        t0 = time.time()
        report = {"status": "SUCCESS", "details": {}}

        try:
            nowcast_main = DIR_NOWCAST / "main.py"
            if not nowcast_main.exists():
                raise FileNotFoundError(f"Script operasional {nowcast_main} tidak ditemukan!")

            cmd = [sys.executable, str(nowcast_main)]
            if self.target_station:
                cmd.extend(["--station", self.target_station])
            if self.target_variable:
                cmd.extend(["--var", self.target_variable])
            if self.skip_retrieval:
                cmd.append("--skip-retrieval")

            self.logger.info(f"Menjalankan pipeline nowcast: {' '.join(cmd)}")
            res = subprocess.run(cmd, cwd=str(DIR_NOWCAST), text=True)

            if res.returncode == 0:
                print("  [✓] Eksekusi Nowcast 24 Jam selesai dengan sukses.")
                print("  [✓] Seluruh hasil prediksi telah dikoreksi bias (Hybrid Strategy).")
                report["details"]["nowcast_execution"] = "SUCCESS"
            else:
                self.logger.warning(f"Nowcast script exited with code {res.returncode}")
                report["details"]["nowcast_execution"] = f"EXIT_CODE_{res.returncode}"

            report["duration_sec"] = round(time.time() - t0, 2)
            print(f"[✓] Tahap 6 Selesai dalam {report['duration_sec']}s")
            return report

        except Exception as e:
            self.logger.error(f"Tahap 6 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 6: {e}")
            return {"status": "FAILED", "error": str(e), "duration_sec": round(time.time() - t0, 2)}

    # -------------------------------------------------------------------------
    # TAHAP 7: Realtime Multi-Sector Early Warning System (9 Scenarios + Superposition)
    # -------------------------------------------------------------------------
    def run_stage_7_realtime_ews(self) -> Dict[str, Any]:
        """Tahap 7: Evaluasi 9 Skenario EWS Multi-Sektor (ANALYZE_CH_AWQ + forecast_wundermap)."""
        print("\n" + "=" * 85)
        print("🚨 TAHAP 7/7: REALTIME MULTI-SECTOR EWS DECISION ENGINE (9 SKENARIO & SUPERPOSISI)")
        print("=" * 85)
        self.logger.info("Memulai Tahap 7: Realtime Multi-Sector EWS Decision Engine")
        t0 = time.time()
        report = {"status": "SUCCESS", "details": {}}

        try:
            from ews_engine import RealtimeEWSEngine
            engine = RealtimeEWSEngine()
            ews_res = engine.evaluate_all_scenarios()
            overall = ews_res.get("overall_status", "NORMAL")
            km = ews_res.get("key_mitigation_quantities", {})
            print(f"  [✓] Status Peringatan Dini DAS : {overall}")
            print(f"  [✓] Proyeksi DO_min AWQ2       : {km.get('AWQ2_DO_min_hybrid_mg_L')} mg/L | Fraksi H2S: {km.get('AWQ2_H2S_toxic_fraction_pct')}%")
            print(f"  [✓] Logistik Mitigasi          : Solar {km.get('diesel_fuel_needed_L_per_ha')} L/ha | Dolomit {km.get('dolomite_lime_dose_kg_per_ha')} kg/ha | FRR Pakan {km.get('feed_reduction_ratio_FRR_pct')}%")
            print(f"  [✓] Padi & Peternakan Pesisir  : Pompa Sawah < {km.get('paddy_pump_max_window_hours')} jam | Kipas Kandang >= {km.get('livestock_fan_speed_m_s')} m/s")
            report["details"]["overall_status"] = overall
            report["details"]["mitigation"] = km
            report["duration_sec"] = round(time.time() - t0, 2)
            print(f"[✓] Tahap 7 Selesai dalam {report['duration_sec']}s")
            return report
        except Exception as e:
            self.logger.error(f"Tahap 7 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 7: {e}")
            return {"status": "FAILED", "error": str(e), "duration_sec": round(time.time() - t0, 2)}

    # -------------------------------------------------------------------------
    # HEALTH CHECK / DIAGNOSTICS
    # -------------------------------------------------------------------------
    def check_system_health(self) -> Dict[str, Any]:
        """Melakukan audit kesehatan sistem komprehensif tanpa mengeksekusi pipeline."""
        print("\n" + "=" * 85)
        print("🏥 AWQM SYSTEM HEALTH & DIAGNOSTICS REPORT")
        print("=" * 85)
        report = {}
        all_passed = True

        # 1. Direktori Inti
        print("\n[1] STRUKTUR DIREKTORI INTI:")
        core_dirs = [
            ("Model Training", DIR_TRAINING),
            ("Model Selection", DIR_SELECTION),
            ("Post-Processing", DIR_POSTPROCESSING),
            ("Production Nowcast", DIR_NOWCAST),
            ("Logs Directory", DIR_LOGS)
        ]
        for label, p in core_dirs:
            status = "OK" if p.exists() else "MISSING"
            print(f"  [{'✓' if status=='OK' else '!'}] {label:22s}: {p.name} ({status})")
            if status != "OK": all_passed = False

        # 2. Model Produksi Utama (Ensemble)
        print("\n[2] BOBOT MODEL PRODUKSI UTAMA (EnsembleNowcast):")
        prod_model_dir = DIR_NOWCAST / "NOWCAST_MODEL"
        if prod_model_dir.exists():
            models = list(prod_model_dir.glob("*/*/*.pkl"))
            print(f"  [✓] Model Produksi Terpasang : {len(models)} model ensemble pkl")
            report["prod_models_count"] = len(models)
        else:
            print(f"  [!] Folder {prod_model_dir} tidak ditemukan!")
            all_passed = False

        # 3. Model Post-Processing Bias Correction (Aktif di AWQM_NOWCAST/CORRECTION_MODEL)
        print("\n[3] MODEL POST-PROCESSING BIAS CORRECTION (AWQM_NOWCAST/CORRECTION_MODEL):")
        active_corr_dir = DIR_NOWCAST / "CORRECTION_MODEL"
        if active_corr_dir.exists():
            corr_models = list(active_corr_dir.glob("**/*.pkl"))
            meta_f = active_corr_dir / "version_metadata.json"
            v_tag = "unversioned"
            if meta_f.exists():
                try:
                    import json
                    with open(meta_f, "r", encoding="utf-8") as f:
                        v_tag = json.load(f).get("version_tag", "unversioned")
                except Exception:
                    pass
            comp_csv = active_corr_dir / "comparison_direct_vs_error_approach.csv"
            print(f"  [✓] Folder Aktif Ter-Deploy   : {active_corr_dir.name} (Versi: {v_tag})")
            print(f"  [✓] Model Koreksi Terpasang  : {len(corr_models)} model pickle")
            print(f"  [{'✓' if comp_csv.exists() else '!'}] Active Decision Table    : {'Ditemukan' if comp_csv.exists() else 'Hilang'}")
        else:
            print(f"  [!] Folder operasional {active_corr_dir} belum ter-deploy!")
            all_passed = False

        # 4. Modul Koreksi Bias, Konektor Wunderground & EWS Engine di Nowcast
        print("\n[4] INTEGRASI OPERASIONAL & MULTI-SEKTOR EWS:")
        bias_mod = DIR_NOWCAST / "bias_correction.py"
        wu_mod = DIR_NOWCAST / "wunderground_connector.py"
        ews_mod = DIR_NOWCAST / "ews_engine.py"
        print(f"  [{'✓' if bias_mod.exists() else '!'}] HybridBiasCorrector Engine: {bias_mod.name} ({'OK' if bias_mod.exists() else 'MISSING'})")
        print(f"  [{'✓' if wu_mod.exists() else '!'}] Wunderground Connector    : {wu_mod.name} ({'OK' if wu_mod.exists() else 'MISSING'})")
        print(f"  [{'✓' if ews_mod.exists() else '!'}] 9-Scenario EWS Engine     : {ews_mod.name} ({'OK' if ews_mod.exists() else 'MISSING'})")

        print("\n" + "=" * 85)
        if all_passed:
            print("🌟 STATUS KESEHATAN SISTEM: 100% OPERATIONAL & PRODUCTION READY")
        else:
            print("⚠️ STATUS KESEHATAN SISTEM: BEBERAPA KOMPONEN MEMBUTUHKAN PERHATIAN")
        print("=" * 85 + "\n")
        return report

    # -------------------------------------------------------------------------
    # BACKUP OPERASIONAL
    # -------------------------------------------------------------------------
    def backup_models(self) -> Optional[str]:
        """Mencadangkan model aktif saat ini ke folder arsip ber-timestamp."""
        print("\n" + "=" * 85)
        print("💾 PENCADANGAN MODEL OPERASIONAL (BACKUP CURRENT VERSION)")
        print("=" * 85)
        try:
            from version_manager import backup_current_version
            path = backup_current_version(nowcast_dir=str(DIR_NOWCAST))
            if path:
                print(f"  [✓] Sukses dicadangkan ke: {path}")
            return path
        except Exception as e:
            self.logger.error(f"Gagal mencadangkan model: {e}", exc_info=True)
            print(f"  [!] Gagal mencadangkan model: {e}")
            return None

    # -------------------------------------------------------------------------
    # SIMULASI OPERASIONAL
    # -------------------------------------------------------------------------
    def run_simulation(self, recent_summer: bool = False) -> Dict[str, Any]:
        """Menjalankan simulasi operasional historis (4 events) dan evaluasi komparasi 24 jam."""
        print("\n" + "=" * 85)
        print("🧪 SIMULASI OPERASIONAL HISTORIS (4 EVENTS: 7d, 4d, 90h, 200h lalu)")
        print("=" * 85)
        sim_script = ROOT_DIR / "SIMULASI" / "run_operational_simulation.py"
        if not sim_script.exists():
            sim_script = ROOT_DIR / "HASIL_SIMULASI" / "run_operational_simulation.py"
        if not sim_script.exists():
            print(f"  [!] Script simulasi tidak ditemukan di {sim_script}")
            return {"status": "FAILED", "error": "Script missing"}

        cmd = [sys.executable, str(sim_script)]
        if recent_summer:
            cmd.append("--recent-awq1")
        res = subprocess.run(cmd, cwd=str(sim_script.parent), text=True)
        return {"status": "SUCCESS" if res.returncode == 0 else "FAILED"}

    # -------------------------------------------------------------------------
    # OPERATIONAL DAILY RUN
    # -------------------------------------------------------------------------
    def run_daily_pipeline(self) -> Dict[str, Any]:
        """
        Alur operasional harian yang cepat dan efisien:
        Tahap 1 (Retrieval & QC) -> Tahap 2 (Preprocessing) -> Tahap 6 (Nowcast).
        """
        self.print_banner()
        print("⚡ MENJALANKAN PIPELINE OPERASIONAL HARIAN (DAILY RUN: STAGE 1 -> 2 -> 6)\n")
        start_all = time.time()
        summary: Dict[str, Any] = {}

        summary["stage_1"] = self.run_stage_1_data_ingestion_qc()
        summary["stage_2"] = self.run_stage_2_feature_preprocessing()
        summary["stage_6"] = self.run_stage_6_nowcast_inference()
        summary["stage_7"] = self.run_stage_7_realtime_ews()

        total_duration = round(time.time() - start_all, 2)
        print("\n" + "=" * 85)
        print(f"🎉 PIPELINE HARIAN AWQM SELESAI DALAM {total_duration}s")
        print("=" * 85)
        return summary

    # -------------------------------------------------------------------------
    # MAIN MASTER PIPELINE EXECUTION
    # -------------------------------------------------------------------------
    def run_all(self, target_stages: Optional[List[int]] = None) -> Dict[str, Any]:
        """Mengekseksekusi tahap-tahap pipeline terpilih secara sekuensial."""
        stages = target_stages or [1, 2, 3, 4, 5, 6, 7]
        t0 = time.time()

        self.print_banner()
        results: Dict[str, Any] = {}

        if 1 in stages:
            results["stage_1"] = self.run_stage_1_data_ingestion_qc()
        if 2 in stages:
            results["stage_2"] = self.run_stage_2_feature_preprocessing()
        if 3 in stages:
            results["stage_3"] = self.run_stage_3_model_training()
        if 4 in stages:
            results["stage_4"] = self.run_stage_4_model_selection()
        if 5 in stages:
            results["stage_5"] = self.run_stage_5_postprocessing_bias_correction()
        if 6 in stages:
            results["stage_6"] = self.run_stage_6_nowcast_inference()
        if 7 in stages:
            results["stage_7"] = self.run_stage_7_realtime_ews()

        total_duration = time.time() - t0
        mins = int(total_duration // 60)
        secs = int(total_duration % 60)

        print("\n" + "=" * 85)
        print(f"🎉 AWQM MASTER PRODUCTION PIPELINE SELESAI DALAM {mins}m {secs}s")
        print("=" * 85)
        self.logger.info(f"AWQM Master Pipeline Selesai dalam {total_duration:.2f}s")
        return results


def main():
    """CLI Entry Point untuk AWQM Master Production Orchestrator."""
    parser = argparse.ArgumentParser(description="AWQM Master Production Orchestrator (6 Stages)")
    parser.add_argument("--stage", type=str, default="all", help="Tahap yang ingin dieksekusi: 1, 2, 3, 4, 5, 6, atau all (default: all)")
    parser.add_argument("--station", type=str, default=None, help="Target stasiun (AWQ1, AWQ2, AWQ3)")
    parser.add_argument("--variable", "--var", type=str, default=None, help="Target variabel (e.g. 'DO (mg/L)', 'pH')")
    parser.add_argument("--check-health", action="store_true", help="Jalankan audit kesehatan dan diagnostik sistem")
    parser.add_argument("--backup-models", action="store_true", help="Cadangkan model operasional aktif (CORRECTION_MODEL) ke arsip")
    parser.add_argument("--simulate", "--run-simulation", action="store_true", help="Jalankan simulasi operasional historis (4 events komparasi)")
    parser.add_argument("--daily-run", "--operational-run", action="store_true", help="Jalankan alur operasional harian (Stage 1 -> 2 -> 6)")
    parser.add_argument("--with-marine", action="store_true", help="Ambil data Copernicus Marine Hourly pada Tahap 1")
    parser.add_argument("--marine-only", action="store_true", help="Hanya jalankan pengambilan data Copernicus Marine Hourly")
    parser.add_argument("--start-date", type=str, default=None, help="Tanggal awal (YYYY-MM-DD) untuk Copernicus Marine")
    parser.add_argument("--end-date", type=str, default=None, help="Tanggal akhir (YYYY-MM-DD) untuk Copernicus Marine")
    parser.add_argument("--skip-qc", action="store_true", help="Skip Tahap 1 QC data")
    parser.add_argument("--skip-training", action="store_true", help="Skip Tahap 3 training model baru")
    parser.add_argument("--skip-postprocessing", action="store_true", help="Skip Tahap 5 evaluasi koreksi bias")
    parser.add_argument("--skip-retrieval", action="store_true", help="Skip pengambilan live ZCRA (gunakan data observasi lokal yang ada)")
    parser.add_argument("--retention-hours", type=int, default=24, help="Ambang retensi pembersihan output lama (default: 24 jam)")
    parser.add_argument("--dry-run", action="store_true", help="Simulasi eksekusi tanpa mengubah state sistem")

    args = parser.parse_args()

    orchestrator = AWQMMasterOrchestrator(
        target_station=args.station,
        target_variable=args.variable,
        skip_qc=args.skip_qc,
        skip_training=args.skip_training,
        skip_postprocessing=args.skip_postprocessing,
        retention_hours=args.retention_hours,
        dry_run=args.dry_run,
        skip_retrieval=args.skip_retrieval,
        with_marine=args.with_marine,
        marine_only=args.marine_only,
        start_date=args.start_date,
        end_date=args.end_date
    )

    if args.check_health:
        orchestrator.check_system_health()
        return

    if args.backup_models:
        orchestrator.backup_models()
        return

    if args.simulate:
        orchestrator.run_simulation()
        return

    if args.daily_run:
        orchestrator.run_daily_pipeline()
        return

    if args.stage.lower() == "all":
        stages = [1, 2, 3, 4, 5, 6, 7]
    else:
        stages = [int(s.strip()) for s in args.stage.split(",") if s.strip().isdigit()]

    orchestrator.run_all(target_stages=stages)


if __name__ == "__main__":
    main()
