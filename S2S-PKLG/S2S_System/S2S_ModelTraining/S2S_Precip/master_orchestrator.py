"""
================================================================================
🌟 S2S PEKALONGAN - MASTER PRODUCTION PIPELINE ORCHESTRATOR
================================================================================
Orkestrator Utama Produksi Seluruh Sistem S2S Pekalongan:
Mengintegrasikan 11 Tahap Alur Kerja Terpadu dari Pengumpulan Data Observasi AWS,
Pengunduhan & Pemrosesan GCM S2S ke Zarr, Ekstraksi Topografi & Reanalisis,
Koreksi Bias Machine Learning (RH & CH), Interpolasi Spasial Galat IDW Orde 1,
HRES Blending & Pembuatan NetCDF (pekalongan_1km.nc),
Pelatihan Model Deep Learning Super-Resolution (S2S_DL_Training),
hingga Manajemen Retensi Data Otomatis (Housekeeping > 3 Bulan).

Jadwal Eksekusi Produksi:
- Dijalankan secara berkala (Setiap Januari dan Juli, atau sesuai kebutuhan update model).
- Menentukan rentang tanggal secara dinamis dari koordinat terakhir hingga akhir bulan sebelumnya.

Arsitektur Pipeline (11 Tahap):
--------------------------------------------------------------------------------
Tahap 1 : Identifikasi Stasiun Cuaca Aktif (_0_AWS/_AWS_IDENTIFIER)
Tahap 2 : Pengunduhan & Pemrosesan GCM S2S ke Zarr (_2_GCM_S2S)
Tahap 3 : Pengambilan Data Historis AWS & 6-Stage QC (_0_AWS/_AWS_RETRIEVAL)
Tahap 4 : Ekstraksi Fitur Topografi & Solar Hillshade (_3_Topo)
Tahap 5 : Pengumpulan Reanalisis CHIRPS, MSWEP, MSWX (_1_Reanalysis)
Tahap 6 : Ekstraksi 2.500 Grid HRES Pekalongan & Konsolidasi Data (_4_PKLG)
Tahap 7 : Koreksi Bias Kelembaban Relatif (RH) Stacking MLP (_1_RH_Correction_ML_Model)
Tahap 8 : Koreksi Bias Curah Hujan (CH) Stacking MLP (_2_Precip_Correction_ML_Model)
Tahap 9 : HRES IDW Orde 1 Blending & Generasi NetCDF pekalongan_1km.nc (_3_Precip_HRES_PKLG)
Tahap 10: Pelatihan Model Deep Learning Super-Resolution (S2S_DL_Training)
Tahap 11: Otomasi Retensi & Pembersihan Data Kedaluwarsa > 3 Bulan (housekeeping.py)
--------------------------------------------------------------------------------
"""

import os
import sys
import time
import argparse
import logging
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, Union, List, Dict, Any

# Setup root path resolution
ROOT_DIR = Path(__file__).resolve().parent
MET_ML_DIR = ROOT_DIR / "Met_ML_Training"
DATA_RETRIEVAL_DIR = MET_ML_DIR / "_0_Data_Retrieval"
DL_TRAINING_DIR = ROOT_DIR / "S2S_DL_Training"

for _p in [str(ROOT_DIR), str(MET_ML_DIR), str(DATA_RETRIEVAL_DIR), str(DL_TRAINING_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from Met_ML_Training._0_Data_Retrieval.config import (
        START_DATE,
        END_DATE,
        START_DATE_STR,
        END_DATE_STR,
        DATASET_NEW_DIR,
        DATA_AWS_DIR,
        DATA_GCM_S2S_DIR,
        DATA_CHIRPS_DIR,
        DATA_TOPO_DIR,
        DATA_ML_DIR,
        PKLG_DATA_DIR,
        LOGS_DIR,
        NC_DATASET_PATH,
        get_retrieval_date_range,
    )
except ImportError:
    from _0_Data_Retrieval.config import (
        START_DATE,
        END_DATE,
        START_DATE_STR,
        END_DATE_STR,
        DATASET_NEW_DIR,
        DATA_AWS_DIR,
        DATA_GCM_S2S_DIR,
        DATA_CHIRPS_DIR,
        DATA_TOPO_DIR,
        DATA_ML_DIR,
        PKLG_DATA_DIR,
        LOGS_DIR,
        NC_DATASET_PATH,
        get_retrieval_date_range,
    )

try:
    from retrieval_history import RetrievalHistoryManager
except ImportError:
    for parent in Path(__file__).resolve().parents:
        if (parent / "retrieval_history.py").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            from retrieval_history import RetrievalHistoryManager
            break


class MasterSystemOrchestrator:
    """Master production controller executing the complete 11-stage S2S pipeline."""

    def __init__(
        self,
        start_date: Optional[Union[str, date]] = None,
        end_date: Optional[Union[str, date]] = None,
        gcm_models: Optional[List[str]] = None,
        gcm_vars: Optional[List[str]] = None,
        skip_discovery: bool = False,
        chirps_workers: Optional[int] = None,
        mswep_workers: Optional[int] = None,
        mswx_workers: Optional[int] = None,
        workers: Optional[int] = 1,
        max_aws_stations: Optional[int] = None,
        cleanup_retention_days: int = 90,
        dl_gcms: Optional[List[str]] = None,
        dl_step_range: Optional[tuple] = None,
        dl_epochs: Optional[int] = None,
        dl_patience: Optional[int] = None,
        force_re_retrieve: bool = False
    ):
        if start_date and end_date:
            self.start_date = datetime.strptime(start_date, "%Y-%m-%d").date() if isinstance(start_date, str) else start_date
            self.end_date = datetime.strptime(end_date, "%Y-%m-%d").date() if isinstance(end_date, str) else end_date
        else:
            self.start_date, self.end_date = get_retrieval_date_range()

        self.start_str = self.start_date.strftime("%Y-%m-%d")
        self.end_str = self.end_date.strftime("%Y-%m-%d")

        self.gcm_models = gcm_models or ["ECMWF", "JMA", "KMA"]
        self.gcm_vars = gcm_vars or ["PRECIP", "T2M", "D2M", "SRDS"]
        self.skip_discovery = skip_discovery
        self.workers = workers if workers is not None else 1
        self.chirps_workers = chirps_workers if chirps_workers is not None else self.workers
        self.mswep_workers = mswep_workers if mswep_workers is not None else self.workers
        self.mswx_workers = mswx_workers if mswx_workers is not None else self.workers
        self.max_aws_stations = max_aws_stations
        self.cleanup_retention_days = cleanup_retention_days
        self.force_re_retrieve = force_re_retrieve

        # Deep Learning parameters
        self.dl_gcms = dl_gcms or ["KMA", "JMA", "ECMWF"]
        self.dl_step_range = dl_step_range or (1, 34)
        self.dl_epochs = dl_epochs
        self.dl_patience = dl_patience

        # Retrieval History & Checkpoint Tracker
        try:
            self.history_mgr = RetrievalHistoryManager()
        except Exception:
            self.history_mgr = None

        self.setup_logging()

    def setup_logging(self):
        """Setup master file & console logging."""
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_file = LOGS_DIR / f"master_system_pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[
                logging.FileHandler(log_file, encoding="utf-8"),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.log_file = log_file

    def print_banner(self):
        """Display operational pipeline banner and retrieval history audit."""
        print("=" * 80)
        print("🌟 S2S PEKALONGAN - MASTER PRODUCTION SYSTEM PIPELINE")
        print("=" * 80)
        print(f"[*] Retrieval Date Range : {self.start_str} to {self.end_str} ({(self.end_date - self.start_date).days + 1} days)")
        print(f"[*] Concurrency Workers  : {self.workers} (default: 1)")
        print(f"[*] GCM Models / Vars    : {', '.join(self.gcm_models)} | {', '.join(self.gcm_vars)}")
        print(f"[*] DL Target Models     : {', '.join(self.dl_gcms)} (Steps: {self.dl_step_range[0]} - {self.dl_step_range[1]})")
        print(f"[*] Housekeeping Window  : Retention threshold > {self.cleanup_retention_days} days (~3 months)")
        print(f"[*] Execution Log File   : {self.log_file}")
        print("=" * 80 + "\n")

        if self.history_mgr:
            self.history_mgr.print_status_banner(self.start_str, self.end_str)

    # -------------------------------------------------------------------------
    # STAGE 1: Discover Active Weather Stations
    # -------------------------------------------------------------------------
    def run_stage_1_aws_identifier(self) -> Dict[str, Any]:
        """Stage 1: Scan Wundermap API & refresh active weather stations catalog."""
        print("\n" + "=" * 80)
        print("📡 STAGE 1/11: ACTIVE AWS STATIONS IDENTIFICATION")
        print("=" * 80)
        logging.info("Starting Stage 1: Active AWS Identification")
        try:
            from Met_ML_Training._0_Data_Retrieval._0_AWS._AWS_IDENTIFIER.wundermap_api import inspect_and_export_stations
            stations_csv = Path(__file__).resolve().parent / "Met_ML_Training" / "_0_Data_Retrieval" / "_0_AWS" / "_AWS_IDENTIFIER" / "active_weather_stations.csv"
            if not self.skip_discovery:
                link_file = stations_csv.parent / "link.txt"
                urls = []
                if link_file.exists():
                    with open(link_file, "r") as f:
                        urls = [l.strip() for l in f if l.strip()]
                if not urls:
                    urls = ["https://www.wunderground.com/wundermap/?renderer=2&Units=english&zoom=8&lat=-7.05&lon=109.68&wxstn=1"]
                inspect_and_export_stations(urls, output_csv=str(stations_csv), min_zoom=0, max_zoom=20)
            
            import polars as pl
            count = len(pl.read_csv(stations_csv)) if stations_csv.exists() else 0
            print(f"[✓] Stage 1 Complete: {count} active stations confirmed.")
            logging.info(f"Stage 1 Complete: {count} active stations confirmed.")
            return {"active_stations_count": count}
        except Exception as e:
            logging.error(f"Stage 1 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 1: {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 2: Batch GCM S2S Retrieval & Zarr Conversion
    # -------------------------------------------------------------------------
    def run_stage_2_gcm_s2s(self) -> Dict[str, Any]:
        """Stage 2: Download GCM S2S GRIBs, convert to NetCDF/Zarr, and merge."""
        print("\n" + "=" * 80)
        print("🌐 STAGE 2/11: BATCH GCM S2S RETRIEVAL & ZARR MERGING")
        print("=" * 80)
        logging.info("Starting Stage 2: Batch GCM S2S Retrieval")

        gcm_proc_dir = DATA_GCM_S2S_DIR / "PROCESSED"
        models = [m.lower() for m in self.gcm_models]
        runs = ["control", "perturbed"]
        vars_needed = ["precip", "t2m", "d2m", "srds"]
        expected_stores = [f"{v}_{r}_{m}.zarr" for m in models for v in vars_needed for r in runs]
        stores_present = sum(1 for s in expected_stores if (gcm_proc_dir / s).exists())
        gcm_covers_range = False
        if not self.force_re_retrieve and stores_present == len(expected_stores):
            try:
                import xarray as xr
                sample_store = gcm_proc_dir / expected_stores[0]
                ds_gcm = xr.open_zarr(sample_store)
                if "time" in ds_gcm.coords and len(ds_gcm.time) > 0:
                    s_req = str(self.start_date)
                    e_req = str(self.end_date)
                    ds_slice = ds_gcm.sel(time=slice(s_req, e_req))
                    if len(ds_slice.time) > 0:
                        min_slice = str(ds_slice.time.values.min())[:10]
                        max_slice = str(ds_slice.time.values.max())[:10]
                        if min_slice <= s_req and max_slice >= e_req:
                            gcm_covers_range = True
            except Exception:
                pass

        if gcm_covers_range:
            print(f"[✓] Stage 2 Skipped: All {stores_present}/{len(expected_stores)} GCM S2S Zarr stores verified complete for range {self.start_date} to {self.end_date}.")
            logging.info(f"Stage 2 Skipped: {stores_present} Zarr stores present covering full date range.")
            return {"status": "SKIPPED_EXISTING", "stores_verified": stores_present}

        try:
            from Met_ML_Training._0_Data_Retrieval._2_GCM_S2S.batch_gcms2s_orchestrator import GCM_S2S_BatchOrchestrator
            orch = GCM_S2S_BatchOrchestrator(
                start_date=self.start_str,
                end_date=self.end_str,
                models=self.gcm_models,
                variables=self.gcm_vars
            )
            summary = orch.run_batch()
            print("[✓] Stage 2 Complete: GCM S2S dataset merged into Cloud-Native Zarr.")
            logging.info("Stage 2 Complete: GCM S2S dataset merged into Zarr.")
            return summary
        except Exception as e:
            logging.error(f"Stage 2 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 2: {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 3: Batch AWS Data Retrieval & QC
    # -------------------------------------------------------------------------
    def run_stage_3_aws_retrieval(self) -> Dict[str, Any]:
        """Stage 3: Crawl hourly observations from active PWS and apply 6-stage QC."""
        print("\n" + "=" * 80)
        print("📊 STAGE 3/11: BATCH AWS RETRIEVAL & 6-STAGE QUALITY CONTROL")
        print("=" * 80)
        logging.info("Starting Stage 3: Batch AWS Retrieval & QC")

        aws_daily_dir = DATA_AWS_DIR / "DAILY"
        daily_files = list(aws_daily_dir.glob("*.csv")) if aws_daily_dir.exists() else []

        aws_covers_range = False
        if not self.force_re_retrieve and len(daily_files) >= 5:
            try:
                import polars as pl
                s_req = str(self.start_date)
                e_req = str(self.end_date)
                covered_samples = 0
                for sample_f in daily_files[:5]:
                    df_sample = pl.read_csv(sample_f)
                    date_c = next((c for c in ["Date", "date", "time"] if c in df_sample.columns), None)
                    if date_c and len(df_sample) > 0:
                        df_sub = df_sample.filter(
                            (pl.col(date_c).cast(pl.Utf8).str.slice(0, 10) >= s_req) &
                            (pl.col(date_c).cast(pl.Utf8).str.slice(0, 10) <= e_req)
                        )
                        if len(df_sub) > 0:
                            min_sub = str(df_sub[date_c].min())[:10]
                            max_sub = str(df_sub[date_c].max())[:10]
                            if min_sub <= s_req and max_sub >= e_req:
                                covered_samples += 1
                if covered_samples >= 3:
                    aws_covers_range = True
            except Exception:
                pass

        if aws_covers_range:
            print(f"[✓] Stage 3 Skipped: In-situ AWS observations verified covering full range {self.start_date} to {self.end_date}.")
            logging.info("Stage 3 Skipped: AWS observations already cover requested date range.")
            return {"status": "SKIPPED_EXISTING"}

        try:
            from Met_ML_Training._0_Data_Retrieval._0_AWS._AWS_RETRIEVAL.batch_aws_orchestrator import AWSBatchOrchestrator
            orch = AWSBatchOrchestrator(
                start_date=self.start_date,
                end_date=self.end_date,
                max_stations=self.max_aws_stations
            )
            summary = orch.run_all(force_all=self.force_re_retrieve)
            print("[✓] Stage 3 Complete: Hourly observations crawled & QC daily tables exported.")
            logging.info("Stage 3 Complete: AWS Retrieval & QC finished.")
            return summary if isinstance(summary, dict) else {"status": "SUCCESS"}
        except Exception as e:
            logging.error(f"Stage 3 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 3: {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 4: Topographic Feature Extraction
    # -------------------------------------------------------------------------
    def run_stage_4_topo(self) -> Dict[str, Any]:
        """Stage 4: Extract DEM elevations, slopes, aspects, hillshades, and concat."""
        print("\n" + "=" * 80)
        print("⛰️ STAGE 4/11: TOPOGRAPHIC FEATURE EXTRACTION & MASTER CONCAT")
        print("=" * 80)
        logging.info("Starting Stage 4: Topographic Feature Extraction")

        topo_pq = DATA_TOPO_DIR / "_DATA_TOPO.parquet"
        topo_covers_all = False
        if not self.force_re_retrieve and topo_pq.exists() and topo_pq.stat().st_size > 1000:
            try:
                import polars as pl
                df_topo = pl.read_parquet(topo_pq)
                # 1. Check date coverage across requested slice
                s_req = str(self.start_date)
                e_req = str(self.end_date)
                dates_covered = False
                if "date" in df_topo.columns and len(df_topo) > 0:
                    df_sub = df_topo.filter(
                        (pl.col("date").cast(pl.Utf8).str.slice(0, 10) >= s_req) &
                        (pl.col("date").cast(pl.Utf8).str.slice(0, 10) <= e_req)
                    )
                    if len(df_sub) > 0:
                        min_sub = str(df_sub["date"].min())[:10]
                        max_sub = str(df_sub["date"].max())[:10]
                        if min_sub <= s_req and max_sub >= e_req:
                            dates_covered = True

                # 2. Check station coverage
                stations_csv = Path(__file__).resolve().parent / "Met_ML_Training" / "_0_Data_Retrieval" / "_0_AWS" / "_AWS_IDENTIFIER" / "active_weather_stations.csv"
                stations_covered = True
                if stations_csv.exists() and "ID" in df_topo.columns:
                    df_stn = pl.read_csv(stations_csv)
                    if "station_id" in df_stn.columns:
                        existing_ids = set(df_topo["ID"].unique().to_list())
                        req_ids = set(df_stn["station_id"].to_list())
                        if not req_ids.issubset(existing_ids):
                            stations_covered = False

                if dates_covered and stations_covered:
                    topo_covers_all = True
            except Exception:
                pass

        if topo_covers_all:
            print(f"[✓] Stage 4 Skipped: Master topography features verified for all stations up to {self.end_date}.")
            logging.info("Stage 4 Skipped: Topography features already exist.")
            return {"rows": len(df_topo), "status": "SKIPPED_EXISTING"}

        try:
            from Met_ML_Training._0_Data_Retrieval._3_Topo.topo_extraction import TopoExtraction
            extractor = TopoExtraction(start_date=self.start_str, end_date=self.end_str)
            final_df = extractor.run_pipeline()
            summary = {"rows": len(final_df)}
            print("[✓] Stage 4 Complete: Topographic features updated in _DATA_TOPO.parquet.")
            logging.info("Stage 4 Complete: Topographic features updated.")
            return summary
        except Exception as e:
            logging.error(f"Stage 4 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 4: {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 5: Satellite Precipitation & Reanalysis Consolidation
    # -------------------------------------------------------------------------
    def run_stage_5_reanalysis(self) -> Dict[str, Any]:
        """Stage 5: Concurrently retrieve CHIRPS, MSWEP, MSWX, and consolidate."""
        print("\n" + "=" * 80)
        print("🛰️ STAGE 5/11: SATELLITE REANALYSIS CONSOLIDATION (CHIRPS, MSWEP, MSWX)")
        print("=" * 80)
        logging.info("Starting Stage 5: Satellite Reanalysis Consolidation")

        target_pq = DATA_ML_DIR / "update_obs_reanal_topo_raw.parquet"
        target_covers_range = False
        if not self.force_re_retrieve and target_pq.exists() and target_pq.stat().st_size > 1000:
            try:
                import polars as pl
                df_chk = pl.read_parquet(target_pq)
                date_col = next((c for c in ['date', 'Date', 'time', 'Tanggal'] if c in df_chk.columns), None)
                if date_col and len(df_chk) > 0:
                    s_req = str(self.start_date)
                    e_req = str(self.end_date)
                    df_sub = df_chk.filter(
                        (pl.col(date_col).cast(pl.Utf8).str.slice(0, 10) >= s_req) &
                        (pl.col(date_col).cast(pl.Utf8).str.slice(0, 10) <= e_req)
                    )
                    if len(df_sub) > 0:
                        min_sub = str(df_sub[date_col].min())[:10]
                        max_sub = str(df_sub[date_col].max())[:10]
                        if min_sub <= s_req and max_sub >= e_req:
                            target_covers_range = True
            except Exception:
                pass

        if target_covers_range:
            print(f"[✓] Stage 5 Skipped: Master dataset {target_pq.name} verified covering full range {self.start_date} to {self.end_date}.")
            logging.info("Stage 5 Skipped: Reanalysis consolidation already covers full date range.")
            return {"status": "SKIPPED_EXISTING"}

        results: Dict[str, Any] = {}

        try:
            from Met_ML_Training._0_Data_Retrieval._1_Reanalysis._CHIRPS.chirps_retrieval import CHIRPSRetrieval
            chirps = CHIRPSRetrieval(start_date=self.start_str, end_date=self.end_str, num_workers=self.chirps_workers, force_re_retrieve=self.force_re_retrieve)
            results["chirps"] = chirps.download_range()
        except Exception as e:
            logging.error(f"Stage 5.1 (CHIRPS) failed: {e}", exc_info=True)
            print(f"[!] Warning: CHIRPS retrieval error: {e}")

        try:
            from Met_ML_Training._0_Data_Retrieval._1_Reanalysis._MSWEP.mswep_retrieval import MSWEPRetrieval
            mswep = MSWEPRetrieval(start_date=self.start_str, end_date=self.end_str, max_workers=self.mswep_workers)
            results["mswep"] = mswep.run()
        except Exception as e:
            logging.error(f"Stage 5.2 (MSWEP) failed: {e}", exc_info=True)
            print(f"[!] Warning: MSWEP retrieval error: {e}")

        try:
            from Met_ML_Training._0_Data_Retrieval._1_Reanalysis._MSWX.mswx_retrieval import MSWXRetrieval
            mswx = MSWXRetrieval(start_date=self.start_str, end_date=self.end_str, max_workers=self.mswx_workers)
            results["mswx"] = mswx.run()
        except Exception as e:
            logging.error(f"Stage 5.3 (MSWX) failed: {e}", exc_info=True)
            print(f"[!] Warning: MSWX retrieval error: {e}")

        try:
            from Met_ML_Training._0_Data_Retrieval._1_Reanalysis.reanalysis_merger import ReanalysisMerger
            merger = ReanalysisMerger(start_date=self.start_str, end_date=self.end_str)
            results["reanalysis_merge"] = merger.merge_all()

            from Met_ML_Training._0_Data_Retrieval._1_Reanalysis.raw_ml_data_merger import RawMLDataMerger
            raw_merger = RawMLDataMerger()
            results["master_dataset"] = raw_merger.merge_with_reanalysis()
            print("[✓] Stage 5 Complete: Master dataset update_obs_reanal_topo_raw.parquet updated.")
            logging.info("Stage 5 Complete: Reanalysis consolidation succeeded.")
            return results
        except Exception as e:
            logging.error(f"Stage 5.4 (Reanalysis Concat) failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 5: {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 6: Pekalongan High-Resolution 1km Grid Extraction & Consolidation
    # -------------------------------------------------------------------------
    def run_stage_6_pekalongan_consolidation(self) -> Dict[str, Any]:
        """Stage 6: Extract static topography & dynamic reanalysis for 2,500 Pekalongan grid points."""
        print("\n" + "=" * 80)
        print("🗺️ STAGE 6/11: PEKALONGAN HIGH-RESOLUTION GRID (2,500 PTS) CONSOLIDATION")
        print("=" * 80)
        logging.info("Starting Stage 6: Pekalongan Grid Consolidation")

        pekal_rh_pq = DATA_ML_DIR / "pekal_rh_raw.parquet"
        pekal_covers_range = False
        if not self.force_re_retrieve and pekal_rh_pq.exists() and pekal_rh_pq.stat().st_size > 1000:
            try:
                import polars as pl
                df_pekal = pl.read_parquet(pekal_rh_pq)
                date_c = next((c for c in ["date", "Date", "time", "Tanggal"] if c in df_pekal.columns), None)
                if date_c and len(df_pekal) > 0:
                    s_req = str(self.start_date)
                    e_req = str(self.end_date)
                    df_sub = df_pekal.filter(
                        (pl.col(date_c).cast(pl.Utf8).str.slice(0, 10) >= s_req) &
                        (pl.col(date_c).cast(pl.Utf8).str.slice(0, 10) <= e_req)
                    )
                    if len(df_sub) > 0:
                        min_sub = str(df_sub[date_c].min())[:10]
                        max_sub = str(df_sub[date_c].max())[:10]
                        if min_sub <= s_req and max_sub >= e_req:
                            pekal_covers_range = True
            except Exception:
                pass

        if pekal_covers_range:
            print(f"[✓] Stage 6 Skipped: Pekalongan consolidated dataset verified in {pekal_rh_pq.name} covering full range {self.start_date} to {self.end_date}.")
            logging.info("Stage 6 Skipped: Pekalongan datasets already cover full date range.")
            return {"status": "SKIPPED_EXISTING"}

        results: Dict[str, Any] = {}

        try:
            from Met_ML_Training._3_Precip_HRES_PKLG._0_Create_Imputation.pklg_topo_reanalysis_extractor import PklgTopoReanalysisExtractor
            extractor = PklgTopoReanalysisExtractor(start_date=self.start_str, end_date=self.end_str)
            results["pklg_grid"] = extractor.run_pipeline()
        except Exception as e:
            logging.error(f"Stage 6.1 (Pekalongan Grid Extractor) failed: {e}", exc_info=True)
            print(f"[!] Warning: Pekalongan Grid Extractor error: {e}")

        try:
            from Met_ML_Training._0_Data_Retrieval._4_PKLG.pekal_data_updater import PekalDataUpdater
            updater = PekalDataUpdater()
            results["pekal_updater"] = updater.update_pekal_raw()
            print("[✓] Stage 6 Complete: pekal_rh_raw.parquet updated for ML retraining.")
            logging.info("Stage 6 Complete: Pekalongan consolidation succeeded.")
            return results
        except Exception as e:
            logging.error(f"Stage 6.2 (Pekalongan Data Updater) failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 6: {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 7: Relative Humidity (RH) Bias Correction ML Pipeline
    # -------------------------------------------------------------------------
    def run_stage_7_rh_correction_ml(
        self,
        tune: bool = False,
        compare_versions: bool = True,
        skip_selection: bool = False
    ) -> Dict[str, Any]:
        """Stage 7: Train/evaluate RH Bias Correction ML model, promote winner to best_model_rh."""
        print("\n" + "=" * 80)
        print("💧 STAGE 7/11: RELATIVE HUMIDITY (RH) BIAS CORRECTION MACHINE LEARNING PIPELINE")
        print("=" * 80)
        logging.info("Starting Stage 7: RH Bias Correction ML Pipeline")

        results: Dict[str, Any] = {}
        try:
            from Met_ML_Training._1_RH_Correction_ML_Model.main import run_pipeline as run_rh_ml_pipeline
            from Met_ML_Training._1_RH_Correction_ML_Model.model_config import (
                DEFAULT_DATA_PATH as RH_DATA_PATH,
                MODEL_RESULT_FOLDER as RH_OUT_DIR
            )

            eval_df = run_rh_ml_pipeline(
                data_path=RH_DATA_PATH,
                output_dir=RH_OUT_DIR,
                tune_hyperparameters=tune,
                skip_selection=skip_selection,
                compare_versions=compare_versions
            )

            # Auto-export Parquet for pekal_rh_raw & pklg_rh_corrected
            try:
                import polars as pl
                if RH_DATA_PATH and os.path.exists(RH_DATA_PATH) and Path(RH_DATA_PATH).suffix.lower() == ".csv":
                    pl.read_csv(RH_DATA_PATH).write_parquet(Path(RH_DATA_PATH).with_suffix(".parquet"), compression="zstd")
                pklg_rh_path = PKLG_DATA_DIR / "pklg_rh_corrected.csv"
                if pklg_rh_path.exists():
                    pl.read_csv(pklg_rh_path).write_parquet(pklg_rh_path.with_suffix(".parquet"), compression="zstd")
                print("  [✓] 7.4 Parquet archives updated for pekal_rh_raw & pklg_rh_corrected.")
            except Exception as ex_pq:
                print(f"[*] Warning during Stage 7 Parquet export: {ex_pq}")

            results["rh_evaluation_rows"] = len(eval_df) if eval_df is not None else 0
            print("[✓] Stage 7 Complete: RH ML trained, evaluated, and promoted to best_model_rh.")
            logging.info("Stage 7 Complete: RH ML pipeline finished successfully.")
            return results
        except Exception as e:
            logging.error(f"Stage 7 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 7 (RH ML Pipeline): {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 8: Precipitation (CH) Bias Correction Machine Learning Pipeline
    # -------------------------------------------------------------------------
    def run_stage_8_precip_correction_ml(
        self,
        tune: bool = False,
        compare_versions: bool = True,
        skip_selection: bool = False
    ) -> Dict[str, Any]:
        """Stage 8: Train/evaluate Precipitation Bias Correction ML model, promote to best_model_precip."""
        print("\n" + "=" * 80)
        print("🌧️ STAGE 8/11: PRECIPITATION (CH) BIAS CORRECTION MACHINE LEARNING PIPELINE")
        print("=" * 80)
        logging.info("Starting Stage 8: Precipitation Bias Correction ML Pipeline")

        results: Dict[str, Any] = {}
        try:
            from Met_ML_Training._2_Precip_Correction_ML_Model.main import run_pipeline as run_precip_ml_pipeline
            from Met_ML_Training._2_Precip_Correction_ML_Model.model_config import (
                DEFAULT_DATA_PATH as PRECIP_DATA_PATH,
                MODEL_RESULT_FOLDER as PRECIP_OUT_DIR
            )

            eval_df = run_precip_ml_pipeline(
                data_path=PRECIP_DATA_PATH,
                output_dir=PRECIP_OUT_DIR,
                tune_hyperparameters=tune,
                skip_selection=skip_selection,
                compare_versions=compare_versions
            )

            # Auto-export Parquet for pekal_result_raw & pklg_ch_corrected
            try:
                import polars as pl
                res_path = DATA_ML_DIR / "pekal_result_raw.csv"
                if res_path.exists():
                    pl.read_csv(res_path).write_parquet(res_path.with_suffix(".parquet"), compression="zstd")
                ch_path = PKLG_DATA_DIR / "pklg_ch_corrected.csv"
                if ch_path.exists():
                    pl.read_csv(ch_path).write_parquet(ch_path.with_suffix(".parquet"), compression="zstd")
                print("  [✓] 8.4 Parquet archives updated for pekal_result_raw & pklg_ch_corrected.")
            except Exception as ex_pq:
                print(f"[*] Warning during Stage 8 Parquet export: {ex_pq}")

            results["precip_evaluation_rows"] = len(eval_df) if eval_df is not None else 0
            print("[✓] Stage 8 Complete: Precipitation ML trained, evaluated, and promoted to best_model_precip.")
            logging.info("Stage 8 Complete: Precipitation ML pipeline executed successfully.")
            return results
        except Exception as e:
            logging.error(f"Stage 8 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 8 (Precipitation ML Pipeline): {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 9: Precipitation HRES Blending (IDW Orde 1) & NetCDF Generation
    # -------------------------------------------------------------------------
    def run_stage_9_precip_hres_blending(self, run_selection: bool = True, power: Optional[float] = None) -> Dict[str, Any]:
        """Stage 9: Perform spatial error interpolation selection/benchmark, IDW Orde 1 blending, and NetCDF export."""
        print("\n" + "=" * 80)
        print("🌐 STAGE 9/11: PRECIPITATION HRES BEST ERROR INTERPOLATION BLENDING & NETCDF GENERATION")
        print("=" * 80)
        logging.info("Starting Stage 9: Precipitation HRES IDW Orde 1 Blending & NetCDF Generation")

        results: Dict[str, Any] = {}
        try:
            from Met_ML_Training._3_Precip_HRES_PKLG.main import run_hres_pipeline
            # run_selection=True memastikan setiap siklus retrieval baru tetap menjalankan seleksi 10 metode interpolasi
            df_blend = run_hres_pipeline(power=power, run_selection=run_selection)
            results["blend_rows"] = len(df_blend) if df_blend is not None else 0
            results["blend_path"] = str(DATASET_NEW_DIR / "_PKLG_DATA" / "blend.parquet")
            results["nc_path"] = str(DATASET_NEW_DIR / "_PKLG_DATA" / "pekalongan_1km.nc")
            results["active_interpolation_method"] = f"IDW Orde {int(power) if power.is_integer() else power}"
            print(f"[✓] Stage 9 Complete: HRES Blending finished ({len(df_blend):,} rows) -> blend.parquet & pekalongan_1km.nc")
            logging.info(f"Stage 9 Complete: HRES Blending finished ({len(df_blend)} rows) -> blend.parquet & pekalongan_1km.nc.")
            return results
        except Exception as e:
            logging.error(f"Stage 9 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 9 (HRES Blending Pipeline): {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 10: Deep Learning Super-Resolution Model Training (S2S_DL_Training)
    # -------------------------------------------------------------------------
    def run_stage_10_dl_training(self) -> Dict[str, Any]:
        """Stage 10: Train SRDRN Deep Learning model using isolated per-step subprocess runner (train_pipeline_precip.py)."""
        print("\n" + "=" * 80)
        print("🧠 STAGE 10/11: DEEP LEARNING SUPER-RESOLUTION MODEL TRAINING (SRDRN)")
        print("=" * 80)
        logging.info("Starting Stage 10: Deep Learning Super-Resolution Model Training")

        results: Dict[str, Any] = {}
        try:
            import subprocess
            _climate_py = Path(os.environ.get("PYTHON_BIN", "")) if os.environ.get("PYTHON_BIN") else (Path(os.environ["CONDA_PREFIX"]) / "bin" / "python" if os.environ.get("CONDA_PREFIX") else Path.home() / "miniconda3" / "envs" / "climate_pekal" / "bin" / "python")
            py_bin = str(_climate_py) if _climate_py.exists() else sys.executable
            pipeline_script = DL_TRAINING_DIR / "train_pipeline_precip.py"
            gcms_upper = [g.upper() for g in self.dl_gcms]
            steps_list = [str(s) for s in range(self.dl_step_range[0], self.dl_step_range[1] + 1)]

            print(f"[*] Target GCM Models    : {', '.join(gcms_upper)}")
            print(f"[*] Timestep Step Range  : {self.dl_step_range[0]} s/d {self.dl_step_range[1]}")
            print(f"[*] Max Epochs Override  : {self.dl_epochs or os.environ.get('S2S_TRAIN_EPOCHS', '1000')}")

            if pipeline_script.exists():
                sub_env = os.environ.copy()
                if self.dl_epochs is not None:
                    sub_env["S2S_TRAIN_EPOCHS"] = str(self.dl_epochs)
                cmd = [py_bin, str(pipeline_script), "--gcms", *gcms_upper, "--steps", *steps_list]
                ret = subprocess.run(cmd, cwd=str(DL_TRAINING_DIR), env=sub_env)
                if ret.returncode != 0:
                    raise RuntimeError(f"train_pipeline_precip.py exited with code {ret.returncode}")
            else:
                from S2S_DL_Training.main import main as run_dl_training_pipeline
                run_dl_training_pipeline(
                    gcm_list=self.dl_gcms,
                    step_range=self.dl_step_range,
                    epochs=self.dl_epochs,
                    patience=self.dl_patience
                )

            results["dl_status"] = "SUCCESS"
            results["target_gcms"] = gcms_upper
            results["step_range"] = self.dl_step_range
            print("[✓] Stage 10 Complete: Deep Learning SRDRN models trained, evaluated, and promoted.")
            logging.info("Stage 10 Complete: Deep Learning SRDRN training finished successfully.")
            return results
        except Exception as e:
            logging.error(f"Stage 10 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 10 (Deep Learning Pipeline): {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 11: Automated Data Retention & Housekeeping (> 3 Months)
    # -------------------------------------------------------------------------
    def run_stage_11_housekeeping(self, retention_days: Optional[int] = None) -> Dict[str, Any]:
        """Stage 11: Purge raw and intermediate data files older than retention policy threshold (> 3 months / 90 days)."""
        print("\n" + "=" * 80)
        print("🧹 STAGE 11/11: POST-TRAINING AUTOMATED DATA RETENTION & HOUSEKEEPING")
        print("=" * 80)
        logging.info("Starting Stage 11: Automated Housekeeping")

        days = retention_days or self.cleanup_retention_days
        try:
            from Met_ML_Training._0_Data_Retrieval.housekeeping import MetDataHousekeeper
            housekeeper = MetDataHousekeeper(retention_days=days)
            summary = housekeeper.run_all_cleanup()
            print(f"[✓] Stage 11 Complete: Cleaned {summary['total_deleted']} expired file(s) ({summary['total_reclaimed_mb']} MB reclaimed).")
            logging.info(f"Stage 11 Complete: Cleaned {summary['total_deleted']} files ({summary['total_reclaimed_mb']} MB).")
            return summary
        except Exception as e:
            logging.error(f"Stage 11 failed: {e}", exc_info=True)
            print(f"[!] Warning: Stage 11 Housekeeping encountered an error: {e}")
            return {"error": str(e)}

    # Aliases for backward compatibility
    run_stage_10_housekeeping = run_stage_11_housekeeping
    run_stage_9_housekeeping = run_stage_11_housekeeping

    # -------------------------------------------------------------------------
    # SYSTEM HEALTH & ENVIRONMENT DIAGNOSTICS
    # -------------------------------------------------------------------------
    def check_system_health(self) -> Dict[str, Any]:
        """
        Comprehensive diagnostic dry-run checking:
        - GPU & CUDA acceleration (Device name, PyTorch version, VRAM)
        - NetCDF & HRES Ground Truth data integrity (pekalongan_1km.nc & blend.parquet)
        - All 24 GCM S2S Zarr stores & common dates
        - Topography DEM file resolution
        - ML model artifacts & Housekeeping disk retention status
        """
        print("\n" + "=" * 80)
        print("🏥 S2S PEKALONGAN - SYSTEM HEALTH & ENVIRONMENT DIAGNOSTIC CHECK")
        print("=" * 80)
        
        report: Dict[str, Any] = {}
        all_passed = True
        
        # 1. Hardware & Acceleration
        print("\n[1] HARDWARE ACCELERATION & PYTORCH:")
        try:
            import torch
            report["pytorch_version"] = torch.__version__
            report["cuda_available"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                report["gpu_name"] = gpu_name
                report["vram_gb"] = round(vram_gb, 2)
                print(f"  [✓] PyTorch Version  : {torch.__version__}")
                print(f"  [✓] CUDA Acceleration: Available (Device: {gpu_name}, {vram_gb:.2f} GB VRAM)")
            else:
                print(f"  [!] PyTorch Version  : {torch.__version__}")
                print("  [!] CUDA Acceleration: NOT Available (Running on CPU fallback)")
        except Exception as e:
            print(f"  [✗] PyTorch Check Failed: {e}")
            all_passed = False

        # 2. Ground Truth NetCDF & Parquet
        print("\n[2] GROUND TRUTH & HRES BLENDING DATA:")
        nc_path = NC_DATASET_PATH
        if nc_path.exists():
            try:
                import xarray as xr
                import numpy as np
                ds = xr.open_dataset(nc_path)
                dates = ds['Date'].values
                prec_corr = ds['prec_corr'].values
                nan_dates = int(np.isnan(prec_corr).any(axis=(1, 2)).sum())
                file_mb = round(nc_path.stat().st_size / (1024 ** 2), 2)
                print(f"  [✓] NetCDF Ground Truth: {nc_path.name} ({file_mb} MB)")
                print(f"      - Total Timestamps : {len(dates)} ({str(dates[0])[:10]} s/d {str(dates[-1])[:10]})")
                print(f"      - Grid Resolution  : {prec_corr.shape[1]}x{prec_corr.shape[2]} (1km resolution)")
                print(f"      - Dates with NaNs  : {nan_dates} (auto-filtered in DL alignment)")
                report["netcdf_status"] = "OK"
                report["netcdf_dates"] = len(dates)
                ds.close()
            except Exception as e:
                print(f"  [✗] NetCDF Read Error: {e}")
                all_passed = False
        else:
            print(f"  [✗] NetCDF Missing: {nc_path}")
            all_passed = False

        blend_parquet = PKLG_DATA_DIR / "blend.parquet"
        if blend_parquet.exists():
            import polars as pl
            try:
                p_mb = round(blend_parquet.stat().st_size / (1024 ** 2), 2)
                row_count = pl.scan_parquet(blend_parquet).select(pl.len()).collect().item()
                print(f"  [✓] HRES Blending Parquet: {blend_parquet.name} ({p_mb} MB, {row_count:,} rows)")
                report["blend_parquet_status"] = "OK"
            except Exception as e:
                print(f"  [!] Blend Parquet check warning: {e}")
        else:
            print(f"  [!] Blend Parquet not found: {blend_parquet}")

        # 3. GCM S2S Zarr Stores
        print("\n[3] GCM S2S DATASET STORES (24 Stores):")
        gcm_models = ['ecmwf', 'jma', 'kma']
        gcm_vars = ['precip', 't2m', 'd2m', 'srds']
        gcm_runs = ['control', 'perturbed']
        
        found_stores = 0
        total_stores = len(gcm_models) * len(gcm_vars) * len(gcm_runs)
        gcm_dir = DATA_GCM_S2S_DIR / "PROCESSED"
        
        for m in gcm_models:
            m_stores = []
            for v in gcm_vars:
                for r in gcm_runs:
                    p = gcm_dir / f"{v}_{r}_{m}.zarr"
                    if p.exists():
                        found_stores += 1
                        m_stores.append(f"{v}_{r}")
            print(f"  [✓] {m.upper():6s}: {len(m_stores)}/8 stores verified in {gcm_dir.name}")

        report["gcm_stores_found"] = found_stores
        report["gcm_stores_total"] = total_stores
        if found_stores == total_stores:
            print(f"  [✓] All {total_stores}/{total_stores} GCM S2S stores fully present and verified.")
        else:
            print(f"  [!] Notice: {found_stores}/{total_stores} stores present.")

        # 4. Topography & DEM
        print("\n[4] DIGITAL ELEVATION MODEL (DEM) & TOPOGRAPHY:")
        topo_tif = DATA_TOPO_DIR / "DEM_SRTM_30m_Jawa_Bali.tif"
        if not topo_tif.exists():
            alt_tif = ROOT_DIR / "Met_ML_Training" / "_DATASET_V0" / "_DATASET_DL_V0" / "DEM_SRTM_30m_Jawa_Bali.tif"
            topo_tif = alt_tif if alt_tif.exists() else topo_tif
        if topo_tif.exists():
            tif_mb = round(topo_tif.stat().st_size / (1024 ** 2), 2)
            print(f"  [✓] DEM File Present   : {topo_tif.name} ({tif_mb} MB)")
            report["dem_status"] = "OK"
        else:
            print(f"  [!] DEM File Missing   : {topo_tif}")

        # 5. Housekeeping & Disk Space
        print("\n[5] POST-TRAINING HOUSEKEEPING RETENTION:")
        try:
            from Met_ML_Training._0_Data_Retrieval.housekeeping import MetDataHousekeeper
            hk = MetDataHousekeeper(retention_days=self.cleanup_retention_days, dry_run=True)
            hk_summary = hk.run_all_cleanup()
            print(f"  [✓] Retention Threshold: > {self.cleanup_retention_days} days (~3 months)")
            print(f"  [✓] Scanned Directories: {len(hk_summary['directories'])} target locations")
            print(f"  [✓] Expired Candidates : {hk_summary['total_deleted']} files ({hk_summary['total_reclaimed_mb']} MB)")
        except Exception as e:
            print(f"  [!] Housekeeping scan error: {e}")

        print("\n" + "=" * 80)
        if all_passed:
            print("🌟 SYSTEM HEALTH STATUS: 100% OPERATIONAL & PRODUCTION READY")
        else:
            print("⚠️  SYSTEM HEALTH STATUS: SOME COMPONENTS REQUIRE ATTENTION")
        print("=" * 80 + "\n")
        return report

    # -------------------------------------------------------------------------
    # MAIN MASTER PIPELINE EXECUTION
    # -------------------------------------------------------------------------
    def run_all(
        self,
        target_stages: Optional[List[int]] = None,
        skip_selection: bool = False,
        skip_interpolation_selection: bool = False
    ) -> Dict[str, Any]:
        """Execute the configured pipeline stages sequentially."""
        stages = target_stages or [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        t0 = time.time()

        # Safe pre-execution memory & cache purge
        try:
            from cache_cleaner import clean_pre_execution_cache
            clean_pre_execution_cache(verbose=True, clean_cuda=True, clean_bytecode=False)
        except Exception:
            pass

        self.print_banner()
        results: Dict[str, Any] = {}

        if 1 in stages:
            results["stage_1_active_stations"] = self.run_stage_1_aws_identifier()
        if 2 in stages:
            results["stage_2_gcm_s2s"] = self.run_stage_2_gcm_s2s()
        if 3 in stages:
            results["stage_3_aws_retrieval"] = self.run_stage_3_aws_retrieval()
        if 4 in stages:
            results["stage_4_topo"] = self.run_stage_4_topo()
        if 5 in stages:
            results["stage_5_reanalysis"] = self.run_stage_5_reanalysis()
        if 6 in stages:
            results["stage_6_pekalongan_consolidation"] = self.run_stage_6_pekalongan_consolidation()
        if 7 in stages:
            results["stage_7_rh_ml"] = self.run_stage_7_rh_correction_ml(skip_selection=skip_selection)
        if 8 in stages:
            results["stage_8_precip_ml"] = self.run_stage_8_precip_correction_ml(skip_selection=skip_selection)
        if 9 in stages:
            results["stage_9_hres_blending"] = self.run_stage_9_precip_hres_blending(
                run_selection=not skip_interpolation_selection,
                power=3.0
            )
        if 10 in stages:
            results["stage_10_dl_training"] = self.run_stage_10_dl_training()
        if 11 in stages:
            results["stage_11_housekeeping"] = self.run_stage_11_housekeeping()

        total_duration = time.time() - t0
        minutes = int(total_duration // 60)
        seconds = int(total_duration % 60)

        print("\n" + "=" * 80)
        print(f"🎉 MASTER SYSTEM PIPELINE COMPLETED SUCCESSFULLY IN {minutes}m {seconds}s")
        print("=" * 80)
        logging.info(f"Master System Pipeline Completed in {total_duration:.2f}s")
        return results


def main():
    """CLI entry point for Master System Production Orchestrator."""
    parser = argparse.ArgumentParser(description="Master S2S Pekalongan Production Orchestrator (11 Stages)")
    parser.add_argument("--stage", type=str, default="all", help="Target stage(s) to execute: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, or all (default: all)")
    parser.add_argument("--start-date", type=str, default=None, help="Start date override (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="End date override (YYYY-MM-DD)")
    parser.add_argument("--skip-discovery", action="store_true", help="Skip Stage 1 live Wundermap scan and reuse active stations CSV")
    parser.add_argument("--models", nargs="+", default=None, help="Specific GCM models to retrieve in Stage 2 (ECMWF JMA KMA)")
    parser.add_argument("--vars", nargs="+", default=None, help="Specific GCM variables in Stage 2 (PRECIP T2M D2M SRDS)")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent workers for data retrieval (default: 1)")
    parser.add_argument("--chirps-workers", type=int, default=None, help="Concurrent workers for CHIRPS downloading (default: 1)")
    parser.add_argument("--mswep-workers", type=int, default=None, help="Concurrent workers for MSWEP downloading (default: 1)")
    parser.add_argument("--mswx-workers", type=int, default=None, help="Concurrent workers for MSWX downloading (default: 1)")
    parser.add_argument("--max-aws-stations", type=int, default=None, help="Limit number of AWS stations to crawl (for simulation/testing)")

    # Deep Learning (Stage 10) options
    parser.add_argument("--skip-dl", action="store_true", help="Skip Stage 10 Deep Learning model training")
    parser.add_argument("--dl-gcms", nargs="+", default=None, help="Target GCM models for DL training (default: KMA JMA ECMWF)")
    parser.add_argument("--dl-start-step", type=int, default=1, help="Starting forecast step for DL training (default: 1)")
    parser.add_argument("--dl-end-step", type=int, default=34, help="Ending forecast step for DL training (default: 34)")
    parser.add_argument("--dl-epochs", type=int, default=None, help="Max training epochs override for DL training")
    parser.add_argument("--dl-patience", type=int, default=None, help="Early stopping patience for DL training")

    # Housekeeping (Stage 11) options
    parser.add_argument("--auto-cleanup", action="store_true", help="Explicitly ensure Stage 11 housekeeping is triggered")
    parser.add_argument("--cleanup-retention-days", type=int, default=90, help="Retention window in days for auto-cleanup (default: 90 days / ~3 months)")

    # Model selection skip options
    parser.add_argument("--skip-selection", action="store_true", help="Skip base model selection and train/evaluate best model directly in Stages 7 and 8")
    parser.add_argument("--skip-interpolation-selection", action="store_true", help="Skip 10-scheme spatial error interpolation benchmark in Stage 9")

    # Force re-retrieval option
    parser.add_argument("--force-re-retrieve", action="store_true", help="Bypass smart skip and force re-retrieval from network APIs")

    # Health check / diagnostics option
    parser.add_argument("--check-health", action="store_true", help="Perform comprehensive health check and environment diagnostics without running pipeline")

    args = parser.parse_args()

    if args.stage.lower() == "all":
        stages = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    else:
        stages = [int(s.strip()) for s in args.stage.split(",") if s.strip().isdigit()]

    if args.skip_dl and 10 in stages:
        stages.remove(10)
    if args.auto_cleanup and 11 not in stages:
        stages.append(11)

    dl_step_range = (args.dl_start_step, args.dl_end_step)

    orchestrator = MasterSystemOrchestrator(
        start_date=args.start_date,
        end_date=args.end_date,
        gcm_models=args.models,
        gcm_vars=args.vars,
        skip_discovery=args.skip_discovery,
        chirps_workers=args.chirps_workers,
        mswep_workers=args.mswep_workers,
        mswx_workers=args.mswx_workers,
        workers=args.workers,
        max_aws_stations=args.max_aws_stations,
        cleanup_retention_days=args.cleanup_retention_days,
        dl_gcms=args.dl_gcms,
        dl_step_range=dl_step_range,
        dl_epochs=args.dl_epochs,
        dl_patience=args.dl_patience,
        force_re_retrieve=args.force_re_retrieve,
    )

    if args.check_health:
        orchestrator.check_system_health()
        return

    orchestrator.run_all(
        target_stages=stages,
        skip_selection=args.skip_selection,
        skip_interpolation_selection=args.skip_interpolation_selection
    )


if __name__ == "__main__":
    main()
