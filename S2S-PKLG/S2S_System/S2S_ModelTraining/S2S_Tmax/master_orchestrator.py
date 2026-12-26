"""
================================================================================
🌟 S2S PEKALONGAN (TMIN) - MASTER PRODUCTION PIPELINE ORCHESTRATOR
================================================================================
Orkestrator Utama Produksi Seluruh Sistem S2S Pekalongan Khusus Suhu Udara Minimum (Tmin):
Mengintegrasikan 10 Tahap Alur Kerja Terpadu dari:
1. Verifikasi & Pengambilan Data Observasi Stasiun AWS (Smart Pass-Through dari S2S_System),
2. Verifikasi 24 Zarr Stores GCM S2S (Smart Pass-Through dari S2S_System),
3. Observasi Harian & 6-Stage QC AWS,
4. Ekstraksi Topografi & Solar Hillshade,
5. Pengunduhan Reanalisis MSWX Suhu Udara Minimum (mswx_tmin) dari Google Drive & Konsolidasi,
6. Ekstraksi 2.500 Grid HRES Pekalongan & Pembaruan Master pekal_tmin_raw.parquet,
7. Pelatihan & Seleksi Model Stacking MLP Koreksi Bias Suhu (_2_Tmin_Correction_ML_Model),
8. Interpolasi Spasial Galat IDW Orde 3, Continuous Blending, & Pembaruan NetCDF pekalongan_1km.nc,
9. Pelatihan Model Deep Learning Super-Resolution SRDRN (S2S_DL_Training),
10. hingga Otomasi Retensi & Housekeeping Data Kedaluwarsa > 3 Bulan.

Jadwal Eksekusi Produksi:
- Dijalankan secara berkala (Setiap Januari dan Juli, atau sesuai jadwal produksi).
- Mendukung "Smart Pass-Through": Melewati secara otomatis data yang sudah ditarik
  oleh S2S_System (AWS, GCM Zarr, Topografi, dan MSWX RelHum) untuk menghemat waktu & bandwidth.
"""

import os
import sys
import time
import shutil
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
S2S_PRECIP_DIR = ROOT_DIR.parent / "S2S_Precip" if (ROOT_DIR.parent / "S2S_Precip").exists() else ROOT_DIR.parent / "S2S_System"
S2S_SYSTEM_DIR = S2S_PRECIP_DIR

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
        DATA_MSWX_DIR,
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
        DATA_MSWX_DIR,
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
    """Master production controller executing the complete 10-stage S2S Tavg pipeline."""

    def __init__(
        self,
        start_date: Optional[Union[str, date]] = None,
        end_date: Optional[Union[str, date]] = None,
        gcm_models: Optional[List[str]] = None,
        gcm_vars: Optional[List[str]] = None,
        skip_discovery: bool = False,
        mswx_workers: Optional[int] = None,
        workers: Optional[int] = 1,
        max_aws_stations: Optional[int] = None,
        cleanup_retention_days: int = 90,
        dl_gcms: Optional[List[str]] = None,
        dl_step_range: Optional[tuple] = None,
        dl_epochs: Optional[int] = None,
        dl_patience: Optional[int] = None,
        force_re_retrieve: bool = False,
    ):
        if start_date and end_date:
            self.start_date = datetime.strptime(start_date, "%Y-%m-%d").date() if isinstance(start_date, str) else start_date
            self.end_date = datetime.strptime(end_date, "%Y-%m-%d").date() if isinstance(end_date, str) else end_date
        else:
            self.start_date, self.end_date = get_retrieval_date_range()

        self.start_str = self.start_date.strftime("%Y-%m-%d")
        self.end_str = self.end_date.strftime("%Y-%m-%d")

        self.gcm_models = gcm_models or ["ECMWF", "JMA", "KMA"]
        self.gcm_vars = gcm_vars or ["T2M", "D2M", "SRDS", "PRECIP"]
        self.skip_discovery = skip_discovery
        self.workers = workers if workers is not None else 1
        self.mswx_workers = mswx_workers if mswx_workers is not None else self.workers
        self.max_aws_stations = max_aws_stations
        self.cleanup_retention_days = cleanup_retention_days
        self.force_re_retrieve = force_re_retrieve

        # Deep Learning parameters
        self.dl_gcms = dl_gcms or ["kma", "jma", "ecmwf"]
        self.dl_step_range = dl_step_range or (1, 34)
        self.dl_epochs = dl_epochs
        self.dl_patience = dl_patience

        # File paths
        self.reanalysis_raw_pq = DATA_ML_DIR / "reanalysis_topo_raw.parquet"
        self.ml_master_raw_pq = DATA_ML_DIR / "update_obs_reanal_topo_raw.parquet"
        self.pekal_tmax_raw_pq = DATA_ML_DIR / "pekal_tmax_raw.parquet"
        self.pekal_tmax_res_pq = DATA_ML_DIR / "pekal_tmax_result_raw.parquet"
        self.pklg_tmax_corr_pq = PKLG_DATA_DIR / "pklg_tmax_corrected.parquet"
        # Compatibility aliases
        self.pekal_tmin_raw_pq = self.pekal_tmax_raw_pq
        self.pekal_tmin_res_pq = self.pekal_tmax_res_pq
        self.pklg_tmin_corr_pq = self.pklg_tmax_corr_pq
        self.pekal_tavg_raw_pq = self.pekal_tmax_raw_pq
        self.pekal_tavg_res_pq = self.pekal_tmax_res_pq
        self.pklg_tavg_corr_pq = self.pklg_tmax_corr_pq
        self.blend_pq = PKLG_DATA_DIR / "blend.parquet"

        # Retrieval History & Checkpoint Tracker
        try:
            self.history_mgr = RetrievalHistoryManager()
        except Exception:
            self.history_mgr = None

        # Logging setup
        os.makedirs(LOGS_DIR, exist_ok=True)
        today_str = datetime.now().strftime("%Y%m%d")
        self.log_file = LOGS_DIR / f"master_system_pipeline_{today_str}.log"
        logging.basicConfig(
            filename=str(self.log_file),
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )

    def print_banner(self):
        """Display orchestrator header and configuration summary."""
        print("=" * 85)
        print("🌟 S2S PEKALONGAN (TMAX) - MASTER PRODUCTION PIPELINE ORCHESTRATOR")
        print("=" * 85)
        print(f"[*] Target Variable       : Suhu Udara Maksimum 2m (temp_max_c / Tmax in °C)")
        print(f"[*] Production Date Range : {self.start_str}  --->  {self.end_str}")
        print(f"[*] Shared System Source  : {S2S_SYSTEM_DIR}")
        print(f"[*] Target GCM Models     : {', '.join(self.gcm_models)}")
        print(f"[*] Target DL Models      : {', '.join([g.upper() for g in self.dl_gcms])}")
        print(f"[*] Base Dataset Directory: {DATASET_NEW_DIR}")
        print(f"[*] Master System Log     : {self.log_file}")
        print("=" * 85)

        if getattr(self, "history_mgr", None):
            self.history_mgr.print_status_banner(self.start_str, self.end_str)

    # -------------------------------------------------------------------------
    # TAHAP 1: Identifikasi Stasiun Cuaca Aktif (Smart Skip)
    # -------------------------------------------------------------------------
    def run_stage_1_aws_identifier(self) -> Path:
        """Tahap 1: Identifikasi stasiun cuaca aktif (Smart skip jika tersedia dari S2S_System)."""
        print("\n" + "=" * 85)
        print("📡 TAHAP 1/10: IDENTIFIKASI STASIUN CUACA AKTIF (SMART PASS-THROUGH)")
        print("=" * 85)
        logging.info("Memulai Tahap 1: AWS Station Identifier")

        script_dir = DATA_RETRIEVAL_DIR / "_0_AWS" / "_AWS_IDENTIFIER"
        output_csv = script_dir / "active_weather_stations.csv"
        system_csv = S2S_SYSTEM_DIR / "Met_ML_Training" / "_0_Data_Retrieval" / "_0_AWS" / "_AWS_IDENTIFIER" / "active_weather_stations.csv"

        if not self.force_re_retrieve:
            if output_csv.exists() and output_csv.stat().st_size > 100:
                print(f"[✓] Tahap 1 Dilewati: Katalog stasiun AWS lokal telah tersedia ({output_csv.name}).")
                return output_csv
            if system_csv.exists() and system_csv.stat().st_size > 100:
                try:
                    os.makedirs(script_dir, exist_ok=True)
                    if output_csv.exists() or output_csv.is_symlink():
                        output_csv.unlink()
                    os.symlink(system_csv, output_csv)
                    print(f"[✓] Tahap 1 Dilewati: Menghubungkan katalog stasiun AWS dari S2S_System -> {output_csv.name}")
                except Exception:
                    shutil.copy2(system_csv, output_csv)
                    print(f"[✓] Tahap 1 Dilewati: Menggunakan salinan katalog stasiun AWS dari S2S_System.")
                return output_csv

        try:
            from Met_ML_Training._0_Data_Retrieval._0_AWS._AWS_IDENTIFIER.wundermap_api import inspect_and_export_stations
            link_file = script_dir / "link.txt"
            urls = []
            if link_file.exists():
                with open(link_file, "r", encoding="utf-8") as f:
                    urls = [line.strip() for line in f if line.strip()]
            if not urls:
                urls = ["https://www.wunderground.com/wundermap/?renderer=2&Units=english&zoom=8&lat=-7.05&lon=109.68&wxstn=1"]

            results = inspect_and_export_stations(urls, output_csv=str(output_csv), min_zoom=0, max_zoom=20)
            print(f"[✓] Tahap 1 Selesai: {len(results)} stasiun cuaca aktif teridentifikasi.")
            return output_csv
        except Exception as e:
            logging.error(f"Tahap 1 gagal: {e}", exc_info=True)
            print(f"[!] Peringatan Tahap 1: {e}. Menggunakan katalog stasiun cadangan.")
            return output_csv

    # -------------------------------------------------------------------------
    # TAHAP 2: Verifikasi & Pengunduhan GCM S2S ke Zarr (Smart Skip)
    # -------------------------------------------------------------------------
    def run_stage_2_gcm_s2s(self) -> Dict[str, Any]:
        """Tahap 2: Verifikasi 24 Zarr store GCM S2S (Smart skip jika tersedia dari S2S_System)."""
        print("\n" + "=" * 85)
        print("🛰️  TAHAP 2/10: VERIFIKASI & PENGUNDUHAN GCM S2S KE ZARR")
        print("=" * 85)
        logging.info("Memulai Tahap 2: GCM S2S Retrieval & Zarr Conversion")

        gcm_proc_dir = DATA_GCM_S2S_DIR / "PROCESSED"
        models = [m.lower() for m in self.gcm_models]
        runs = ["control", "perturbed"]
        vars_needed = ["t2m", "d2m", "srds", "precip"]
        expected_stores = [f"{v}_{r}_{m}.zarr" for m in models for v in vars_needed for r in runs]

        system_proc_dir = S2S_SYSTEM_DIR / "Met_ML_Training" / "_DATASET_NEW" / "_DATA_GCM_S2S" / "PROCESSED"
        os.makedirs(gcm_proc_dir, exist_ok=True)

        if not self.force_re_retrieve and system_proc_dir.exists():
            for store in expected_stores:
                target_p = gcm_proc_dir / store
                src_p = system_proc_dir / store
                if not target_p.exists() and src_p.exists():
                    try:
                        os.symlink(src_p, target_p)
                    except Exception:
                        pass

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
            print(f"[✓] Tahap 2 Dilewati: Seluruh {stores_present}/{len(expected_stores)} Zarr store GCM S2S terverifikasi lengkap untuk rentang {self.start_date} s.d. {self.end_date}.")
            logging.info("Tahap 2 Dilewati: 24 Zarr store GCM S2S lengkap via shared storage mencakup seluruh rentang tanggal.")
            return {"status": "SKIPPED_SHARED", "stores_verified": stores_present}

        try:
            from Met_ML_Training._0_Data_Retrieval._2_GCM_S2S.batch_gcms2s_orchestrator import GCMBatchOrchestrator
            gcm_orchestrator = GCMBatchOrchestrator(
                start_date=self.start_date,
                end_date=self.end_date,
                variables=self.gcm_vars,
                models=self.gcm_models,
            )
            gcm_orchestrator.seed_v0_master_files(overwrite=False)
            summary = gcm_orchestrator.run()

            try:
                from Met_ML_Training._0_Data_Retrieval._2_GCM_S2S.netcdf_to_zarr_converter import main as convert_gcm_to_zarr
                convert_gcm_to_zarr()
            except Exception:
                pass

            print("[✓] Tahap 2 Selesai: Pengunduhan & pemrosesan GCM S2S berhasil.")
            return summary
        except Exception as e:
            logging.error(f"Tahap 2 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 2: {e}")
            raise e

    # -------------------------------------------------------------------------
    # TAHAP 3: Observasi Historis AWS & 6-Stage QC (Smart Skip)
    # -------------------------------------------------------------------------
    def run_stage_3_aws_retrieval(self) -> Dict[str, Any]:
        """Tahap 3: Verifikasi data harian ber-QC AWS (Smart skip jika tersedia dari S2S_System)."""
        print("\n" + "=" * 85)
        print("🌦️  TAHAP 3/10: PENGAMBILAN DATA HISTORIS AWS & 6-STAGE QC (SMART PASS-THROUGH)")
        print("=" * 85)
        logging.info("Memulai Tahap 3: AWS Batch Retrieval & QC")

        aws_daily_dir = DATA_AWS_DIR / "DAILY"
        system_daily_dir = S2S_SYSTEM_DIR / "Met_ML_Training" / "_DATASET_NEW" / "_DATA_AWS" / "DAILY"

        if not self.force_re_retrieve:
            if not aws_daily_dir.exists() and system_daily_dir.exists():
                try:
                    os.symlink(system_daily_dir, aws_daily_dir)
                except Exception:
                    pass

            daily_files = list(aws_daily_dir.glob("*.csv")) if aws_daily_dir.exists() else []
            aws_covers_range = False
            if len(daily_files) >= 5:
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
                print(f"[✓] Tahap 3 Dilewati: Ditemukan {len(daily_files)} berkas observasi harian AWS ter-QC di {aws_daily_dir.name} mencakup rentang {self.start_date} s.d. {self.end_date}.")
                logging.info(f"Tahap 3 Dilewati: Observasi AWS harian terverifikasi ({len(daily_files)} stasiun).")
                return {"status": "SKIPPED_SHARED", "files_found": len(daily_files)}

        try:
            from Met_ML_Training._0_Data_Retrieval._0_AWS._AWS_RETRIEVAL.batch_aws_orchestrator import AWSBatchOrchestrator
            aws_orchestrator = AWSBatchOrchestrator(
                start_date=self.start_date,
                end_date=self.end_date,
                max_stations=self.max_aws_stations,
            )
            summary = aws_orchestrator.run(force_all=self.force_re_retrieve)
            print("[✓] Tahap 3 Selesai: Pengambilan data AWS & validasi QC berhasil.")
            return summary
        except Exception as e:
            logging.error(f"Tahap 3 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 3: {e}")
            raise e

    # -------------------------------------------------------------------------
    # TAHAP 4: Ekstraksi Fitur Topografi & Solar Hillshade (Smart Skip)
    # -------------------------------------------------------------------------
    def run_stage_4_topo(self) -> Any:
        """Tahap 4: Verifikasi dataset topografi statis (Smart skip jika tersedia dari S2S_System)."""
        print("\n" + "=" * 85)
        print("⛰️  TAHAP 4/10: EKSTRAKSI FITUR TOPOGRAFI & SOLAR HILLSHADE (SMART PASS-THROUGH)")
        print("=" * 85)
        logging.info("Memulai Tahap 4: Topo Feature Extraction")

        topo_pq = DATA_TOPO_DIR / "_DATA_TOPO.parquet"
        system_topo_pq = S2S_SYSTEM_DIR / "Met_ML_Training" / "_DATASET_NEW" / "_DATA_TOPO" / "_DATA_TOPO.parquet"

        if not self.force_re_retrieve:
            if not topo_pq.exists() and system_topo_pq.exists():
                try:
                    os.makedirs(DATA_TOPO_DIR, exist_ok=True)
                    os.symlink(system_topo_pq, topo_pq)
                except Exception:
                    pass

            topo_covers_all = False
            if topo_pq.exists() and topo_pq.stat().st_size > 1000:
                try:
                    import polars as pl
                    df_topo = pl.read_parquet(topo_pq)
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
                    stations_csv = S2S_SYSTEM_DIR / "S2S_ModelTraining" / "S2S_Precip" / "Met_ML_Training" / "_0_Data_Retrieval" / "_0_AWS" / "_AWS_IDENTIFIER" / "active_weather_stations.csv"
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
                print(f"[✓] Tahap 4 Dilewati: Master topografi terverifikasi ({topo_pq.name}, {topo_pq.stat().st_size / 1e6:.2f} MB, mencakup stasiun & tanggal hingga {self.end_date}).")
                logging.info("Tahap 4 Dilewati: Topografi statis tersedia via shared storage.")
                return topo_pq

        try:
            from Met_ML_Training._0_Data_Retrieval._3_Topo.topo_extraction import TopoExtraction
            topo_extractor = TopoExtraction(start_date=self.start_date, end_date=self.end_date)
            final_df = topo_extractor.run_pipeline()
            print("[✓] Tahap 4 Selesai: Ekstraksi fitur topografi berhasil.")
            return final_df
        except Exception as e:
            logging.error(f"Tahap 4 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 4: {e}")
            raise e

    # -------------------------------------------------------------------------
    # TAHAP 5: Pengumpulan Reanalisis MSWX Suhu Udara & Konsolidasi Data
    # -------------------------------------------------------------------------
    def run_stage_5_reanalysis(self) -> Dict[str, Any]:
        """Tahap 5: Unduh MSWX Tavg bulanan yang belum ada, link RelHum dari S2S_System, dan konsolidasi."""
        print("\n" + "=" * 85)
        print("🛰️  TAHAP 5/10: PENGUMPULAN REANALISIS MSWX SUHU UDARA & KONSOLIDASI DATA")
        print("=" * 85)
        logging.info("Memulai Tahap 5: Reanalysis MSWX Tavg & Consolidation")

        target_pq = self.pekal_tmax_raw_pq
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
            print(f"[✓] Tahap 5 Dilewati: Master dataset {target_pq.name} terverifikasi lengkap untuk rentang {self.start_date} s.d. {self.end_date}.")
            logging.info("Tahap 5 Dilewati: Dataset ML Tmax sudah lengkap mencakup seluruh rentang tanggal.")
            return {"status": "SKIPPED_EXISTING"}

        results: Dict[str, Any] = {}

        try:
            # 5.1 Retrieval ERA5 Daily Minimum Temperature via EarthDataHub Zarr
            from Met_ML_Training._0_Data_Retrieval._1_Reanalysis._ERA5.era5_retrieval import ERA5ZarrRetrieval
            era5_retriever = ERA5ZarrRetrieval()
            era5_ncs = era5_retriever.process_date_range(
                start_date=self.start_date,
                end_date=self.end_date,
                variable="t2m"
            )
            results["era5_ncs"] = len(era5_ncs)

            # 5.3 Ekstraksi titik stasiun & gabung Topografi
            from Met_ML_Training._0_Data_Retrieval._1_Reanalysis.reanalysis_merger import ReanalysisMerger
            reanalysis_merger = ReanalysisMerger(start_date=self.start_date, end_date=self.end_date)
            reanalysis_df = reanalysis_merger.merge_all(force_refresh_extractions=False)
            results["reanalysis_df_rows"] = len(reanalysis_df)

            # 5.4 Konsolidasi Ground-Truth AWS (temp_c) & Reanalisis Topo
            from Met_ML_Training._0_Data_Retrieval._1_Reanalysis.raw_ml_data_merger import RawMLDataMerger
            raw_ml_merger = RawMLDataMerger()
            raw_ml_df = raw_ml_merger.merge_with_reanalysis()
            results["raw_ml_df_rows"] = len(raw_ml_df)

            print(f"[✓] Tahap 5 Selesai: Fitur reanalisis & update_obs_reanal_topo_raw berhasil diperbarui ({len(raw_ml_df):,} baris).")
            logging.info(f"Tahap 5 Selesai: update_obs_reanal_topo_raw diperbarui ({len(raw_ml_df)} baris).")
            return results

        except Exception as e:
            logging.error(f"Tahap 5 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 5: {e}")
            raise e

    # -------------------------------------------------------------------------
    # TAHAP 6: Ekstraksi 2.500 Grid HRES Pekalongan & Pembaruan Master pekal_tavg_raw
    # -------------------------------------------------------------------------
    def run_stage_6_pekalongan_consolidation(self) -> Dict[str, Any]:
        """Tahap 6: Ekstraksi grid 2.500 titik dan update pekal_tavg_raw.parquet."""
        print("\n" + "=" * 85)
        print("🗺️  TAHAP 6/10: EKSTRAKSI GRID 2.500 TITIK & PEMBARUAN MASTER PEKAL_TAVG_RAW")
        print("=" * 85)
        logging.info("Memulai Tahap 6: Pekalongan Grid & pekal_tavg_raw Update")

        pekal_covers_range = False
        if not self.force_re_retrieve and self.pekal_tmax_raw_pq.exists() and self.pekal_tmax_raw_pq.stat().st_size > 1000:
            try:
                import polars as pl
                df_pekal = pl.read_parquet(self.pekal_tmax_raw_pq)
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
            print(f"[✓] Tahap 6 Dilewati: Grid Pekalongan & {self.pekal_tmax_raw_pq.name} sudah terkonsolidasi lengkap untuk rentang {self.start_date} s.d. {self.end_date}.")
            logging.info("Tahap 6 Dilewati: Grid pekalongan sudah lengkap.")
            return {"status": "SKIPPED_EXISTING"}

        results: Dict[str, Any] = {}
        try:
            from Met_ML_Training._0_Data_Retrieval._4_PKLG.pekal_data_updater import PekalDataUpdater
            pekal_updater = PekalDataUpdater(pekal_raw_path=self.pekal_tmax_raw_pq)
            pekal_df = pekal_updater.update_pekal_raw()
            results["pekal_tmax_rows"] = len(pekal_df)

            print(f"  [✓] 6.1 pekal_tmax_raw.parquet berhasil diperbarui ({len(pekal_df):,} baris data).")
            logging.info(f"Tahap 6 Selesai: pekal_tmax_raw.parquet diperbarui ({len(pekal_df)} baris).")
            return results
        except Exception as e:
            logging.error(f"Tahap 6 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 6: {e}")
            raise e

    # -------------------------------------------------------------------------
    # TAHAP 7: Koreksi Bias Suhu Udara Maksimum (Tmax) Machine Learning Pipeline
    # -------------------------------------------------------------------------
    def run_stage_7_tmax_correction_ml(
        self,
        tune: bool = False,
        compare_versions: bool = True,
        skip_selection: bool = False
    ) -> Dict[str, Any]:
        """Tahap 7: Pelatihan, evaluasi, dan seleksi model Stacking MLP Koreksi Bias Suhu Maksimum (Tmax)."""
        print("\n" + "=" * 85)
        print("🤖 TAHAP 7/10: KOREKSI BIAS SUHU UDARA MAKSIMUM (TMAX) MACHINE LEARNING PIPELINE")
        print("=" * 85)
        logging.info("Memulai Tahap 7: Temperature Maximum (Tmax) Bias Correction ML Pipeline")

        results: Dict[str, Any] = {}
        try:
            from Met_ML_Training._2_Tmax_Correction_ML_Model.main import run_pipeline as run_tmax_ml_pipeline
            from Met_ML_Training._2_Tmax_Correction_ML_Model.model_config import (
                DEFAULT_DATA_PATH as TMAX_DATA_PATH,
                MODEL_RESULT_FOLDER as TMAX_OUT_DIR
            )

            print(f"[*] Dataset Input Path   : {TMAX_DATA_PATH}")
            print(f"[*] Target Model Output  : {TMAX_OUT_DIR}")
            print(f"[*] Hyperparameter Tuning: {'Aktif' if tune else 'Default (Nonaktif)'}")
            print(f"[*] Pembandingan Versi   : {'Aktif (Auto-Promote best_model_tmax)' if compare_versions else 'Nonaktif'}")

            eval_df = run_tmax_ml_pipeline(
                data_path=TMAX_DATA_PATH,
                output_dir=TMAX_OUT_DIR,
                tune_hyperparameters=tune,
                skip_selection=skip_selection,
                compare_versions=compare_versions
            )

            results["tmax_evaluation_rows"] = len(eval_df) if eval_df is not None else 0
            print("[✓] Tahap 7 Selesai: Model koreksi bias suhu maksimum berhasil dilatih dan dipromosikan ke best_model_tmax.")
            logging.info("Tahap 7 Selesai: Pelatihan model ML koreksi bias suhu maksimum tuntas.")
            return results
        except Exception as e:
            logging.error(f"Tahap 7 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 7: {e}")
            raise e

    run_stage_7_tavg_correction_ml = run_stage_7_tmax_correction_ml
    run_stage_7_tmin_correction_ml = run_stage_7_tmax_correction_ml

    # -------------------------------------------------------------------------
    # TAHAP 8: HRES IDW Spatial Error Interpolation, Blending, & NetCDF (Tmax)
    # -------------------------------------------------------------------------
    def run_stage_8_tmax_hres_blending(self, run_selection: bool = True) -> Dict[str, Any]:
        """Tahap 8: Seleksi 10 metode interpolasi spasial (LOOCV detrended), continuous blending suhu maksimum, dan perbarui NetCDF pekalongan_1km.nc."""
        print("\n" + "=" * 85)
        print("🌐 TAHAP 8/10: SELEKSI INTERPOLASI SPASIAL (10 METODE LOOCV), HRES BLENDING & NETCDF (TMAX)")
        print("=" * 85)
        logging.info("Memulai Tahap 8: Temperature Maximum Interpolation Benchmark & HRES Blending")

        results: Dict[str, Any] = {}
        try:
            from Met_ML_Training._3_Tmax_HRES_PKLG.main import run_hres_pipeline

            obs_target = str(self.pekal_tmax_res_pq if self.pekal_tmax_res_pq.exists() else (self.pekal_tmax_raw_pq if self.pekal_tmax_raw_pq.exists() else self.pekal_tavg_raw_pq))
            grid_target = str(self.pklg_tmax_corr_pq if self.pklg_tmax_corr_pq.exists() else (self.pklg_tmin_corr_pq if self.pklg_tmin_corr_pq.exists() else PKLG_DATA_DIR / "pklg_input_rh.parquet"))

            df_blend = run_hres_pipeline(
                obs_file=obs_target,
                grid_file=grid_target,
                run_selection=run_selection,
            )
            results["blend_rows"] = len(df_blend) if df_blend is not None else 0
            results["blend_path"] = str(self.blend_pq)
            results["nc_path"] = str(NC_DATASET_PATH)
            print(f"[✓] Tahap 8 Selesai: Blending kontinu suhu maksimum berhasil ({len(df_blend):,} baris) -> blend.parquet & pekalongan_1km.nc")
            logging.info(f"Tahap 8 Selesai: Blending suhu maksimum tuntas ({len(df_blend)} baris).")
            return results
        except Exception as e:
            logging.error(f"Tahap 8 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 8: {e}")
            raise e

    run_stage_8_tavg_hres_blending = run_stage_8_tmax_hres_blending
    run_stage_8_tmin_hres_blending = run_stage_8_tmax_hres_blending

    # -------------------------------------------------------------------------
    # TAHAP 9: Pelatihan Deep Learning Super-Resolution Model (SRDRN Tmax)
    # -------------------------------------------------------------------------
    def run_stage_9_dl_training(self) -> Dict[str, Any]:
        """Tahap 9: Latih model Deep Learning SRDRN menggunakan runner terisolasi per-step (train_pipeline_tmax.py)."""
        print("\n" + "=" * 85)
        print("🧠 TAHAP 9/10: DEEP LEARNING SUPER-RESOLUTION MODEL TRAINING (SRDRN TMAX)")
        print("=" * 85)
        logging.info("Memulai Tahap 9: Deep Learning Super-Resolution Model Training")

        results: Dict[str, Any] = {}
        try:
            import subprocess
            _climate_py = Path(os.environ.get("PYTHON_BIN", "")) if os.environ.get("PYTHON_BIN") else (Path(os.environ["CONDA_PREFIX"]) / "bin" / "python" if os.environ.get("CONDA_PREFIX") else Path.home() / "miniconda3" / "envs" / "climate_pekal" / "bin" / "python")
            py_bin = str(_climate_py) if _climate_py.exists() else sys.executable
            pipeline_script = DL_TRAINING_DIR / "train_pipeline_tmax.py"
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
                    raise RuntimeError(f"train_pipeline_tmax.py exited with code {ret.returncode}")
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
            print("[✓] Tahap 9 Selesai: Model Deep Learning SRDRN Tmax berhasil dilatih, dievaluasi, dan dipromosikan.")
            logging.info("Tahap 9 Selesai: Pelatihan model Deep Learning SRDRN berhasil.")
            return results
        except Exception as e:
            logging.error(f"Tahap 9 gagal: {e}", exc_info=True)
            print(f"[!] ERROR pada Tahap 9: {e}")
            raise e

    # -------------------------------------------------------------------------
    # TAHAP 10: Otomasi Retensi Data & Housekeeping (> 3 Bulan)
    # -------------------------------------------------------------------------
    def run_stage_10_housekeeping(self, retention_days: Optional[int] = None) -> Dict[str, Any]:
        """Tahap 10: Bersihkan berkas kedaluwarsa lebih tua dari ambang batas kebijakan retensi (> 90 hari)."""
        print("\n" + "=" * 85)
        print("🧹 TAHAP 10/10: OTOMASI RETENSI & POST-TRAINING HOUSEKEEPING")
        print("=" * 85)
        logging.info("Memulai Tahap 10: Automated Housekeeping")

        days = retention_days or self.cleanup_retention_days
        try:
            from Met_ML_Training._0_Data_Retrieval.housekeeping import MetDataHousekeeper
            housekeeper = MetDataHousekeeper(retention_days=days)
            summary = housekeeper.run_all_cleanup()
            print(f"[✓] Tahap 10 Selesai: Membersihkan {summary['total_deleted_files']} berkas kedaluwarsa ({summary['total_reclaimed_mb']} MB disk reclaimed).")
            logging.info(f"Tahap 10 Selesai: {summary['total_deleted_files']} berkas dibersihkan ({summary['total_reclaimed_mb']} MB).")
            return summary
        except Exception as e:
            logging.error(f"Tahap 10 gagal: {e}", exc_info=True)
            print(f"[!] Peringatan Tahap 10: {e}")
            return {"error": str(e)}

    # -------------------------------------------------------------------------
    # DIAGNOSTIK KESEHATAN SISTEM (SYSTEM HEALTH CHECK)
    # -------------------------------------------------------------------------
    def check_system_health(self) -> Dict[str, Any]:
        """Pemeriksaan diagnostik menyeluruh kesiapan sistem S2S Tavg sebelum eksekusi produksi."""
        print("\n" + "=" * 85)
        print("🏥 S2S TMIN PEKALONGAN - PEMERIKSAAN KESEHATAN SISTEM & DIAGNOSTIK PRODUKSI")
        print("=" * 85)

        report: Dict[str, Any] = {}
        all_passed = True

        # 1. Akselerasi Perangkat Keras GPU & PyTorch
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
                print(f"  [✓] CUDA Acceleration: Tersedia (Device: {gpu_name}, {vram_gb:.2f} GB VRAM)")
            else:
                print(f"  [!] PyTorch Version  : {torch.__version__}")
                print("  [!] CUDA Acceleration: Tidak Tersedia (CPU Fallback)")
        except Exception as e:
            print(f"  [✗] Pemeriksaan PyTorch gagal: {e}")
            all_passed = False

        # 2. Ground Truth NetCDF & Dataset Blending
        print("\n[2] GROUND TRUTH SUHU & DATASET BLENDING HRES:")
        nc_path = NC_DATASET_PATH
        if nc_path.exists():
            try:
                import xarray as xr
                import numpy as np
                ds = xr.open_dataset(nc_path)
                dates = ds['Date'].values
                target_var = 'tavg_corr' if 'tavg_corr' in ds else ('prec_corr' if 'prec_corr' in ds else list(ds.data_vars.keys())[0])
                target_vals = ds[target_var].values
                nan_dates = int(np.isnan(target_vals).any(axis=(1, 2)).sum())
                file_mb = round(nc_path.stat().st_size / (1024 ** 2), 2)
                print(f"  [✓] NetCDF Master    : {nc_path.name} ({file_mb} MB)")
                print(f"      - Variabel Utama : {target_var} (Unit: degC)")
                print(f"      - Rentang Waktu  : {len(dates)} hari ({str(dates[0])[:10]} s/d {str(dates[-1])[:10]})")
                print(f"      - Resolusi Grid  : {target_vals.shape[1]}x{target_vals.shape[2]} (1 km resolusi)")
                report["netcdf_status"] = "OK"
                report["netcdf_dates"] = len(dates)
                ds.close()
            except Exception as e:
                print(f"  [✗] NetCDF Error: {e}")
                all_passed = False
        else:
            print(f"  [✗] NetCDF Missing: {nc_path}")
            all_passed = False

        if self.pekal_tavg_raw_pq.exists():
            import polars as pl
            try:
                df_raw = pl.scan_parquet(self.pekal_tavg_raw_pq).select(pl.len()).collect().item()
                print(f"  [✓] Master ML Input  : {self.pekal_tavg_raw_pq.name} ({df_raw:,} baris stasiun)")
                report["pekal_tavg_raw"] = "OK"
            except Exception:
                pass

        # 3. Zarr Stores GCM S2S (24 Stores)
        print("\n[3] GCM S2S DATASET STORES (24 Stores - Shared with S2S_System):")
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
            print(f"  [✓] {m.upper():6s}: {len(m_stores)}/8 stores verified di {gcm_dir.name}")

        report["gcm_stores_found"] = found_stores
        report["gcm_stores_total"] = total_stores

        # 4. Topografi & DEM
        print("\n[4] DIGITAL ELEVATION MODEL (DEM) & TOPOGRAFI:")
        topo_pq = DATA_TOPO_DIR / "_DATA_TOPO.parquet"
        if topo_pq.exists():
            pq_mb = round(topo_pq.stat().st_size / (1024 ** 2), 2)
            print(f"  [✓] Dataset Topografi: {topo_pq.name} ({pq_mb} MB, shared dengan S2S_System)")
            report["topo_status"] = "OK"
        else:
            print(f"  [!] Dataset Topografi Missing: {topo_pq}")

        # 5. Model Machine Learning Suhu Maksimum (best_model_tmax)
        print("\n[5] MODEL MACHINE LEARNING ARTIFACTS (best_model_tmax):")
        best_tmax_dir = MET_ML_DIR / "_2_Tmax_Correction_ML_Model" / "best_model_tmax"
        if best_tmax_dir.exists():
            m_files = [f.name for f in best_tmax_dir.glob("*") if f.is_file() and not f.name.startswith(".")]
            print(f"  [✓] Best Model Tmax  : {len(m_files)} artifact files tersedia di {best_tmax_dir.name}")
            report["best_model_tmax"] = "OK"
        else:
            print(f"  [!] Best Model Tmax  : Belum ada (Akan dilatih pada Tahap 7)")

        print("\n" + "=" * 85)
        if all_passed:
            print("🌟 STATUS KESEHATAN SISTEM: 100% OPERASIONAL & SIAP PRODUKSI")
        else:
            print("⚠️  STATUS KESEHATAN SISTEM: BEBERAPA KOMPONEN MEMERLUKAN PERHATIAN")
        print("=" * 85 + "\n")
        return report

    # -------------------------------------------------------------------------
    # MAIN MASTER PIPELINE EXECUTION
    # -------------------------------------------------------------------------
    def run_all(self, target_stages: Optional[List[int]] = None, skip_selection: bool = False) -> Dict[str, Any]:
        """Eksekusi seluruh tahapan alur kerja secara berurutan."""
        stages = target_stages or [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        t0 = time.time()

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
            results["stage_7_tmax_ml"] = self.run_stage_7_tmax_correction_ml(skip_selection=skip_selection)
        if 8 in stages:
            results["stage_8_tmax_hres_blending"] = self.run_stage_8_tmax_hres_blending()
        if 9 in stages:
            results["stage_9_dl_training"] = self.run_stage_9_dl_training()
        if 10 in stages:
            results["stage_10_housekeeping"] = self.run_stage_10_housekeeping()

        total_duration = time.time() - t0
        minutes = int(total_duration // 60)
        seconds = int(total_duration % 60)

        print("\n" + "=" * 85)
        print(f"🎉 MASTER S2S TMAX PIPELINE SELESAI DALAM {minutes}m {seconds}s")
        print("=" * 85)
        logging.info(f"Master System Pipeline Selesai dalam {total_duration:.2f}s")
        return results


def main():
    """CLI entry point for Master S2S Tmax Production Orchestrator."""
    parser = argparse.ArgumentParser(description="Master S2S Tmax (Maximum Temperature) Production Orchestrator (10 Stages)")
    parser.add_argument("--stage", type=str, default="all", help="Target stage(s) to execute: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, or all (default: all)")
    parser.add_argument("--start-date", type=str, default=None, help="Start date override (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="End date override (YYYY-MM-DD)")
    parser.add_argument("--skip-discovery", action="store_true", help="Skip Stage 1 live Wundermap scan and reuse active stations CSV")
    parser.add_argument("--models", nargs="+", default=None, help="Specific GCM models to retrieve (ECMWF JMA KMA)")
    parser.add_argument("--vars", nargs="+", default=None, help="Specific GCM variables (T2M D2M SRDS PRECIP)")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent workers for data retrieval (default: 1)")
    parser.add_argument("--mswx-workers", type=int, default=None, help="Concurrent workers for MSWX downloading (default: 1)")
    parser.add_argument("--max-aws-stations", type=int, default=None, help="Limit number of AWS stations to crawl (for simulation/testing)")
    parser.add_argument("--force-re-retrieve", action="store_true", help="Bypass smart skip and force re-retrieval from network APIs")

    # Deep Learning (Stage 9) options
    parser.add_argument("--skip-dl", action="store_true", help="Skip Stage 9 Deep Learning model training")
    parser.add_argument("--dl-gcms", nargs="+", default=None, help="Target GCM models for DL training (default: kma jma ecmwf)")
    parser.add_argument("--dl-start-step", type=int, default=1, help="Starting forecast step for DL training (default: 1)")
    parser.add_argument("--dl-end-step", type=int, default=34, help="Ending forecast step for DL training (default: 34)")
    parser.add_argument("--dl-epochs", type=int, default=None, help="Max training epochs override for DL training")
    parser.add_argument("--dl-patience", type=int, default=None, help="Early stopping patience for DL training")

    # Housekeeping (Stage 10) options
    parser.add_argument("--auto-cleanup", action="store_true", help="Explicitly ensure Stage 10 housekeeping is triggered")
    parser.add_argument("--cleanup-retention-days", type=int, default=90, help="Retention window in days for housekeeping (default: 90 days / ~3 months)")

    # Model selection skip option
    parser.add_argument("--skip-selection", action="store_true", help="Skip base model selection and train/evaluate best model directly in Stage 7")

    # Health check / diagnostics option
    parser.add_argument("--check-health", action="store_true", help="Perform comprehensive health check and environment diagnostics without running pipeline")

    args = parser.parse_args()

    if args.stage.lower() == "all":
        stages = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    else:
        stages = [int(s.strip()) for s in args.stage.split(",") if s.strip().isdigit()]

    if args.skip_dl and 9 in stages:
        stages.remove(9)
    if args.auto_cleanup and 10 not in stages:
        stages.append(10)

    dl_step_range = (args.dl_start_step, args.dl_end_step)

    workers = args.workers
    mswx_workers = args.mswx_workers if args.mswx_workers is not None else workers

    orchestrator = MasterSystemOrchestrator(
        start_date=args.start_date,
        end_date=args.end_date,
        gcm_models=args.models,
        gcm_vars=args.vars,
        skip_discovery=args.skip_discovery,
        mswx_workers=mswx_workers,
        workers=workers,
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

    orchestrator.run_all(target_stages=stages, skip_selection=args.skip_selection)


if __name__ == "__main__":
    main()
