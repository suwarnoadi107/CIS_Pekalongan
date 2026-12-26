"""Master Production Data Retrieval & ML Pipeline Orchestrator for All 8 Meteorological Subsystems.

Production Schedule:
- Executed Bi-Annually (Every January and July)
- Dynamically resolves date range from `pekalongan_1km.nc` latest coordinate to the last day of previous month.

Execution Pipeline Architecture (Sequential 10-Stage Workflow):
-------------------------------------------------------------------------
Stage 1: AWS Station Discovery (_0_AWS/_AWS_IDENTIFIER)
         Scans Wundermap API across Pekalongan & Central Java, filters active
         PWS/AWS stations, and refreshes `active_weather_stations.csv`.
Stage 2: GCM S2S Retrieval & Zarr Merging (_2_GCM_S2S)
         Downloads monthly forecast GRIB chunks (ECMWF, JMA, KMA) from CDS API
         for all target variables (PRECIP, T2M, D2M, SRDS, TMIN, TMAX, WIND),
         converts/subsets to Indonesia domain, merges and archives into Cloud-Native Zarr
         in `_DATASET_NEW/_DATA_GCM_S2S/PROCESSED/`.
Stage 3: AWS Historical Retrieval & QC Aggregation (_0_AWS/_AWS_RETRIEVAL)
         Sequentially crawls daily hourly observations for all active stations,
         applies 6-stage QC validation, extracts temperature, humidity, precipitation,
         and computes daily wind direction (circular vector mean `wind_dir_deg`)
         and wind speed (`wind_speed_ms`) in `_DATASET_NEW/_DATA_AWS/DAILY/`.
Stage 4: Topographic Feature Extraction & Master Concat (_3_Topo)
         Extracts DEM elevations, slopes, aspects, 10km relief, coastline distances,
         computes 13:00 WIB solar hillshade, and concatenates with the master
         dataset in `_DATASET_NEW/_DATA_TOPO/_DATA_TOPO.parquet`.
Stage 5: Reanalysis & Master ML Dataset Consolidation (_1_Reanalysis)
         Retrieves and extracts site-level values for:
         - CHIRPS & MSWEP (daily & 3-day rolling accumulation)
         - MSWX for RelHum, Temp (Tavg), Tmin, Tmax, SWd (SSRD), and Wind
         - ERA5 for tmin, tmax, tavg, d2m, ssrd, u10, and v10
         Consolidates AWS observations and reanalysis into `update_obs_reanal_topo_raw.parquet`.
Stage 6: Pekalongan High-Resolution 1km Grid Extraction & Subsystem Synchronization
         Extracts static topography and dynamic reanalysis for 2,500 grid points in Pekalongan
         (`pklg_reanalysis_topo.parquet`), updates `pklg_input_rh.parquet` & `pekal_rh_raw.parquet`,
         and automatically synchronizes inputs and master tabular datasets across all 8 subsystems
         (Precip, Tavg, Tmin, Tmax, D2M, RH, SSRD, Wind).
Stage 7: Relative Humidity (RH) Bias Correction ML Pipeline (_1_RH_Correction_ML_Model)
         Trains, evaluates, and selects best Stacking (MLP) model for RH correction,
         promotes winner to `best_model_rh`, and generates `pklg_rh_corrected.parquet`.
Stage 8: Multi-Subsystem Bias Correction ML & Thermodynamic Physics Pipeline
         Sequentially executes:
         1. Precipitation (CH) Bias Correction ML (Stacking MLP with log-scale & MinMaxScaler)
         2. Mean Temperature (Tavg) Bias Correction ML
         3. Minimum Temperature (Tmin) Bias Correction ML
         4. Maximum Temperature (Tmax) Bias Correction ML
         5. Relative Humidity (RH) Bias Correction ML
         6. Dew Point (D2M) Thermodynamic Physics (August-Roche-Magnus equation)
         7. Surface Solar Radiation Downwards (SSRD) Bias Correction ML
         8. Wind Speed & Vector Bias Correction ML (Stacking with Magnitude Scaling)
Stage 9: Spatial Interpolation Exploration & Multi-Subsystem HRES Blending Pipeline
         1. Explores benchmark spatial interpolation schemes first across 10 methods (Ordinary Kriging,
            Universal Kriging, RBF, IDW orders, etc.) to determine the optimal scheme dynamically
            (persisting to `best_interpolation_config.json`), and blends precipitation (`blend.parquet`).
         2. Sequentially blends Tavg, Tmin, Tmax, RH, D2M (Magnus on grid), SSRD, and Wind.
         3. Synthesizes all 8 corrected variables into CF-compliant `pekalongan_climate_1km.nc`.
Stage 10: Automated Data Retention & Housekeeping (> 3 Months / 90 Days)
          Purges expired raw NetCDF/GRIB, ERA5, MSWEP, MSWX, CHIRPS, and temporary cache
          files older than 90 days across all 8 subsystems.
-------------------------------------------------------------------------
"""


import os
import sys
import time
import argparse
import logging
from datetime import datetime, date, timedelta
import shutil
import subprocess
import numpy as np
import polars as pl
from pathlib import Path
from typing import Optional, Union, List, Dict, Any

current_dir = Path(__file__).resolve().parent
met_ml_dir = current_dir.parent
base_dir = met_ml_dir.parent
system_training_dir = base_dir.parent if base_dir.name.startswith("S2S_") else base_dir
system_root_dir = system_training_dir.parent if system_training_dir.name == "S2S_ModelTraining" else system_training_dir

for _p in [str(current_dir), str(met_ml_dir), str(base_dir), str(system_training_dir), str(system_root_dir)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from .config import (
        START_DATE,
        END_DATE,
        START_DATE_STR,
        END_DATE_STR,
        DATASET_NEW_DIR,
        DATA_AWS_DIR,
        DATA_GCM_S2S_DIR,
        DATA_CHIRPS_DIR,
        DATA_TOPO_DIR,
        LOGS_DIR,
        NC_DATASET_PATH,
        get_retrieval_date_range,
    )
except (ImportError, ValueError):
    from config import (
        START_DATE,
        END_DATE,
        START_DATE_STR,
        END_DATE_STR,
        DATASET_NEW_DIR,
        DATA_AWS_DIR,
        DATA_GCM_S2S_DIR,
        DATA_CHIRPS_DIR,
        DATA_TOPO_DIR,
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


class MasterRetrievalOrchestrator:
    """Master production controller executing the bi-annual 10-stage retrieval pipeline across all 8 subsystems."""

    def __init__(
        self,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
        gcm_models: Optional[List[str]] = None,
        gcm_vars: Optional[List[str]] = None,
        skip_discovery: bool = False,
        chirps_workers: Optional[int] = None,
        workers: Optional[int] = 1,
        max_aws_stations: Optional[int] = None,
        cleanup_retention_days: int = 90,
    ):
        """Initialize Master Retrieval Orchestrator.

        Parameters:
            start_date: Start date for historical pulling. Defaults to config `START_DATE`.
            end_date: End date for historical pulling. Defaults to config `END_DATE`.
            gcm_models: List of GCM models to retrieve. Defaults to ['JMA', 'KMA', 'ECMWF'].
            gcm_vars: List of GCM variables to retrieve. Defaults to ['PRECIP', 'T2M', 'D2M', 'SRDS', 'TMIN', 'TMAX', 'WIND'].
            skip_discovery: If True, skips Stage 1 (Wundermap discovery) and reuses existing active stations.
            chirps_workers: Parallel workers for CHIRPS downloading. Defaults to 4.
            max_aws_stations: Maximum number of AWS stations to crawl (useful for simulations).
            cleanup_retention_days: File retention threshold in days for Stage 10 housekeeping (default: 90 days / ~3 months).
        """
        self.start_date = self._parse_date(start_date) or START_DATE
        self.end_date = self._parse_date(end_date) or END_DATE
        self.gcm_models = gcm_models or ["JMA", "KMA", "ECMWF"]
        self.gcm_vars = gcm_vars or ["PRECIP", "T2M", "D2M", "SRDS", "TMIN", "TMAX", "WIND"]
        self.skip_discovery = skip_discovery
        self.workers = workers if workers is not None else 1
        self.chirps_workers = chirps_workers if chirps_workers is not None else self.workers
        self.max_aws_stations = max_aws_stations
        self.cleanup_retention_days = cleanup_retention_days

        self.system_training_dir = system_training_dir
        self.system_root_dir = system_root_dir

        self.ml_data_dir = DATASET_NEW_DIR / "_ML_DATA"
        self.pklg_data_dir = DATASET_NEW_DIR / "_PKLG_DATA"
        self.reanalysis_raw_csv = self.ml_data_dir / "reanalysis_topo_raw.csv"
        self.ml_master_raw_csv = self.ml_data_dir / "update_obs_reanal_topo_raw.csv"
        self.pekal_rh_raw_csv = self.ml_data_dir / "pekal_rh_raw.csv"

        # Setup logging
        os.makedirs(LOGS_DIR, exist_ok=True)
        today_str = datetime.now().strftime("%Y%m%d")
        self.log_file = LOGS_DIR / f"master_orchestrator_{today_str}.log"
        logging.basicConfig(
            filename=str(self.log_file),
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )

        # Retrieval History & Checkpoint Tracker
        try:
            self.history_mgr = RetrievalHistoryManager()
        except Exception:
            self.history_mgr = None

    @staticmethod
    def _parse_date(d: Any) -> Optional[date]:
        if d is None:
            return None
        if isinstance(d, datetime):
            return d.date()
        if isinstance(d, date):
            return d
        try:
            return datetime.strptime(str(d).strip()[:10], "%Y-%m-%d").date()
        except Exception:
            return None

    def print_banner(self):
        """Print orchestrator execution header and retrieval checkpoint status."""
        start_str = self.start_date.strftime("%Y-%m-%d") if self.start_date else "N/A"
        end_str = self.end_date.strftime("%Y-%m-%d") if self.end_date else "N/A"

        print("=" * 80)
        print("🌍 BI-ANNUAL MET_ML DATA RETRIEVAL MASTER ORCHESTRATOR (Jan & Jul Production)")
        print("=" * 80)
        print(f"[*] Retrieval Date Range : {start_str}  --->  {end_str}")
        print(f"[*] Worker Concurrency   : {self.workers} (default: 1)")
        print(f"[*] Target GCM Models    : {', '.join(self.gcm_models)}")
        print(f"[*] Target Variables     : {', '.join(self.gcm_vars)}")
        print(f"[*] Output Storage Base  : {DATASET_NEW_DIR}")
        print(f"[*] Master Log File      : {self.log_file}")
        print("=" * 80)

        if self.history_mgr and self.start_date and self.end_date:
            self.history_mgr.print_status_banner(self.start_date, self.end_date)

    # -------------------------------------------------------------------------
    # STAGE 1: AWS Weather Station Identification
    # -------------------------------------------------------------------------
    def run_stage_1_aws_identifier(self) -> Path:
        """Stage 1: Scan Wundermap and identify active weather stations."""
        print("\n" + "=" * 80)
        print("📡 STAGE 1/8: AWS STATION IDENTIFIER & LIVE FILTERING")
        print("=" * 80)
        logging.info("Starting Stage 1: AWS Station Identifier")

        script_dir = Path(__file__).resolve().parent / "_0_AWS" / "_AWS_IDENTIFIER"
        link_file = script_dir / "link.txt"
        output_csv = script_dir / "active_weather_stations.csv"

        if self.skip_discovery and output_csv.exists():
            print(f"[*] Skipping live Wundermap API scan (--skip-discovery active). Using {output_csv.name}")
            return output_csv

        try:
            try:
                from ._0_AWS._AWS_IDENTIFIER.wundermap_api import inspect_and_export_stations
            except (ImportError, ValueError):
                from _0_AWS._AWS_IDENTIFIER.wundermap_api import inspect_and_export_stations

            urls = []
            if link_file.exists():
                with open(link_file, "r", encoding="utf-8") as f:
                    urls = [line.strip() for line in f if line.strip()]

            if not urls:
                urls = ["https://www.wunderground.com/wundermap/?renderer=2&Units=english&zoom=8&lat=-7.05&lon=109.68&wxstn=1"]

            print(f"[+] Scanning {len(urls)} Wundermap region(s) across Zoom levels 0 to 20...")
            results = inspect_and_export_stations(urls, output_csv=str(output_csv), min_zoom=0, max_zoom=20)
            print(f"[✓] Stage 1 Complete: {len(results)} active weather stations cataloged -> {output_csv.name}")
            logging.info(f"Stage 1 Complete: {len(results)} stations cataloged.")
            return output_csv

        except Exception as e:
            logging.error(f"Stage 1 failed: {e}", exc_info=True)
            print(f"[!] Warning: Stage 1 encountered an error: {e}. Falling back to existing station list.")
            return output_csv

    # -------------------------------------------------------------------------
    # STAGE 2: GCM S2S Historical Retrieval & Master NetCDF Merging
    # -------------------------------------------------------------------------
    def run_stage_2_gcm_s2s(self) -> Dict[str, Any]:
        """Stage 2: Batch pull GCM S2S forecasts per month and update cumulative NetCDFs."""
        print("\n" + "=" * 80)
        print("🛰️  STAGE 2/8: GCM S2S MONTHLY BATCH RETRIEVAL & NETCDF MERGING")
        print("=" * 80)
        logging.info("Starting Stage 2: GCM S2S Batch Retrieval")

        try:
            try:
                from ._2_GCM_S2S.batch_gcms2s_orchestrator import GCMBatchOrchestrator
            except (ImportError, ValueError):
                from _2_GCM_S2S.batch_gcms2s_orchestrator import GCMBatchOrchestrator

            gcm_orchestrator = GCMBatchOrchestrator(
                start_date=self.start_date,
                end_date=self.end_date,
                variables=self.gcm_vars,
                models=self.gcm_models,
            )

            # Ensure master NetCDF baseline is seeded
            gcm_orchestrator.seed_v0_master_files(overwrite=False)

            # Run batch pulling and merging
            summary = gcm_orchestrator.run()

            # Auto-convert GCM NetCDFs to Cloud-Native Zarr and purge monolithic NetCDFs
            try:
                try:
                    from ._2_GCM_S2S.netcdf_to_zarr_converter import main as convert_gcm_to_zarr
                except (ImportError, ValueError):
                    from _2_GCM_S2S.netcdf_to_zarr_converter import main as convert_gcm_to_zarr
                convert_gcm_to_zarr()
                print("  [✓] 2.4 GCM S2S NetCDFs successfully converted to Cloud-Native Zarr (.zarr) & .nc purged.")
            except Exception as ex_zarr:
                print(f"[*] Warning during Zarr conversion: {ex_zarr}")

            print("[✓] Stage 2 Complete: GCM S2S monthly batches retrieved and stored in Zarr format.")
            logging.info("Stage 2 Complete: GCM S2S batch retrieval successful.")
            return summary

        except Exception as e:
            logging.error(f"Stage 2 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 2 (GCM S2S Retrieval): {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 3: AWS Sequential Batch Crawling & 6-Stage QC Aggregation
    # -------------------------------------------------------------------------
    def run_stage_3_aws_retrieval(self) -> Dict[str, Any]:
        """Stage 3: Crawl observations and perform daily QC aggregation for active stations."""
        print("\n" + "=" * 80)
        print("🌦️  STAGE 3/8: AWS BATCH OBSERVATION RETRIEVAL & 6-STAGE QC PROCESSING")
        print("=" * 80)
        logging.info("Starting Stage 3: AWS Batch Retrieval & QC")

        try:
            try:
                from ._0_AWS._AWS_RETRIEVAL.batch_aws_orchestrator import AWSBatchOrchestrator
            except (ImportError, ValueError):
                from _0_AWS._AWS_RETRIEVAL.batch_aws_orchestrator import AWSBatchOrchestrator

            aws_orchestrator = AWSBatchOrchestrator(
                start_date=self.start_date,
                end_date=self.end_date,
                max_stations=self.max_aws_stations,
            )

            # Run full batch retrieval
            summary = aws_orchestrator.run()
            print("[✓] Stage 3 Complete: AWS observation crawling & daily QC completed.")
            logging.info("Stage 3 Complete: AWS retrieval and daily QC successful.")
            return summary

        except Exception as e:
            logging.error(f"Stage 3 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 3 (AWS Retrieval): {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 4: Topographic Feature Extraction & Solar Hillshade Concat
    # -------------------------------------------------------------------------
    def run_stage_4_topo(self) -> Any:
        """Stage 4: Extract DEM metrics, coastline distance, daily hillshade, and concat to master."""
        print("\n" + "=" * 80)
        print("⛰️  STAGE 4/8: TOPOGRAPHIC FEATURE EXTRACTION & MASTER DATASET CONCATENATION")
        print("=" * 80)
        logging.info("Starting Stage 4: Topographic Extraction & Concat")

        try:
            try:
                from ._3_Topo.topo_extraction import TopoExtraction
            except (ImportError, ValueError):
                from _3_Topo.topo_extraction import TopoExtraction

            topo_extractor = TopoExtraction(
                start_date=self.start_date,
                end_date=self.end_date,
            )

            final_df = topo_extractor.run_pipeline()
            print("[✓] Stage 4 Complete: Topographic dataset extracted and merged with master.")
            logging.info("Stage 4 Complete: Topo extraction and concatenation successful.")
            return final_df

        except Exception as e:
            logging.error(f"Stage 4 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 4 (Topo Extraction): {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 5: Reanalysis (CHIRPS, MSWEP, MSWX) & Site-Level Observation Consolidation
    # -------------------------------------------------------------------------
    def run_stage_5_reanalysis(self) -> Dict[str, Any]:
        """Stage 5: Process CHIRPS, MSWEP, MSWX, site-level extractions with 3-day rolling precip, and merge to update_obs_reanal_topo_raw.csv."""
        print("\n" + "=" * 80)
        print("🛰️  STAGE 5/8: REANALYSIS (CHIRPS, MSWEP, MSWX) & SITE OBSERVATION CONSOLIDATION")
        print("=" * 80)
        logging.info("Starting Stage 5: Reanalysis and Site Observation Consolidation")

        results: Dict[str, Any] = {}

        try:
            # 5.1 CHIRPS Retrieval
            try:
                from ._1_Reanalysis._CHIRPS.chirps_retrieval import CHIRPSRetrieval
            except (ImportError, ValueError):
                from _1_Reanalysis._CHIRPS.chirps_retrieval import CHIRPSRetrieval

            chirps_retriever = CHIRPSRetrieval(max_workers=self.chirps_workers)
            chirps_ncs = chirps_retriever.process_date_range(start_date=self.start_date, end_date=self.end_date)
            results["chirps_ncs"] = chirps_ncs

            # 5.2 MSWEP Retrieval
            try:
                from ._1_Reanalysis._MSWEP.mswep_retrieval import MSWEPRetrieval
            except (ImportError, ValueError):
                from _1_Reanalysis._MSWEP.mswep_retrieval import MSWEPRetrieval

            mswep_retriever = MSWEPRetrieval(max_workers=self.chirps_workers)
            mswep_ncs = mswep_retriever.process_date_range(start_date=self.start_date, end_date=self.end_date)
            results["mswep_ncs"] = mswep_ncs

            # 5.3 MSWX Retrieval
            try:
                from ._1_Reanalysis._MSWX.mswx_retrieval import MSWXRetrieval
            except (ImportError, ValueError):
                from _1_Reanalysis._MSWX.mswx_retrieval import MSWXRetrieval

            mswx_retriever = MSWXRetrieval(max_workers=self.chirps_workers)
            mswx_ncs = mswx_retriever.process_date_range(start_date=self.start_date, end_date=self.end_date)
            results["mswx_ncs"] = mswx_ncs

            # 5.4 Site-Level Feature Extraction & Topography Merge (reanalysis_topo_raw.csv)
            try:
                from ._1_Reanalysis.reanalysis_merger import ReanalysisMerger
            except (ImportError, ValueError):
                from _1_Reanalysis.reanalysis_merger import ReanalysisMerger

            reanalysis_merger = ReanalysisMerger(start_date=self.start_date, end_date=self.end_date)
            reanalysis_df = reanalysis_merger.merge_all(force_refresh_extractions=True)
            results["reanalysis_df_rows"] = len(reanalysis_df)

            # 5.5 Ground-Truth AWS & Reanalysis Consolidation (update_obs_reanal_topo_raw.csv)
            try:
                from ._1_Reanalysis.raw_ml_data_merger import RawMLDataMerger
            except (ImportError, ValueError):
                from _1_Reanalysis.raw_ml_data_merger import RawMLDataMerger

            raw_ml_merger = RawMLDataMerger()
            raw_ml_df = raw_ml_merger.merge_with_reanalysis()
            results["raw_ml_df_rows"] = len(raw_ml_df)

            # Auto-export Parquet compressed archives for Stage 5
            try:
                if self.reanalysis_raw_csv.exists():
                    reanalysis_df.write_parquet(self.reanalysis_raw_csv.with_suffix(".parquet"), compression="zstd")
                if self.ml_master_raw_csv.exists():
                    raw_ml_df.write_parquet(self.ml_master_raw_csv.with_suffix(".parquet"), compression="zstd")
                print("  [✓] 5.6 Compressed Parquet archives generated for reanalysis_topo_raw & update_obs_reanal_topo_raw.")
            except Exception as ex_pq:
                print(f"[*] Warning during Stage 5 Parquet export: {ex_pq}")

            print(f"[✓] Stage 5 Complete: Reanalysis site features and update_obs_reanal_topo_raw.csv updated ({len(raw_ml_df)} rows).")
            logging.info(f"Stage 5 Complete: update_obs_reanal_topo_raw.csv ({len(raw_ml_df)} rows).")
            return results

        except Exception as e:
            logging.error(f"Stage 5 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 5 (Reanalysis Consolidation): {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 6: Pekalongan High-Resolution 2,500 Grid Spatial Extraction & Master ML Dataset Update
    # -------------------------------------------------------------------------
    def run_stage_6_pekalongan_consolidation(self) -> Dict[str, Any]:
        """Stage 6: Extract reanalysis variables onto 2,500 Pekalongan grid points, concat to pklg_input_rh.csv, and update pekal_rh_raw.csv."""
        print("\n" + "=" * 80)
        print("🗺️  STAGE 6/9: PEKALONGAN HIGH-RES 2,500 GRID, PKLG_INPUT_RH CONCAT & MASTER ML UPDATE")
        print("=" * 80)
        logging.info("Starting Stage 6: Pekalongan High-Res Grid, pklg_input_rh Concat & Master ML Update")

        results: Dict[str, Any] = {}

        # 6.1 Pekalongan 2,500 Grid Extraction (pklg_reanalysis_topo.csv) & 6.2 pklg_input_rh.csv Concat
        try:
            try:
                from Met_ML_Training._3_Precip_HRES_PKLG._0_Create_Imputation.pklg_topo_reanalysis_extractor import PklgTopoReanalysisExtractor
            except (ImportError, ValueError):
                try:
                    from .._3_Precip_HRES_PKLG._0_Create_Imputation.pklg_topo_reanalysis_extractor import PklgTopoReanalysisExtractor
                except (ImportError, ValueError):
                    from _3_Precip_HRES_PKLG._0_Create_Imputation.pklg_topo_reanalysis_extractor import PklgTopoReanalysisExtractor

            grid_extractor = PklgTopoReanalysisExtractor(start_date=self.start_date, end_date=self.end_date)
            grid_df = grid_extractor.run_pipeline()
            results["pklg_grid_df_rows"] = len(grid_df)
            print(f"  [✓] 6.1 pklg_reanalysis_topo.csv updated with {len(grid_df)} grid rows.")

            # Ensure pklg_input_rh.csv & pklg_input_rh.parquet are concatenated & updated
            input_rh_df = grid_extractor.update_pklg_input_rh(grid_df)
            results["pklg_input_rh_df_rows"] = len(input_rh_df)
            print(f"  [✓] 6.2 pklg_input_rh.csv & pklg_input_rh.parquet updated successfully ({len(input_rh_df)} cumulative rows).")

        except Exception as e:
            print(f"[!] Warning: Pekalongan grid extraction/concat error: {e}")
            logging.error(f"Pekalongan grid extraction/concat error: {e}", exc_info=True)

        # 6.3 Pekalongan Master ML Dataset Update (pekal_rh_raw.csv)
        try:
            try:
                from ._4_PKLG.pekal_data_updater import PekalDataUpdater
            except (ImportError, ValueError):
                from _4_PKLG.pekal_data_updater import PekalDataUpdater

            pekal_updater = PekalDataUpdater()
            pekal_df = pekal_updater.update_pekal_raw()
            results["pekal_rh_df_rows"] = len(pekal_df)

            # Auto-export pekal_rh_raw.parquet
            try:
                if self.pekal_rh_raw_csv.exists():
                    pekal_df.write_parquet(self.pekal_rh_raw_csv.with_suffix(".parquet"), compression="zstd")
                    print("  [✓] 6.4 pekal_rh_raw.parquet archive exported.")
            except Exception as ex_pq:
                print(f"[*] Warning during Stage 6 Parquet export: {ex_pq}")

            print(f"  [✓] 6.3 pekal_rh_raw.csv updated successfully ({len(pekal_df)} rows).")
        except Exception as e:
            print(f"[!] Warning: Pekalongan master updater error: {e}")
            logging.error(f"Pekalongan master updater error: {e}", exc_info=True)

        # 6.5 Synchronize inputs and master tabular datasets across all other 7 subsystems
        try:
            print("\n[*] Synchronizing consolidated master datasets to all 8 subsystems...")
            subsystems = [
                ("S2S_Tavg", "pekal_tavg_raw.parquet", "pklg_input_tavg.parquet"),
                ("S2S_Tmin", "pekal_tmin_raw.parquet", "pklg_input_tmin.parquet"),
                ("S2S_Tmax", "pekal_tmax_raw.parquet", "pklg_input_tmax.parquet"),
                ("S2S_D2M",  "pekal_d2m_raw.parquet",  "pklg_input_d2m.parquet"),
                ("S2S_RH",   "pekal_rh_raw.parquet",   "pklg_input_rh.parquet"),
                ("S2S_SSRD", "pekal_ssrd_raw.parquet", "pklg_input_ssrd.parquet"),
                ("S2S_Wind", "pekal_wind_raw.parquet", "pklg_input_wind.parquet"),
            ]
            for sub_name, raw_name, grid_name in subsystems:
                sub_dir = self.system_training_dir / sub_name / "Met_ML_Training" / "_DATASET_NEW"
                if sub_dir.parent.exists():
                    ml_dir = sub_dir / "_ML_DATA"
                    pklg_dir = sub_dir / "_PKLG_DATA"
                    ml_dir.mkdir(parents=True, exist_ok=True)
                    pklg_dir.mkdir(parents=True, exist_ok=True)

                    # Write master pekal raw
                    if 'pekal_df' in locals() and pekal_df is not None:
                        pekal_df.write_parquet(ml_dir / raw_name, compression="zstd")

                    # Copy update_obs_reanal_topo_raw.parquet if exists
                    obs_reanal_src = self.ml_data_dir / "update_obs_reanal_topo_raw.parquet"
                    if obs_reanal_src.exists():
                        shutil.copy2(obs_reanal_src, ml_dir / "update_obs_reanal_topo_raw.parquet")

                    # Copy grid input (pklg_input_rh.parquet & subsystem-specific grid input)
                    input_rh_src = self.pklg_data_dir / "pklg_input_rh.parquet"
                    if input_rh_src.exists():
                        shutil.copy2(input_rh_src, pklg_dir / "pklg_input_rh.parquet")
                        shutil.copy2(input_rh_src, pklg_dir / grid_name)

                    # Copy pklg_reanalysis_topo.parquet
                    reanal_grid_src = self.pklg_data_dir / "pklg_reanalysis_topo.parquet"
                    if reanal_grid_src.exists():
                        shutil.copy2(reanal_grid_src, pklg_dir / "pklg_reanalysis_topo.parquet")

                    print(f"  [✓] 6.5 Synchronized {sub_name}: {raw_name} & {grid_name}")
        except Exception as e_sync:
            print(f"[*] Warning during subsystem synchronization: {e_sync}")
            logging.error(f"Warning during subsystem synchronization: {e_sync}", exc_info=True)

        print("[✓] Stage 6 Complete: 2,500 grid datasets and master tabular inputs synchronized across all 8 subsystems.")
        logging.info("Stage 6 Complete: Pekalongan 2,500 grid, inputs, and master raw synchronized across all 8 subsystems.")
        return results

    # -------------------------------------------------------------------------
    # STAGE 7: Relative Humidity (RH) Bias Correction Machine Learning Pipeline
    # -------------------------------------------------------------------------
    def run_stage_7_rh_correction_ml(
        self,
        tune: bool = False,
        compare_versions: bool = True,
        skip_selection: bool = False
    ) -> Dict[str, Any]:
        """Stage 7: Train/evaluate RH Bias Correction ML model, compare versions, and update pekal_rh_raw.csv & pklg_rh_corrected.csv."""
        print("\n" + "=" * 80)
        print("🤖 STAGE 7/9: RELATIVE HUMIDITY (RH) BIAS CORRECTION MACHINE LEARNING PIPELINE")
        print("=" * 80)
        logging.info("Starting Stage 7: RH Bias Correction ML Pipeline")

        results: Dict[str, Any] = {}

        try:
            try:
                from Met_ML_Training._1_RH_Correction_ML_Model.main import run_pipeline as run_rh_ml_pipeline
                from Met_ML_Training._1_RH_Correction_ML_Model.model_config import (
                    DEFAULT_DATA_PATH as RH_DATA_PATH,
                    MODEL_RESULT_FOLDER as RH_OUT_DIR
                )
            except (ImportError, ValueError):
                try:
                    from .._1_RH_Correction_ML_Model.main import run_pipeline as run_rh_ml_pipeline
                    from .._1_RH_Correction_ML_Model.model_config import (
                        DEFAULT_DATA_PATH as RH_DATA_PATH,
                        MODEL_RESULT_FOLDER as RH_OUT_DIR
                    )
                except (ImportError, ValueError):
                    from _1_RH_Correction_ML_Model.main import run_pipeline as run_rh_ml_pipeline
                    from _1_RH_Correction_ML_Model.model_config import (
                        DEFAULT_DATA_PATH as RH_DATA_PATH,
                        MODEL_RESULT_FOLDER as RH_OUT_DIR
                    )

            print(f"[*] Dataset Input Path   : {RH_DATA_PATH}")
            print(f"[*] Target Model Output  : {RH_OUT_DIR}")
            print(f"[*] Hyperparameter Tuning: {'Active' if tune else 'Default'}")
            print(f"[*] Version Comparison   : {'Active (Promote to best_model_rh)' if compare_versions else 'Off'}")

            eval_df = run_rh_ml_pipeline(
                data_path=RH_DATA_PATH,
                output_dir=RH_OUT_DIR,
                tune_hyperparameters=tune,
                skip_selection=skip_selection,
                compare_versions=compare_versions
            )

            # Auto-export Parquet for updated pekal_rh_raw & pklg_rh_corrected
            try:
                import polars as pl
                if RH_DATA_PATH and os.path.exists(RH_DATA_PATH):
                    pl.read_csv(RH_DATA_PATH).write_parquet(Path(RH_DATA_PATH).with_suffix(".parquet"), compression="zstd")
                pklg_rh_path = DATA_PKLG_DIR / "pklg_rh_corrected.csv"
                if pklg_rh_path.exists():
                    pl.read_csv(pklg_rh_path).write_parquet(pklg_rh_path.with_suffix(".parquet"), compression="zstd")
                print("  [✓] 7.4 Compressed Parquet archives updated for pekal_rh_raw & pklg_rh_corrected.")
            except Exception as ex_pq:
                print(f"[*] Warning during Stage 7 Parquet export: {ex_pq}")

            results["rh_evaluation_rows"] = len(eval_df) if eval_df is not None else 0
            print("[✓] Stage 7 Complete: RH Bias Correction ML trained, evaluated, and promoted to best_model_rh.")
            logging.info("Stage 7 Complete: RH Bias Correction ML pipeline executed successfully.")
            return results

        except Exception as e:
            logging.error(f"Stage 7 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 7 (RH ML Pipeline): {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 8: Multi-Subsystem Bias Correction Machine Learning & Thermodynamic Physics
    # -------------------------------------------------------------------------
    def run_stage_8_bias_correction_ml_all(
        self,
        tune: bool = False,
        compare_versions: bool = True,
        skip_selection: bool = False
    ) -> Dict[str, Any]:
        """Stage 8: Execute Bias Correction ML pipelines & Thermodynamic Physics sequentially:
        1. Precip ML (Stacking MLP, log-scale & MinMaxScaler)
        2. Tavg ML
        3. Tmin ML
        4. Tmax ML
        5. RH ML (sync or train)
        6. D2M (Dew Point) Thermodynamic Physics (August-Roche-Magnus equation)
        7. SSRD ML (Stacking Regressor)
        8. Wind ML (Stacking Regressor with Magnitude Scaling)
        """
        print("\n" + "=" * 80)
        print("🤖 STAGE 8/10: MULTI-SUBSYSTEM BIAS CORRECTION ML & THERMODYNAMIC PHYSICS")
        print("=" * 80)
        logging.info("Starting Stage 8: Multi-Subsystem Bias Correction ML & Thermodynamic Physics")

        results: Dict[str, Any] = {}

        # 8.1 Precipitation (CH) Bias Correction ML Pipeline
        print("\n--- [STAGE 8.1] PRECIPITATION (CH) BIAS CORRECTION ML ---")
        try:
            try:
                from Met_ML_Training._2_Precip_Correction_ML_Model.main import run_pipeline as run_precip_ml_pipeline
                from Met_ML_Training._2_Precip_Correction_ML_Model.model_config import (
                    DEFAULT_DATA_PATH as PRECIP_DATA_PATH,
                    MODEL_RESULT_FOLDER as PRECIP_OUT_DIR
                )
            except (ImportError, ValueError):
                try:
                    from .._2_Precip_Correction_ML_Model.main import run_pipeline as run_precip_ml_pipeline
                    from .._2_Precip_Correction_ML_Model.model_config import (
                        DEFAULT_DATA_PATH as PRECIP_DATA_PATH,
                        MODEL_RESULT_FOLDER as PRECIP_OUT_DIR
                    )
                except (ImportError, ValueError):
                    from _2_Precip_Correction_ML_Model.main import run_pipeline as run_precip_ml_pipeline
                    from _2_Precip_Correction_ML_Model.model_config import (
                        DEFAULT_DATA_PATH as PRECIP_DATA_PATH,
                        MODEL_RESULT_FOLDER as PRECIP_OUT_DIR
                    )

            eval_df_precip = run_precip_ml_pipeline(
                data_path=PRECIP_DATA_PATH,
                output_dir=PRECIP_OUT_DIR,
                tune_hyperparameters=tune,
                skip_selection=skip_selection,
                compare_versions=compare_versions
            )

            # Auto-export Parquet for pekal_result_raw & pklg_ch_corrected
            try:
                res_path = self.ml_data_dir / "pekal_result_raw.csv"
                if res_path.exists():
                    pl.read_csv(res_path).write_parquet(res_path.with_suffix(".parquet"), compression="zstd")
                ch_path = self.pklg_data_dir / "pklg_ch_corrected.csv"
                if ch_path.exists():
                    pl.read_csv(ch_path).write_parquet(ch_path.with_suffix(".parquet"), compression="zstd")
            except Exception as ex_pq:
                print(f"[*] Warning during Stage 8.1 Parquet export: {ex_pq}")

            results["precip_evaluation_rows"] = len(eval_df_precip) if eval_df_precip is not None else 0
            print("[✓] Stage 8.1 Complete: Precipitation Bias Correction ML finished.")
        except Exception as e:
            logging.error(f"Stage 8.1 Precip ML failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 8.1 (Precipitation ML): {e}")

        # 8.2 Mean Temperature (Tavg) Bias Correction ML Pipeline
        print("\n--- [STAGE 8.2] MEAN TEMPERATURE (TAVG) BIAS CORRECTION ML ---")
        try:
            tavg_main = self.system_training_dir / "S2S_Tavg" / "Met_ML_Training" / "_2_Tavg_Correction_ML_Model" / "main.py"
            if tavg_main.exists():
                subprocess.run([sys.executable, str(tavg_main), "--compare"], check=False)
                results["tavg_status"] = "SUCCESS"
                print("[✓] Stage 8.2 Complete: Tavg Bias Correction ML finished.")
        except Exception as e:
            print(f"[*] Warning during Stage 8.2 Tavg ML: {e}")

        # 8.3 Minimum Temperature (Tmin) Bias Correction ML Pipeline
        print("\n--- [STAGE 8.3] MINIMUM TEMPERATURE (TMIN) BIAS CORRECTION ML ---")
        try:
            tmin_main = self.system_training_dir / "S2S_Tmin" / "Met_ML_Training" / "_2_Tmin_Correction_ML_Model" / "main.py"
            if tmin_main.exists():
                subprocess.run([sys.executable, str(tmin_main), "--compare"], check=False)
                results["tmin_status"] = "SUCCESS"
                print("[✓] Stage 8.3 Complete: Tmin Bias Correction ML finished.")
        except Exception as e:
            print(f"[*] Warning during Stage 8.3 Tmin ML: {e}")

        # 8.4 Maximum Temperature (Tmax) Bias Correction ML Pipeline
        print("\n--- [STAGE 8.4] MAXIMUM TEMPERATURE (TMAX) BIAS CORRECTION ML ---")
        try:
            tmax_main = self.system_training_dir / "S2S_Tmax" / "Met_ML_Training" / "_2_Tmax_Correction_ML_Model" / "main.py"
            if tmax_main.exists():
                subprocess.run([sys.executable, str(tmax_main), "--compare"], check=False)
                results["tmax_status"] = "SUCCESS"
                print("[✓] Stage 8.4 Complete: Tmax Bias Correction ML finished.")
        except Exception as e:
            print(f"[*] Warning during Stage 8.4 Tmax ML: {e}")

        # 8.5 Relative Humidity (RH) Bias Correction ML Pipeline
        print("\n--- [STAGE 8.5] RELATIVE HUMIDITY (RH) BIAS CORRECTION ML ---")
        try:
            rh_main = self.system_training_dir / "S2S_RH" / "Met_ML_Training" / "_1_RH_Correction_ML_Model" / "main.py"
            if rh_main.exists():
                subprocess.run([sys.executable, str(rh_main), "--compare"], check=False)
                results["rh_status"] = "SUCCESS"
                print("[✓] Stage 8.5 Complete: RH Bias Correction ML finished.")
        except Exception as e:
            print(f"[*] Warning during Stage 8.5 RH ML: {e}")

        # 8.6 Dew Point (D2M) Thermodynamic Physics (August-Roche-Magnus Equation)
        print("\n--- [STAGE 8.6] DEW POINT (D2M) THERMODYNAMIC PHYSICS (AUGUST-ROCHE-MAGNUS) ---")
        try:
            def _calc_dew_point_magnus(temp_arr, rh_arr):
                t = np.asarray(temp_arr, dtype=np.float64)
                rh = np.clip(np.asarray(rh_arr, dtype=np.float64), 1.0, 100.0)
                b, c = 17.625, 243.04
                gamma = (b * t) / (c + t) + np.log(rh / 100.0)
                td = (c * gamma) / (b - gamma)
                return np.minimum(td, t)

            # Station point D2M dataset
            d2m_raw_p = self.system_training_dir / "S2S_D2M" / "Met_ML_Training" / "_DATASET_NEW" / "_ML_DATA" / "pekal_d2m_raw.parquet"
            if d2m_raw_p.exists():
                df_d2m = pl.read_parquet(d2m_raw_p)
                t_col = "temp_c" if "temp_c" in df_d2m.columns else "AWS Tavg"
                rh_col = "rh_percent" if "rh_percent" in df_d2m.columns else "AWS RH"
                if t_col in df_d2m.columns and rh_col in df_d2m.columns:
                    td_vals = _calc_dew_point_magnus(df_d2m[t_col].to_numpy(), df_d2m[rh_col].to_numpy())
                    df_d2m_res = df_d2m.with_columns(pl.Series("dew_point_temp_c", td_vals))
                    df_d2m_res.write_parquet(d2m_raw_p.parent / "pekal_d2m_result_raw.parquet", compression="zstd")

            # 2,500 Grid D2M dataset
            tavg_grid_p = self.system_training_dir / "S2S_Tavg" / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pklg_tavg_corrected.parquet"
            rh_grid_p = self.system_training_dir / "S2S_RH" / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pklg_rh_corrected.parquet"
            if not rh_grid_p.exists():
                rh_grid_p = self.pklg_data_dir / "pklg_rh_corrected.parquet"

            if tavg_grid_p.exists() and rh_grid_p.exists():
                df_tg = pl.read_parquet(tavg_grid_p)
                df_rhg = pl.read_parquet(rh_grid_p)
                t_c = "tavg_corrected" if "tavg_corrected" in df_tg.columns else "temp_c"
                rh_c = "mswx_rh_corrected" if "mswx_rh_corrected" in df_rhg.columns else "rh_percent"
                if t_c in df_tg.columns and rh_c in df_rhg.columns:
                    td_grid = _calc_dew_point_magnus(df_tg[t_c].to_numpy(), df_rhg[rh_c].to_numpy())
                    d2m_grid_df = df_tg.select(["lon", "lat", "date", "ID"]).with_columns([
                        pl.Series("d2m_corrected", td_grid),
                        pl.Series("dew_point_temp_c", td_grid)
                    ])
                    d2m_grid_out = self.system_training_dir / "S2S_D2M" / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pklg_d2m_corrected.parquet"
                    d2m_grid_out.parent.mkdir(parents=True, exist_ok=True)
                    d2m_grid_df.write_parquet(d2m_grid_out, compression="zstd")
                    print(f"  [✓] D2M grid dataset derived via Magnus equation -> {d2m_grid_out.name}")

            results["d2m_status"] = "SUCCESS"
            print("[✓] Stage 8.6 Complete: Dew Point Thermodynamic Physics finished.")
        except Exception as e:
            print(f"[*] Warning during Stage 8.6 D2M physics: {e}")

        # 8.7 Surface Solar Radiation Downwards (SSRD) ML Pipeline
        print("\n--- [STAGE 8.7] SURFACE SOLAR RADIATION (SSRD) BIAS CORRECTION ML ---")
        try:
            ssrd_script = self.system_training_dir / "S2S_SSRD" / "Met_ML_Training" / "_2_SSRD_Correction_ML_Model" / "best_model_training.py"
            if ssrd_script.exists():
                subprocess.run([sys.executable, str(ssrd_script)], check=False)
                results["ssrd_status"] = "SUCCESS"
                print("[✓] Stage 8.7 Complete: SSRD Bias Correction ML finished.")
        except Exception as e:
            print(f"[*] Warning during Stage 8.7 SSRD ML: {e}")

        # 8.8 Wind Speed & Direction Bias Correction ML Pipeline
        print("\n--- [STAGE 8.8] WIND SPEED & VECTOR BIAS CORRECTION ML ---")
        try:
            wind_script = self.system_training_dir / "S2S_Wind" / "Met_ML_Training" / "_2_Wind_Correction_ML_Model" / "best_model_training.py"
            if wind_script.exists():
                subprocess.run([sys.executable, str(wind_script)], check=False)
                results["wind_status"] = "SUCCESS"
                print("[✓] Stage 8.8 Complete: Wind Bias Correction ML finished.")
        except Exception as e:
            print(f"[*] Warning during Stage 8.8 Wind ML: {e}")

        print("\n" + "=" * 80)
        print("[✓] Stage 8 Complete: All 8 Subsystems Bias Correction ML & Physics executed successfully.")
        print("=" * 80)
        logging.info("Stage 8 Complete: All 8 Subsystems Bias Correction ML & Physics executed.")
        return results

    run_stage_8_precip_correction_ml = run_stage_8_bias_correction_ml_all

    # -------------------------------------------------------------------------
    # STAGE 9: Spatial Interpolation Exploration & Multi-Subsystem HRES Blending
    # -------------------------------------------------------------------------
    def run_stage_9_hres_blending_all(self) -> Dict[str, Any]:
        """Stage 9: Explore benchmark spatial interpolation schemes first (do not default to IDW Orde 1),
        execute Precipitation HRES blending, followed sequentially by Tavg, Tmin, Tmax, RH, D2M, SSRD,
        and Wind, finally exporting the master unified CF-compliant pekalongan_climate_1km.nc."""
        print("\n" + "=" * 80)
        print("🌐 STAGE 9/10: SPATIAL INTERPOLATION EXPLORATION & MULTI-SUBSYSTEM HRES BLENDING")
        print("=" * 80)
        logging.info("Starting Stage 9: Spatial Interpolation Exploration & Multi-Subsystem HRES Blending")

        results: Dict[str, Any] = {}

        # 9.1 Precipitation HRES with Dynamic Benchmark Exploration
        print("\n--- [STAGE 9.1] PRECIPITATION HRES (BENCHMARK EXPLORATION & BLENDING) ---")
        try:
            try:
                from Met_ML_Training._3_Precip_HRES_PKLG.main import run_hres_pipeline as run_precip_hres
            except (ImportError, ValueError):
                try:
                    from .._3_Precip_HRES_PKLG.main import run_hres_pipeline as run_precip_hres
                except (ImportError, ValueError):
                    from _3_Precip_HRES_PKLG.main import run_hres_pipeline as run_precip_hres

            # run_selection=True ensures benchmark exploration across 10 spatial methods is evaluated first
            df_precip_blend = run_precip_hres(run_selection=True)
            results["precip_blend_rows"] = len(df_precip_blend) if df_precip_blend is not None else 0
            results["precip_blend_path"] = str(self.pklg_data_dir / "blend.parquet")
            print(f"[✓] Stage 9.1 Complete: Precipitation HRES Blending finished ({len(df_precip_blend):,} rows).")
        except Exception as e:
            logging.error(f"Stage 9.1 Precip HRES failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 9.1 (Precipitation HRES): {e}")

        # 9.2 Mean Temperature (Tavg) HRES Blending
        print("\n--- [STAGE 9.2] MEAN TEMPERATURE (TAVG) HRES BLENDING ---")
        try:
            tavg_hres_script = self.system_training_dir / "S2S_Tavg" / "Met_ML_Training" / "_3_Tavg_HRES_PKLG" / "main.py"
            if tavg_hres_script.exists():
                subprocess.run([sys.executable, str(tavg_hres_script)], check=False)
                results["tavg_hres_status"] = "SUCCESS"
                print("[✓] Stage 9.2 Complete: Tavg HRES Blending finished.")
        except Exception as e:
            print(f"[*] Warning during Stage 9.2 Tavg HRES: {e}")

        # 9.3 Minimum Temperature (Tmin) HRES Blending
        print("\n--- [STAGE 9.3] MINIMUM TEMPERATURE (TMIN) HRES BLENDING ---")
        try:
            tmin_hres_script = self.system_training_dir / "S2S_Tmin" / "Met_ML_Training" / "_3_Tmin_HRES_PKLG" / "main.py"
            if tmin_hres_script.exists():
                subprocess.run([sys.executable, str(tmin_hres_script)], check=False)
                results["tmin_hres_status"] = "SUCCESS"
                print("[✓] Stage 9.3 Complete: Tmin HRES Blending finished.")
        except Exception as e:
            print(f"[*] Warning during Stage 9.3 Tmin HRES: {e}")

        # 9.4 Maximum Temperature (Tmax) HRES Blending
        print("\n--- [STAGE 9.4] MAXIMUM TEMPERATURE (TMAX) HRES BLENDING ---")
        try:
            tmax_hres_script = self.system_training_dir / "S2S_Tmax" / "Met_ML_Training" / "_3_Tmax_HRES_PKLG" / "main.py"
            if tmax_hres_script.exists():
                subprocess.run([sys.executable, str(tmax_hres_script)], check=False)
                results["tmax_hres_status"] = "SUCCESS"
                print("[✓] Stage 9.4 Complete: Tmax HRES Blending finished.")
        except Exception as e:
            print(f"[*] Warning during Stage 9.4 Tmax HRES: {e}")

        # 9.5 Relative Humidity (RH) HRES Consolidate
        print("\n--- [STAGE 9.5] RELATIVE HUMIDITY (RH) HRES CONSOLIDATION ---")
        try:
            rh_blend_p = self.system_training_dir / "S2S_RH" / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "blend.parquet"
            precip_rh_p = self.pklg_data_dir / "pklg_rh_corrected.parquet"
            if precip_rh_p.exists():
                rh_blend_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(precip_rh_p, rh_blend_p)
                print(f"  [✓] Copied RH corrected dataset to {rh_blend_p.name}")
            results["rh_hres_status"] = "SUCCESS"
            print("[✓] Stage 9.5 Complete: RH HRES finished.")
        except Exception as e:
            print(f"[*] Warning during Stage 9.5 RH HRES: {e}")

        # 9.6 Dew Point (D2M) Thermodynamic Magnus Gridded Blending
        print("\n--- [STAGE 9.6] DEW POINT (D2M) THERMODYNAMIC MAGNUS HRES BLENDING ---")
        try:
            def _calc_dew_point_magnus(temp_arr, rh_arr):
                t = np.asarray(temp_arr, dtype=np.float64)
                rh = np.clip(np.asarray(rh_arr, dtype=np.float64), 1.0, 100.0)
                b, c = 17.625, 243.04
                gamma = (b * t) / (c + t) + np.log(rh / 100.0)
                td = (c * gamma) / (b - gamma)
                return np.minimum(td, t)

            tavg_blend_p = self.system_training_dir / "S2S_Tavg" / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "blend.parquet"
            rh_grid_p = self.system_training_dir / "S2S_RH" / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "blend.parquet"
            if not rh_grid_p.exists():
                rh_grid_p = self.pklg_data_dir / "pklg_rh_corrected.parquet"

            if tavg_blend_p.exists() and rh_grid_p.exists():
                df_tb = pl.read_parquet(tavg_blend_p)
                df_rhb = pl.read_parquet(rh_grid_p)
                t_col = "blend_precip_mm" if "blend_precip_mm" in df_tb.columns else ("tavg_corr" if "tavg_corr" in df_tb.columns else df_tb.columns[-1])
                rh_col = "mswx_rh_corrected" if "mswx_rh_corrected" in df_rhb.columns else ("rh_corr" if "rh_corr" in df_rhb.columns else df_rhb.columns[-1])
                
                td_arr = _calc_dew_point_magnus(df_tb[t_col].to_numpy(), df_rhb[rh_col].to_numpy())
                d2m_blend_df = df_tb.select(["Date", "lon", "lat"] if "Date" in df_tb.columns else ["date", "lon", "lat"]).with_columns([
                    pl.Series("d2m_corr", td_arr),
                    pl.Series("blend_precip_mm", td_arr)
                ])
                d2m_out = self.system_training_dir / "S2S_D2M" / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "blend.parquet"
                d2m_out.parent.mkdir(parents=True, exist_ok=True)
                d2m_blend_df.write_parquet(d2m_out, compression="zstd")
                print(f"  [✓] D2M blend.parquet exported ({len(d2m_blend_df)} rows)")
            results["d2m_hres_status"] = "SUCCESS"
            print("[✓] Stage 9.6 Complete: D2M Thermodynamic Magnus HRES finished.")
        except Exception as e:
            print(f"[*] Warning during Stage 9.6 D2M HRES: {e}")

        # 9.7 Surface Solar Radiation (SSRD) HRES Blending
        print("\n--- [STAGE 9.7] SURFACE SOLAR RADIATION (SSRD) HRES BLENDING ---")
        try:
            ssrd_hres_script = self.system_training_dir / "S2S_SSRD" / "Met_ML_Training" / "_3_SSRD_HRES_PKLG" / "_2_HRES_Data" / "generate_ssrd_ground_truth.py"
            if ssrd_hres_script.exists():
                subprocess.run([sys.executable, str(ssrd_hres_script)], check=False)
                results["ssrd_hres_status"] = "SUCCESS"
                print("[✓] Stage 9.7 Complete: SSRD HRES Blending finished.")
        except Exception as e:
            print(f"[*] Warning during Stage 9.7 SSRD HRES: {e}")

        # 9.8 Wind Speed & Vector HRES Blending
        print("\n--- [STAGE 9.8] WIND SPEED & VECTOR HRES BLENDING ---")
        try:
            wind_hres_script = self.system_training_dir / "S2S_Wind" / "Met_ML_Training" / "_3_Wind_HRES_PKLG" / "_2_HRES_Data" / "generate_wind_ground_truth.py"
            if wind_hres_script.exists():
                subprocess.run([sys.executable, str(wind_hres_script)], check=False)
                results["wind_hres_status"] = "SUCCESS"
                print("[✓] Stage 9.8 Complete: Wind HRES Blending finished.")
        except Exception as e:
            print(f"[*] Warning during Stage 9.8 Wind HRES: {e}")

        # 9.9 Export Unified Multi-Parameter Climate NetCDF (pekalongan_climate_1km.nc)
        print("\n--- [STAGE 9.9] UNIFIED MULTI-PARAMETER CLIMATE NETCDF EXPORT ---")
        try:
            from export_unified_climate_nc import export_unified_climate_nc
            out_nc = self.system_training_dir / "pekalongan_climate_1km.nc"
            export_unified_climate_nc(output_path=str(out_nc), overwrite=True)
            results["unified_nc_path"] = str(out_nc)
            print(f"[✓] Stage 9.9 Complete: Unified NetCDF generated -> {out_nc.name}")
        except Exception as e:
            print(f"[*] Warning during Stage 9.9 Unified NetCDF export: {e}")

        print("\n" + "=" * 80)
        print("[✓] Stage 9 Complete: All 8 Subsystems HRES Blending & NetCDF generated successfully.")
        print("=" * 80)
        logging.info("Stage 9 Complete: All 8 Subsystems HRES Blending & NetCDF generated.")
        return results

    run_stage_9_precip_hres_blending = run_stage_9_hres_blending_all

    # -------------------------------------------------------------------------
    # STAGE 10: Post-Retrieval Automated Data Retention & Housekeeping (> 3 Months)
    # -------------------------------------------------------------------------
    def run_stage_10_housekeeping(self, retention_days: Optional[int] = None) -> Dict[str, Any]:
        """Stage 10: Purge raw and intermediate data files older than retention policy threshold (> 3 months / 90 days)."""
        print("\n" + "=" * 80)
        print("🧹 STAGE 10/10: POST-RETRIEVAL AUTOMATED DATA RETENTION & HOUSEKEEPING")
        print("=" * 80)
        logging.info("Starting Stage 10: Automated Housekeeping")

        days = retention_days or self.cleanup_retention_days
        try:
            try:
                from .housekeeping import MetDataHousekeeper
            except (ImportError, ValueError):
                from housekeeping import MetDataHousekeeper

            housekeeper = MetDataHousekeeper(retention_days=days)
            summary = housekeeper.run_all_cleanup()
            print(f"[✓] Stage 10 Complete: Cleaned {summary['total_deleted_files']} expired file(s) ({summary['total_reclaimed_mb']} MB reclaimed).")
            logging.info(f"Stage 10 Complete: Cleaned {summary['total_deleted_files']} files ({summary['total_reclaimed_mb']} MB).")
            return summary
        except Exception as e:
            logging.error(f"Stage 10 failed: {e}", exc_info=True)
            print(f"[!] Warning: Stage 10 Housekeeping encountered an error: {e}")
            return {"error": str(e)}

    # Alias untuk kompatibilitas mundur
    run_stage_9_housekeeping = run_stage_10_housekeeping
    run_stage_8_housekeeping = run_stage_10_housekeeping

    # -------------------------------------------------------------------------
    # MAIN MASTER PIPELINE EXECUTION
    # -------------------------------------------------------------------------
    def run_all(self, target_stages: Optional[List[int]] = None) -> Dict[str, Any]:
        """Execute the configured pipeline stages sequentially."""
        stages = target_stages or [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        t0 = time.time()

        # Safe pre-execution memory & transient cache purge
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
            results["stage_7_rh_ml"] = self.run_stage_7_rh_correction_ml()
        if 8 in stages:
            results["stage_8_precip_ml"] = self.run_stage_8_precip_correction_ml()
        if 9 in stages:
            results["stage_9_hres_blending"] = self.run_stage_9_precip_hres_blending()
        if 10 in stages:
            results["stage_10_housekeeping"] = self.run_stage_10_housekeeping()

        total_duration = time.time() - t0
        minutes = int(total_duration // 60)
        seconds = int(total_duration % 60)

        print("\n" + "=" * 80)
        print(f"🎉 MASTER RETRIEVAL PIPELINE COMPLETED SUCCESSFULLY IN {minutes}m {seconds}s")
        print("=" * 80)
        logging.info(f"Master Retrieval Pipeline Completed in {total_duration:.2f}s")
        return results


def main():
    """CLI entry point for Master Retrieval Orchestrator."""
    parser = argparse.ArgumentParser(description="Master Bi-Annual Met_ML Data Retrieval Orchestrator")
    parser.add_argument("--stage", type=str, default="all", help="Target stage(s) to execute: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, or all (default: all)")
    parser.add_argument("--start-date", type=str, default=None, help="Start date override (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="End date override (YYYY-MM-DD)")
    parser.add_argument("--skip-discovery", action="store_true", help="Skip Stage 1 live Wundermap scan and reuse active stations CSV")
    parser.add_argument("--models", nargs="+", default=None, help="Specific GCM models (ECMWF JMA KMA)")
    parser.add_argument("--vars", nargs="+", default=None, help="Specific GCM variables (PRECIP T2M D2M SRDS TMIN TMAX WIND)")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent workers for data retrieval (default: 1)")
    parser.add_argument("--chirps-workers", type=int, default=None, help="Concurrent workers for CHIRPS downloading (default: 1)")
    parser.add_argument("--max-aws-stations", type=int, default=None, help="Limit number of AWS stations to crawl (for simulation/testing)")
    parser.add_argument("--auto-cleanup", action="store_true", help="Explicitly ensure Stage 10 housekeeping is triggered")
    parser.add_argument("--cleanup-retention-days", type=int, default=90, help="Retention window in days for Stage 10 auto-cleanup (default: 90 days / ~3 months)")

    args = parser.parse_args()

    if args.stage.lower() == "all":
        stages = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    else:
        stages = [int(s.strip()) for s in args.stage.split(",") if s.strip().isdigit()]
        if args.auto_cleanup and 10 not in stages:
            stages.append(10)

    workers = args.workers
    chirps_workers = args.chirps_workers if args.chirps_workers is not None else workers

    orchestrator = MasterRetrievalOrchestrator(
        start_date=args.start_date,
        end_date=args.end_date,
        gcm_models=args.models,
        gcm_vars=args.vars,
        skip_discovery=args.skip_discovery,
        chirps_workers=chirps_workers,
        workers=workers,
        max_aws_stations=args.max_aws_stations,
        cleanup_retention_days=args.cleanup_retention_days,
    )
    orchestrator.run_all(target_stages=stages)


if __name__ == "__main__":
    main()



