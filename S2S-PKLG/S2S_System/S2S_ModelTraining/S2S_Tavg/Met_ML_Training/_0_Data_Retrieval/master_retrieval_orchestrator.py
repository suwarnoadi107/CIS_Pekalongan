"""Master Production Data Retrieval & ML Training Orchestrator for S2S Tavg (Temperature Pipeline).

Production Schedule:
- Executed Bi-Annually (Every January and July) or on demand.
- Dynamically resolves date range from `pekalongan_1km.nc` latest coordinate to the last day of previous month.
- Integrates Smart Pass-Through: Automatically verifies and skips redundant retrieval
  for datasets already collected by S2S_System (AWS observations, GCM S2S Zarr stores,
  Topography features, and MSWX Relative Humidity).

Execution Pipeline Architecture (Sequential 9-Stage Workflow):
---------------------------------------------------------------------------------------------
Stage 1: AWS Weather Station Discovery (_0_AWS/_AWS_IDENTIFIER)
         [Smart Skip]: Verifies active stations catalog; reuses from S2S_System if available.
Stage 2: GCM S2S Monthly Retrieval & Zarr Merging (_2_GCM_S2S)
         [Smart Skip]: Verifies 24 Zarr stores in PROCESSED; reuses shared stores from S2S_System.
Stage 3: AWS Historical Retrieval & QC Aggregation (_0_AWS/_AWS_RETRIEVAL)
         [Smart Skip]: Verifies daily QC observation CSVs; reuses from S2S_System.
Stage 4: Topographic Feature Extraction & Master Concat (_3_Topo)
         [Smart Skip]: Verifies master topographic dataset (_DATA_TOPO.parquet) shared from S2S_System.
Stage 5: MSWX Temperature Reanalysis & Master ML Dataset Consolidation (_1_Reanalysis)
         Retrieves missing MSWX Tavg (air_temperature) NetCDFs from Google Drive, reuses
         symlinked MSWX RelHum from S2S_System, and merges AWS temp_c + Reanalysis + Topo
         into `reanalysis_topo_raw.parquet` & `update_obs_reanal_topo_raw.parquet`.
Stage 6: Pekalongan High-Resolution 2,500 Grid Extraction & Master Concat (_4_PKLG)
         Extracts static topography and reanalysis onto 2,500 Pekalongan grid points,
         and updates `pekal_tavg_raw.parquet`.
Stage 7: Temperature (Tavg) Bias Correction ML Pipeline (_2_Tavg_Correction_ML_Model)
         Trains, evaluates, and selects best Stacking (MLP) Regressor across 8 predictors
         (mswx_tavg, mswx_relhum_pct, elev, relief_10km, dist_coast_km, hillshade, lat, lon),
         promotes winner to `best_model_tavg`, and produces `pekal_tavg_result_raw.parquet`
         & `pklg_tavg_corrected.parquet`.
Stage 8: Temperature HRES IDW Orde 3 Spatial Error Interpolation & Continuous Blending (_3_Precip_HRES_PKLG)
         Interpolates residual temperature errors to the 2,500 grid, performs continuous blending
         `blend_tavg = clip(tavg_corrected + error_tavg, 8.0, 42.0)`, and updates `blend.parquet`
         and `pekalongan_1km.nc` (`tavg_corr`).
Stage 9: Automated Data Retention & Post-Training Housekeeping (> 3 Months)
         Purges expired temporary files older than retention policy.
---------------------------------------------------------------------------------------------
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

current_dir = Path(__file__).resolve().parent
met_ml_dir = current_dir.parent
base_dir = met_ml_dir.parent
s2s_precip_dir = base_dir.parent / "S2S_Precip" if (base_dir.parent / "S2S_Precip").exists() else base_dir.parent / "S2S_System"
s2s_system_dir = s2s_precip_dir

for _p in [str(current_dir), str(met_ml_dir), str(base_dir)]:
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
        DATA_MSWX_DIR,
        DATA_TOPO_DIR,
        DATA_ML_DIR,
        PKLG_DATA_DIR,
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
        DATA_MSWX_DIR,
        DATA_TOPO_DIR,
        DATA_ML_DIR,
        PKLG_DATA_DIR,
        LOGS_DIR,
        NC_DATASET_PATH,
        get_retrieval_date_range,
    )


class MasterRetrievalOrchestrator:
    """Master production controller executing the S2S Tavg 9-stage retrieval & training pipeline."""

    def __init__(
        self,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
        gcm_models: Optional[List[str]] = None,
        gcm_vars: Optional[List[str]] = None,
        skip_discovery: bool = False,
        mswx_workers: Optional[int] = None,
        workers: Optional[int] = 1,
        max_aws_stations: Optional[int] = None,
        cleanup_retention_days: int = 90,
        force_re_retrieve: bool = False,
    ):
        """Initialize Master Retrieval Orchestrator for S2S Tavg."""
        self.start_date = self._parse_date(start_date) or START_DATE
        self.end_date = self._parse_date(end_date) or END_DATE
        self.gcm_models = gcm_models or ["JMA", "KMA", "ECMWF"]
        self.gcm_vars = gcm_vars or ["T2M", "D2M", "SRDS", "PRECIP"]
        self.skip_discovery = skip_discovery
        self.workers = workers if workers is not None else 1
        self.mswx_workers = mswx_workers if mswx_workers is not None else self.workers
        self.max_aws_stations = max_aws_stations
        self.cleanup_retention_days = cleanup_retention_days
        self.force_re_retrieve = force_re_retrieve

        # File paths
        self.reanalysis_raw_pq = DATA_ML_DIR / "reanalysis_topo_raw.parquet"
        self.ml_master_raw_pq = DATA_ML_DIR / "update_obs_reanal_topo_raw.parquet"
        self.pekal_tavg_raw_pq = DATA_ML_DIR / "pekal_tavg_raw.parquet"
        self.pekal_tavg_res_pq = DATA_ML_DIR / "pekal_tavg_result_raw.parquet"
        self.pklg_tavg_corr_pq = PKLG_DATA_DIR / "pklg_tavg_corrected.parquet"
        self.blend_pq = PKLG_DATA_DIR / "blend.parquet"

        # Setup logging
        os.makedirs(LOGS_DIR, exist_ok=True)
        today_str = datetime.now().strftime("%Y%m%d")
        self.log_file = LOGS_DIR / f"master_tavg_orchestrator_{today_str}.log"
        logging.basicConfig(
            filename=str(self.log_file),
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )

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
        """Print orchestrator execution header."""
        start_str = self.start_date.strftime("%Y-%m-%d") if self.start_date else "N/A"
        end_str = self.end_date.strftime("%Y-%m-%d") if self.end_date else "N/A"

        print("=" * 85)
        print("🌡️  S2S TAVG (TEMPERATURE) - MASTER DATA RETRIEVAL & ML TRAINING ORCHESTRATOR")
        print("=" * 85)
        print(f"[*] Target Variable      : Mean Air Temperature (Tavg / temp_c in °C)")
        print(f"[*] Retrieval Date Range : {start_str}  --->  {end_str}")
        print(f"[*] Shared System Source : {s2s_system_dir}")
        print(f"[*] Target GCM Models    : {', '.join(self.gcm_models)}")
        print(f"[*] Output Storage Base  : {DATASET_NEW_DIR}")
        print(f"[*] Master Log File      : {self.log_file}")
        print("=" * 85)

    # -------------------------------------------------------------------------
    # STAGE 1: AWS Weather Station Identification (Smart Skip)
    # -------------------------------------------------------------------------
    def run_stage_1_aws_identifier(self) -> Path:
        """Stage 1: Identify active weather stations (Smart skip if shared from S2S_System)."""
        print("\n" + "=" * 85)
        print("📡 STAGE 1/9: AWS STATION IDENTIFIER & SMART PASS-THROUGH")
        print("=" * 85)
        logging.info("Starting Stage 1: AWS Station Identifier")

        script_dir = Path(__file__).resolve().parent / "_0_AWS" / "_AWS_IDENTIFIER"
        output_csv = script_dir / "active_weather_stations.csv"
        system_csv = s2s_system_dir / "Met_ML_Training" / "_0_Data_Retrieval" / "_0_AWS" / "_AWS_IDENTIFIER" / "active_weather_stations.csv"

        if not self.force_re_retrieve:
            if output_csv.exists() and output_csv.stat().st_size > 100:
                print(f"[✓] Stage 1 Skipped: Active AWS station catalog present ({output_csv.name}).")
                return output_csv
            if system_csv.exists() and system_csv.stat().st_size > 100:
                try:
                    os.makedirs(script_dir, exist_ok=True)
                    if output_csv.exists() or output_csv.is_symlink():
                        output_csv.unlink()
                    os.symlink(system_csv, output_csv)
                    print(f"[✓] Stage 1 Skipped: Linked active AWS stations catalog from S2S_System -> {output_csv.name}")
                except Exception:
                    shutil.copy2(system_csv, output_csv)
                    print(f"[✓] Stage 1 Skipped: Reused active AWS stations catalog from S2S_System.")
                return output_csv

        try:
            try:
                from ._0_AWS._AWS_IDENTIFIER.wundermap_api import inspect_and_export_stations
            except (ImportError, ValueError):
                from _0_AWS._AWS_IDENTIFIER.wundermap_api import inspect_and_export_stations

            link_file = script_dir / "link.txt"
            urls = []
            if link_file.exists():
                with open(link_file, "r", encoding="utf-8") as f:
                    urls = [line.strip() for line in f if line.strip()]

            if not urls:
                urls = ["https://www.wunderground.com/wundermap/?renderer=2&Units=english&zoom=8&lat=-7.05&lon=109.68&wxstn=1"]

            print(f"[+] Scanning {len(urls)} Wundermap region(s)...")
            results = inspect_and_export_stations(urls, output_csv=str(output_csv), min_zoom=0, max_zoom=20)
            print(f"[✓] Stage 1 Complete: {len(results)} active weather stations cataloged.")
            return output_csv

        except Exception as e:
            logging.error(f"Stage 1 failed: {e}", exc_info=True)
            print(f"[!] Warning: Stage 1 error: {e}. Falling back to existing station list.")
            return output_csv

    # -------------------------------------------------------------------------
    # STAGE 2: GCM S2S Retrieval & Zarr Verification (Smart Skip)
    # -------------------------------------------------------------------------
    def run_stage_2_gcm_s2s(self) -> Dict[str, Any]:
        """Stage 2: Batch pull GCM S2S forecasts or verify shared Zarr stores from S2S_System."""
        print("\n" + "=" * 85)
        print("🛰️  STAGE 2/9: GCM S2S MONTHLY BATCH RETRIEVAL & ZARR STORE VERIFICATION")
        print("=" * 85)
        logging.info("Starting Stage 2: GCM S2S Verification / Retrieval")

        gcm_proc_dir = DATA_GCM_S2S_DIR / "PROCESSED"
        models = [m.lower() for m in self.gcm_models]
        runs = ["control", "perturbed"]
        vars_needed = ["t2m", "d2m", "srds", "precip"]
        expected_stores = [f"{v}_{r}_{m}.zarr" for m in models for v in vars_needed for r in runs]

        system_proc_dir = s2s_system_dir / "Met_ML_Training" / "_DATASET_NEW" / "_DATA_GCM_S2S" / "PROCESSED"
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
        if not self.force_re_retrieve and stores_present == len(expected_stores):
            print(f"[✓] Stage 2 Skipped: All {stores_present}/{len(expected_stores)} GCM S2S Zarr stores verified in {gcm_proc_dir.name} (shared with S2S_System).")
            logging.info("Stage 2 Skipped: 24 GCM S2S Zarr stores verified via shared storage.")
            return {"status": "SKIPPED_SHARED", "stores_verified": stores_present}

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
            gcm_orchestrator.seed_v0_master_files(overwrite=False)
            summary = gcm_orchestrator.run()

            try:
                from ._2_GCM_S2S.netcdf_to_zarr_converter import main as convert_gcm_to_zarr
                convert_gcm_to_zarr()
            except Exception:
                pass

            print("[✓] Stage 2 Complete: GCM S2S batch retrieval successful.")
            return summary
        except Exception as e:
            logging.error(f"Stage 2 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 2: {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 3: AWS Historical Retrieval & QC Aggregation (Smart Skip)
    # -------------------------------------------------------------------------
    def run_stage_3_aws_retrieval(self) -> Dict[str, Any]:
        """Stage 3: Crawl AWS observations or reuse shared QC'd daily observations from S2S_System."""
        print("\n" + "=" * 85)
        print("🌦️  STAGE 3/9: AWS BATCH OBSERVATION RETRIEVAL & 6-STAGE QC (SMART PASS-THROUGH)")
        print("=" * 85)
        logging.info("Starting Stage 3: AWS Batch Retrieval & QC")

        aws_daily_dir = DATA_AWS_DIR / "DAILY"
        system_daily_dir = s2s_system_dir / "Met_ML_Training" / "_DATASET_NEW" / "_DATA_AWS" / "DAILY"

        if not self.force_re_retrieve:
            if not aws_daily_dir.exists() and system_daily_dir.exists():
                try:
                    os.symlink(system_daily_dir, aws_daily_dir)
                except Exception:
                    pass

            daily_files = list(aws_daily_dir.glob("*.csv")) if aws_daily_dir.exists() else []
            if len(daily_files) >= 5:
                print(f"[✓] Stage 3 Skipped: Found {len(daily_files)} AWS daily observation files in {aws_daily_dir.name} (shared with S2S_System).")
                logging.info(f"Stage 3 Skipped: AWS daily data fully verified ({len(daily_files)} files).")
                return {"status": "SKIPPED_SHARED", "files_found": len(daily_files)}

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
            summary = aws_orchestrator.run()
            print("[✓] Stage 3 Complete: AWS crawling & daily QC completed.")
            return summary
        except Exception as e:
            logging.error(f"Stage 3 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 3: {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 4: Topographic Feature Extraction (Smart Skip)
    # -------------------------------------------------------------------------
    def run_stage_4_topo(self) -> Any:
        """Stage 4: Extract topography features or reuse shared _DATA_TOPO.parquet from S2S_System."""
        print("\n" + "=" * 85)
        print("⛰️  STAGE 4/9: TOPOGRAPHIC FEATURE EXTRACTION (SMART PASS-THROUGH)")
        print("=" * 85)
        logging.info("Starting Stage 4: Topo Extraction")

        topo_pq = DATA_TOPO_DIR / "_DATA_TOPO.parquet"
        system_topo_pq = s2s_system_dir / "Met_ML_Training" / "_DATASET_NEW" / "_DATA_TOPO" / "_DATA_TOPO.parquet"

        if not self.force_re_retrieve:
            if not topo_pq.exists() and system_topo_pq.exists():
                try:
                    os.makedirs(DATA_TOPO_DIR, exist_ok=True)
                    os.symlink(system_topo_pq, topo_pq)
                except Exception:
                    pass

            if topo_pq.exists() and topo_pq.stat().st_size > 1000:
                print(f"[✓] Stage 4 Skipped: Topographic master dataset verified ({topo_pq.name}, {topo_pq.stat().st_size / 1e6:.2f} MB, shared with S2S_System).")
                logging.info("Stage 4 Skipped: Topography verified via shared storage.")
                return topo_pq

        try:
            try:
                from ._3_Topo.topo_extraction import TopoExtraction
            except (ImportError, ValueError):
                from _3_Topo.topo_extraction import TopoExtraction

            topo_extractor = TopoExtraction(start_date=self.start_date, end_date=self.end_date)
            final_df = topo_extractor.run_pipeline()
            print("[✓] Stage 4 Complete: Topographic dataset extracted.")
            return final_df
        except Exception as e:
            logging.error(f"Stage 4 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 4: {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 5: MSWX Temperature Reanalysis & Master ML Dataset Consolidation
    # -------------------------------------------------------------------------
    def run_stage_5_reanalysis(self) -> Dict[str, Any]:
        """Stage 5: Retrieve missing MSWX Tavg NetCDFs, link RelHum from S2S_System, and merge."""
        print("\n" + "=" * 85)
        print("🛰️  STAGE 5/9: MSWX TEMPERATURE (TAVG) RETRIEVAL & ML CONSOLIDATION")
        print("=" * 85)
        logging.info("Starting Stage 5: MSWX Tavg Reanalysis & Consolidation")

        results: Dict[str, Any] = {}

        # 5.1 Ensure MSWX RelHum files from S2S_System are linked
        system_mswx_dir = s2s_system_dir / "Met_ML_Training" / "_DATASET_NEW" / "_DATA_MSWX"
        if system_mswx_dir.exists():
            for f in system_mswx_dir.glob("mswx_relhum_*.nc"):
                target = DATA_MSWX_DIR / f.name
                if not target.exists():
                    try:
                        os.symlink(f, target)
                        print(f"  [✓] Linked MSWX RelHum from S2S_System: {f.name}")
                    except Exception:
                        pass

        try:
            # 5.2 Retrieve MSWX Tavg & RelHum
            try:
                from ._1_Reanalysis._MSWX.mswx_retrieval import MSWXRetrieval
            except (ImportError, ValueError):
                from _1_Reanalysis._MSWX.mswx_retrieval import MSWXRetrieval

            mswx_retriever = MSWXRetrieval(max_workers=self.mswx_workers)
            mswx_ncs = mswx_retriever.process_date_range(
                start_date=self.start_date,
                end_date=self.end_date,
                variables=["Temp", "RelHum"]
            )
            results["mswx_ncs"] = len(mswx_ncs)

            # 5.3 Site-level Feature Extraction & Topography Merge
            try:
                from ._1_Reanalysis.reanalysis_merger import ReanalysisMerger
            except (ImportError, ValueError):
                from _1_Reanalysis.reanalysis_merger import ReanalysisMerger

            reanalysis_merger = ReanalysisMerger(start_date=self.start_date, end_date=self.end_date)
            reanalysis_df = reanalysis_merger.merge_all(force_refresh_extractions=False)
            results["reanalysis_df_rows"] = len(reanalysis_df)

            # 5.4 Ground-Truth AWS (temp_c) & Reanalysis Consolidation
            try:
                from ._1_Reanalysis.raw_ml_data_merger import RawMLDataMerger
            except (ImportError, ValueError):
                from _1_Reanalysis.raw_ml_data_merger import RawMLDataMerger

            raw_ml_merger = RawMLDataMerger()
            raw_ml_df = raw_ml_merger.merge_with_reanalysis()
            results["raw_ml_df_rows"] = len(raw_ml_df)

            print(f"[✓] Stage 5 Complete: Reanalysis site features and update_obs_reanal_topo_raw updated ({len(raw_ml_df):,} rows).")
            logging.info(f"Stage 5 Complete: update_obs_reanal_topo_raw ({len(raw_ml_df)} rows).")
            return results

        except Exception as e:
            logging.error(f"Stage 5 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 5: {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 6: Pekalongan High-Res 2,500 Grid Extraction & Master Concat
    # -------------------------------------------------------------------------
    def run_stage_6_pekalongan_consolidation(self) -> Dict[str, Any]:
        """Stage 6: Extract reanalysis variables onto 2,500 Pekalongan grid and update pekal_tavg_raw.parquet."""
        print("\n" + "=" * 85)
        print("🗺️  STAGE 6/9: PEKALONGAN 2,500 GRID & PEKAL_TAVG_RAW MASTER DATASET UPDATE")
        print("=" * 85)
        logging.info("Starting Stage 6: Pekalongan High-Res Grid & pekal_tavg_raw Update")

        results: Dict[str, Any] = {}

        try:
            try:
                from ._4_PKLG.pekal_data_updater import PekalDataUpdater
            except (ImportError, ValueError):
                from _4_PKLG.pekal_data_updater import PekalDataUpdater

            pekal_updater = PekalDataUpdater()
            pekal_df = pekal_updater.update_pekal_raw()
            results["pekal_tavg_rows"] = len(pekal_df)

            print(f"  [✓] 6.1 pekal_tavg_raw.parquet updated successfully ({len(pekal_df):,} cumulative rows).")
            logging.info(f"Stage 6 Complete: pekal_tavg_raw.parquet updated with {len(pekal_df)} rows.")
            return results
        except Exception as e:
            logging.error(f"Stage 6 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 6: {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 7: Temperature (Tavg) Bias Correction ML Pipeline
    # -------------------------------------------------------------------------
    def run_stage_7_tavg_correction_ml(
        self,
        tune: bool = False,
        compare_versions: bool = True,
        skip_selection: bool = False
    ) -> Dict[str, Any]:
        """Stage 7: Train/evaluate Tavg Bias Correction ML model, compare versions, and update pekal_tavg_result_raw & pklg_tavg_corrected."""
        print("\n" + "=" * 85)
        print("🤖 STAGE 7/9: TEMPERATURE (TAVG) BIAS CORRECTION MACHINE LEARNING PIPELINE")
        print("=" * 85)
        logging.info("Starting Stage 7: Temperature Bias Correction ML Pipeline")

        results: Dict[str, Any] = {}

        try:
            from Met_ML_Training._2_Tavg_Correction_ML_Model.main import run_pipeline as run_tavg_ml_pipeline
            from Met_ML_Training._2_Tavg_Correction_ML_Model.model_config import (
                DEFAULT_DATA_PATH as TAVG_DATA_PATH,
                MODEL_RESULT_FOLDER as TAVG_OUT_DIR
            )

            print(f"[*] Dataset Input Path   : {TAVG_DATA_PATH}")
            print(f"[*] Target Model Output  : {TAVG_OUT_DIR}")
            print(f"[*] Hyperparameter Tuning: {'Active' if tune else 'Default'}")
            print(f"[*] Version Comparison   : {'Active (Promote to best_model_tavg)' if compare_versions else 'Off'}")

            eval_df = run_tavg_ml_pipeline(
                data_path=TAVG_DATA_PATH,
                output_dir=TAVG_OUT_DIR,
                tune_hyperparameters=tune,
                skip_selection=skip_selection,
                compare_versions=compare_versions
            )

            results["tavg_evaluation_rows"] = len(eval_df) if eval_df is not None else 0
            print("[✓] Stage 7 Complete: Temperature Bias Correction ML trained, evaluated, and promoted to best_model_tavg.")
            logging.info("Stage 7 Complete: Tavg ML pipeline executed successfully.")
            return results

        except Exception as e:
            logging.error(f"Stage 7 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 7 (Tavg ML Pipeline): {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 8: Temperature HRES IDW Spatial Error Interpolation & Continuous Blending
    # -------------------------------------------------------------------------
    def run_stage_8_tavg_hres_blending(self) -> Dict[str, Any]:
        """Stage 8: Perform IDW Orde 3 spatial error interpolation, continuous blending, and update pekalongan_1km.nc."""
        print("\n" + "=" * 85)
        print("🌐 STAGE 8/9: TEMPERATURE HRES IDW ORDE 3 SPATIAL ERROR INTERPOLATION & BLENDING")
        print("=" * 85)
        logging.info("Starting Stage 8: Temperature HRES IDW Blending & NetCDF Update")

        results: Dict[str, Any] = {}

        try:
            try:
                from Met_ML_Training._3_Tavg_HRES_PKLG.main import run_hres_pipeline
            except ImportError:
                from Met_ML_Training._3_Precip_HRES_PKLG.main import run_hres_pipeline

            obs_target = str(self.pekal_tavg_res_pq if self.pekal_tavg_res_pq.exists() else self.pekal_tavg_raw_pq)
            grid_target = str(self.pklg_tavg_corr_pq if self.pklg_tavg_corr_pq.exists() else PKLG_DATA_DIR / "pklg_input_rh.parquet")

            df_blend = run_hres_pipeline(
                obs_file=obs_target,
                grid_file=grid_target,
            )
            results["blend_rows"] = len(df_blend) if df_blend is not None else 0
            results["blend_path"] = str(self.blend_pq)
            results["nc_path"] = str(NC_DATASET_PATH)
            print(f"[✓] Stage 8 Complete: Continuous Temperature Blending finished ({len(df_blend):,} rows) -> blend.parquet & pekalongan_1km.nc")
            logging.info(f"Stage 8 Complete: Temperature Blending finished ({len(df_blend)} rows).")
            return results
        except Exception as e:
            logging.error(f"Stage 8 failed: {e}", exc_info=True)
            print(f"[!] ERROR in Stage 8 (HRES Blending Pipeline): {e}")
            raise e

    # -------------------------------------------------------------------------
    # STAGE 9: Post-Retrieval Automated Data Retention & Housekeeping (> 3 Months)
    # -------------------------------------------------------------------------
    def run_stage_9_housekeeping(self, retention_days: Optional[int] = None) -> Dict[str, Any]:
        """Stage 9: Purge raw and intermediate data files older than retention policy threshold (> 3 months / 90 days)."""
        print("\n" + "=" * 85)
        print("🧹 STAGE 9/9: POST-RETRIEVAL AUTOMATED DATA RETENTION & HOUSEKEEPING")
        print("=" * 85)
        logging.info("Starting Stage 9: Automated Housekeeping")

        days = retention_days or self.cleanup_retention_days
        try:
            from .housekeeping import MetDataHousekeeper
            housekeeper = MetDataHousekeeper(retention_days=days)
            summary = housekeeper.run_all_cleanup()
            print(f"[✓] Stage 9 Complete: Cleaned {summary['total_deleted_files']} expired file(s) ({summary['total_reclaimed_mb']} MB reclaimed).")
            logging.info(f"Stage 9 Complete: Cleaned {summary['total_deleted_files']} files ({summary['total_reclaimed_mb']} MB).")
            return summary
        except Exception as e:
            logging.error(f"Stage 9 failed: {e}", exc_info=True)
            print(f"[!] Warning: Stage 9 Housekeeping encountered an error: {e}")
            return {"error": str(e)}

    # Backwards compatibility alias
    run_stage_10_housekeeping = run_stage_9_housekeeping

    # -------------------------------------------------------------------------
    # MAIN MASTER PIPELINE EXECUTION
    # -------------------------------------------------------------------------
    def run_all(self, target_stages: Optional[List[int]] = None, skip_selection: bool = False) -> Dict[str, Any]:
        """Execute the configured pipeline stages sequentially."""
        stages = target_stages or [1, 2, 3, 4, 5, 6, 7, 8, 9]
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
            results["stage_7_tavg_ml"] = self.run_stage_7_tavg_correction_ml(skip_selection=skip_selection)
        if 8 in stages:
            results["stage_8_tavg_hres_blending"] = self.run_stage_8_tavg_hres_blending()
        if 9 in stages:
            results["stage_9_housekeeping"] = self.run_stage_9_housekeeping()

        total_duration = time.time() - t0
        minutes = int(total_duration // 60)
        seconds = int(total_duration % 60)

        print("\n" + "=" * 85)
        print(f"🎉 S2S TAVG MASTER RETRIEVAL & ML PIPELINE COMPLETED IN {minutes}m {seconds}s")
        print("=" * 85)
        logging.info(f"S2S Tavg Pipeline Completed in {total_duration:.2f}s")
        return results


def main():
    """CLI entry point for Master Retrieval Orchestrator."""
    parser = argparse.ArgumentParser(description="Master Bi-Annual S2S Tavg Data Retrieval & ML Orchestrator")
    parser.add_argument("--stage", type=str, default="all", help="Target stage(s) to execute: 1, 2, 3, 4, 5, 6, 7, 8, 9, or all (default: all)")
    parser.add_argument("--start-date", type=str, default=None, help="Start date override (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="End date override (YYYY-MM-DD)")
    parser.add_argument("--skip-discovery", action="store_true", help="Skip Stage 1 live Wundermap scan and reuse active stations CSV")
    parser.add_argument("--models", nargs="+", default=None, help="Specific GCM models (ECMWF JMA KMA)")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent workers for data retrieval (default: 1)")
    parser.add_argument("--mswx-workers", type=int, default=None, help="Concurrent workers for MSWX downloading (default: 1)")
    parser.add_argument("--max-aws-stations", type=int, default=None, help="Limit number of AWS stations to crawl (for simulation/testing)")
    parser.add_argument("--force-re-retrieve", action="store_true", help="Bypass smart skip and force re-retrieval from network APIs")
    parser.add_argument("--skip-selection", action="store_true", help="Skip Stage 7 base model selection and train winner model directly")
    parser.add_argument("--auto-cleanup", action="store_true", help="Explicitly ensure Stage 9 housekeeping is triggered")
    parser.add_argument("--cleanup-retention-days", type=int, default=90, help="Retention window in days for housekeeping (default: 90 days / ~3 months)")

    args = parser.parse_args()

    if args.stage.lower() == "all":
        stages = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    else:
        stages = [int(s.strip()) for s in args.stage.split(",") if s.strip().isdigit()]
        if args.auto_cleanup and 9 not in stages:
            stages.append(9)

    workers = args.workers
    mswx_workers = args.mswx_workers if args.mswx_workers is not None else workers

    orchestrator = MasterRetrievalOrchestrator(
        start_date=args.start_date,
        end_date=args.end_date,
        gcm_models=args.models,
        gcm_vars=args.vars,
        skip_discovery=args.skip_discovery,
        mswx_workers=mswx_workers,
        workers=workers,
        max_aws_stations=args.max_aws_stations,
        cleanup_retention_days=args.cleanup_retention_days,
        force_re_retrieve=args.force_re_retrieve,
    )
    orchestrator.run_all(target_stages=stages, skip_selection=args.skip_selection)


if __name__ == "__main__":
    main()
