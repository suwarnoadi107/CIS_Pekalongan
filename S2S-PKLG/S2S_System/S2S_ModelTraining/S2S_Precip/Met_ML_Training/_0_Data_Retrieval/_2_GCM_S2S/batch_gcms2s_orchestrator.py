"""Monthly batch orchestrator for historical GCM S2S dataset retrieval and preprocessing.

This module automates the retrieval of multi-month GCM S2S forecasts across the date range
configured in `_0_Data_Retrieval/config.py` (from `START_DATE` to `END_DATE`).
Requests are grouped and retrieved on a monthly basis (`YYYYMM`) directly to `_DATA_GCM_S2S/RAW/`,
avoiding CDS API queue/rate limitations. The monthly datasets are continuously merged into the
cumulative master NetCDF files in `_DATA_GCM_S2S/PROCESSED/` seeded from `_DATASET_DL_V0/GCM S2S/`.
"""

import os
import sys
import json
import time
import shutil
import calendar
import argparse
from pathlib import Path
from datetime import datetime, date, timedelta
from typing import Optional, Union, List, Dict, Any, Tuple
import numpy as np
import polars as pl
import xarray as xr

try:
    from .config import (
        START_DATE,
        END_DATE,
        START_DATE_STR,
        END_DATE_STR,
        DATA_GCM_S2S_DIR,
        RAW_DIR,
        PROC_DIR,
        LOGS_PATH,
        DEFAULT_VARIABLES,
        DEFAULT_MODELS,
        DEFAULT_PROGRESS_FILE,
        DATASET_DL_V0_GCM_DIR,
        API_URL,
        KEY_API,
        EMAIL_API,
        LEVEL_VAR_SURFACE,
        AREA,
    )
    from .gcms2s_data_pulling import data_pulling as DataPuller
    from .gcms2s_preprocessing import preprocess as Preprocess
    from .gcms2s_grib_deletion import DeleteFiles
    from .run_pulling import run_pulling
except ImportError:
    from config import (
        START_DATE,
        END_DATE,
        START_DATE_STR,
        END_DATE_STR,
        DATA_GCM_S2S_DIR,
        RAW_DIR,
        PROC_DIR,
        LOGS_PATH,
        DEFAULT_VARIABLES,
        DEFAULT_MODELS,
        DEFAULT_PROGRESS_FILE,
        DATASET_DL_V0_GCM_DIR,
        API_URL,
        KEY_API,
        EMAIL_API,
        LEVEL_VAR_SURFACE,
        AREA,
    )
    from gcms2s_data_pulling import data_pulling as DataPuller
    from gcms2s_preprocessing import preprocess as Preprocess
    from gcms2s_grib_deletion import DeleteFiles
    from run_pulling import run_pulling



class GCM_S2S_BatchOrchestrator:
    """Automated monthly batch orchestrator for GCM S2S data retrieval and master dataset updating.

    Attributes:
        start_date (date): Starting retrieval date.
        end_date (date): Ending retrieval date.
        variables (list of str): Target variables to retrieve.
        models (list of str): Target climate models.
        raw_dir (Path): RAW storage directory (_DATA_GCM_S2S/RAW).
        proc_dir (Path): PROCESSED storage directory (_DATA_GCM_S2S/PROCESSED).
        v0_dir (Path): Baseline V0 dataset directory (_DATASET_DL_V0/GCM S2S).
        progress_file (Path): Path to JSON progress tracking file.
    """

    def __init__(
        self,
        start_date: Optional[Union[str, date]] = None,
        end_date: Optional[Union[str, date]] = None,
        variables: Optional[List[str]] = None,
        models: Optional[List[str]] = None,
        raw_dir: Optional[Union[str, Path]] = None,
        proc_dir: Optional[Union[str, Path]] = None,
        v0_dir: Optional[Union[str, Path]] = None,
        progress_file: Optional[Union[str, Path]] = None,
    ):
        """Initialize monthly batch orchestrator with date bounds and directory paths.

        Parameters:
            start_date (str or date, optional): Starting date. Defaults to START_DATE in config.py.
            end_date (str or date, optional): Ending date. Defaults to END_DATE in config.py.
            variables (list of str, optional): Meteorological variables.
            models (list of str, optional): Models to retrieve.
            raw_dir (str or Path, optional): Custom RAW data directory.
            proc_dir (str or Path, optional): Custom PROCESSED NetCDF directory.
            v0_dir (str or Path, optional): Custom baseline V0 directory.
            progress_file (str or Path, optional): Custom progress JSON tracking file path.
        """
        # Resolve start date
        if isinstance(start_date, date):
            self.start_date = start_date
        elif isinstance(start_date, str):
            self.start_date = datetime.strptime(start_date.strip(), "%Y-%m-%d").date()
        elif START_DATE is not None:
            self.start_date = START_DATE
        else:
            self.start_date = date.today()

        # Resolve end date
        if isinstance(end_date, date):
            self.end_date = end_date
        elif isinstance(end_date, str):
            self.end_date = datetime.strptime(end_date.strip(), "%Y-%m-%d").date()
        elif END_DATE is not None:
            self.end_date = END_DATE
        else:
            self.end_date = date.today()

        self.variables = variables or DEFAULT_VARIABLES
        self.models = models or DEFAULT_MODELS

        self.raw_dir = Path(raw_dir or RAW_DIR)
        self.proc_dir = Path(proc_dir or PROC_DIR)
        self.v0_dir = Path(v0_dir or DATASET_DL_V0_GCM_DIR)
        self.progress_file = Path(progress_file or DEFAULT_PROGRESS_FILE)

        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.proc_dir, exist_ok=True)
        os.makedirs(self.progress_file.parent, exist_ok=True)

        self.progress = self._load_progress()

    def _load_progress(self) -> Dict[str, Any]:
        """Load persistent progress tracker from JSON file."""
        if self.progress_file.exists():
            try:
                with open(self.progress_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"[WARN] Could not parse progress file {self.progress_file}: {e}")
        return {"months": {}, "summary": {}}

    def _save_progress(self):
        """Save progress dictionary to JSON file."""
        try:
            with open(self.progress_file, "w", encoding="utf-8") as f:
                json.dump(self.progress, f, indent=2, default=str)
        except Exception as e:
            print(f"[WARN] Failed to write progress file {self.progress_file}: {e}")

    def seed_from_v0(self, overwrite: bool = False) -> int:
        """Seed master NetCDF files in PROCESSED from _DATASET_DL_V0/GCM S2S if missing."""
        copied = 0
        if not self.v0_dir.exists():
            print(f"[WARN] Baseline V0 directory not found: {self.v0_dir}")
            return 0

        for f in self.v0_dir.glob("*.nc"):
            dest = self.proc_dir / f.name
            if not dest.exists() or overwrite:
                shutil.copy2(f, dest)
                copied += 1
                print(f"  [+] Seeded baseline file: {f.name} -> {dest.name}")

        return copied

    def generate_monthly_chunks(self) -> List[Tuple[int, int, List[str]]]:
        """Group date range [start_date, end_date] into monthly chunks with day lists.

        Returns:
            list of tuple: [(year, month, ['01', '02', ...])]
        """
        if self.start_date > self.end_date:
            raise ValueError(f"Start date ({self.start_date}) is after end date ({self.end_date})")

        num_days = (self.end_date - self.start_date).days + 1
        all_dates = [self.start_date + timedelta(days=i) for i in range(num_days)]

        month_map: Dict[Tuple[int, int], List[str]] = {}
        for d in all_dates:
            key = (d.year, d.month)
            if key not in month_map:
                month_map[key] = []
            month_map[key].append(f"{d.day:02d}")

        return [(year, month, days) for (year, month), days in sorted(month_map.items())]

    def is_variable_completed(self, var: str, monthly_chunks: List[Tuple[int, int, List[str]]]) -> bool:
        """Check if all days across all monthly chunks are already present in master NetCDFs for a variable."""
        all_target_times = []
        for year, month, days in monthly_chunks:
            for d in days:
                all_target_times.append(
                    np.datetime64(f"{year}-{month:02d}-{int(d):02d}T00:00:00.000000000")
                )

        var_l = var.lower()
        for model in self.models:
            mod_l = model.lower()
            master_nc = self.proc_dir / f"{var_l}_control_{mod_l}.nc"
            master_zarr = self.proc_dir / f"{var_l}_control_{mod_l}.zarr"
            v0_nc = self.v0_dir / f"{var_l}_control_{mod_l}.nc"

            if master_zarr.exists():
                try:
                    with xr.open_zarr(master_zarr) as ds:
                        existing_times = ds['time'].values
                        if all(t in existing_times for t in all_target_times):
                            continue
                        else:
                            return False
                except Exception:
                    return False
            elif master_nc.exists():
                try:
                    with xr.open_dataset(master_nc) as ds:
                        existing_times = ds['time'].values
                        if all(t in existing_times for t in all_target_times):
                            continue
                        else:
                            return False
                except Exception:
                    return False
            elif v0_nc.exists():
                try:
                    with xr.open_dataset(v0_nc) as ds:
                        existing_times = ds['time'].values
                        if all(t in existing_times for t in all_target_times):
                            continue
                        else:
                            return False
                except Exception:
                    return False
            else:
                return False

        return True

    def run_batch(
        self,
        force_reprocess: bool = False,
        retry_failed_only: bool = False,
        keep_grib: bool = False,
    ) -> Dict[str, Any]:
        """Execute Variable-First batch retrieval: download all months for a variable -> batch merge -> next variable.

        Parameters:
            force_reprocess (bool, optional): If True, re-downloads even completed variables.
            retry_failed_only (bool, optional): If True, only retries variables with 'FAILED' status.
            keep_grib (bool, optional): Whether to keep raw GRIB files after processing.

        Returns:
            dict: Summary statistics of batch execution.
        """
        monthly_chunks = self.generate_monthly_chunks()
        total_chunks = len(monthly_chunks)
        total_vars = len(self.variables)

        # Ensure baseline is seeded
        self.seed_from_v0(overwrite=False)

        print("=" * 65)
        print("   GCM S2S VARIABLE-FIRST BATCH RETRIEVAL ORCHESTRATOR")
        print(f"   Date Range     : {self.start_date} to {self.end_date}")
        print(f"   Monthly Chunks : {total_chunks} month(s) -> {[f'{y}{m:02d}' for y, m, _ in monthly_chunks]}")
        print(f"   Variables      : {self.variables} (Sequence: Variable -> All Months -> 1-Pass Merge)")
        print(f"   Models         : {self.models}")
        print(f"   RAW Path       : {self.raw_dir}/<YYYYMM>_*.grib")
        print(f"   PROCESSED Path : {self.proc_dir}/<var>_<type>_<model>.nc")
        print(f"   Baseline V0    : {self.v0_dir}")
        print(f"   Progress File  : {self.progress_file}")
        print("=" * 65)

        stats = {
            "total_variables": total_vars,
            "total_months": total_chunks,
            "completed_vars": 0,
            "skipped_vars": 0,
            "failed_vars": 0,
            "start_time": datetime.now().isoformat(),
        }

        if "variables" not in self.progress:
            self.progress["variables"] = {}

        for v_idx, var in enumerate(self.variables, 1):
            var_status = self.progress.get("variables", {}).get(var, {}).get("status", "PENDING")

            print("\n" + "=" * 65)
            print(f"🔄 [{v_idx}/{total_vars}] PROCESSING VARIABLE: {var} (All {total_chunks} Months)")
            print("=" * 65)

            # Check if skipping is appropriate
            if not force_reprocess:
                if retry_failed_only and var_status != "FAILED":
                    stats["skipped_vars"] += 1
                    continue

                if self.is_variable_completed(var, monthly_chunks) or var_status == "COMPLETED":
                    print(f"[✓] [{v_idx}/{total_vars}] [SKIP] Variable {var} already contains all target dates across all models.")
                    stats["skipped_vars"] += 1
                    self.progress["variables"][var] = {
                        "status": "COMPLETED",
                        "updated_at": datetime.now().isoformat(),
                    }
                    self._save_progress()
                    continue

            self.progress["variables"][var] = {
                "status": "IN_PROGRESS",
                "started_at": datetime.now().isoformat(),
            }
            self._save_progress()

            try:
                # -------------------------------------------------------------
                # STEP 1: Download all monthly GRIB chunks for this variable
                # -------------------------------------------------------------
                print(f"\n--- [1/3] Downloading all monthly GRIB forecasts for {var} ---")
                monthly_prefixes: List[str] = []

                for m_idx, (cur_year, cur_month, cur_days) in enumerate(monthly_chunks, 1):
                    month_str = f"{cur_year}{cur_month:02d}"
                    monthly_prefixes.append(month_str)
                    print(f"  [+] Month [{m_idx}/{total_chunks}] {month_str} ({cur_year}-{cur_month:02d}, {len(cur_days)} days)...")

                    puller = DataPuller(
                        RAW_DIR=self.raw_dir,
                        YEAR=cur_year,
                        MONTH=cur_month,
                        DAYS=cur_days,
                        API_URL=API_URL,
                        KEY_API=KEY_API,
                        EMAIL_API=EMAIL_API,
                        LEVEL=LEVEL_VAR_SURFACE,
                        AREA=AREA,
                    )
                    puller.pull_the_data(var=var, models=self.models)

                # -------------------------------------------------------------
                # STEP 2: Preprocess & convert all monthly GRIBs to NetCDF
                # -------------------------------------------------------------
                print(f"\n--- [2/3] Preprocessing and converting {var} GRIBs to NetCDF ---")
                for cur_year, cur_month, _ in monthly_chunks:
                    processor = Preprocess(
                        RAW_DIR=self.raw_dir,
                        PROC_DIR=self.proc_dir,
                        YEAR=cur_year,
                        MONTH=cur_month,
                        V0_DIR=self.v0_dir,
                    )
                    processor.grip_to_netcdf(VAR=var)

                # -------------------------------------------------------------
                # STEP 3: Consolidated Batch Merge into Master NetCDFs (1 Pass)
                # -------------------------------------------------------------
                print(f"\n--- [3/3] Consolidated 1-Pass Batch Merging {var} into Master NetCDF ---")
                batch_processor = Preprocess(
                    RAW_DIR=self.raw_dir,
                    PROC_DIR=self.proc_dir,
                    V0_DIR=self.v0_dir,
                )
                updated_master_files = batch_processor.merge_netcdf_batch(
                    VAR=var,
                    monthly_prefixes=monthly_prefixes,
                    models=self.models,
                )

                # -------------------------------------------------------------
                # STEP 3.5: Convert Merged NetCDFs to Zarr and Auto-Delete NetCDF
                # -------------------------------------------------------------
                print(f"\n--- [3.5/4] Converting merged NetCDFs to Cloud-Native Zarr for {var} ---")
                try:
                    from .netcdf_to_zarr_converter import convert_nc_to_zarr
                except (ImportError, ValueError):
                    from netcdf_to_zarr_converter import convert_nc_to_zarr

                for master_nc in updated_master_files:
                    p_nc = Path(master_nc)
                    if p_nc.exists() and p_nc.suffix == '.nc':
                        try:
                            convert_nc_to_zarr(p_nc, overwrite=True, delete_nc=True)
                        except Exception as e_zarr:
                            print(f"  [!] Warning: Failed converting {p_nc.name} to Zarr: {e_zarr}")

                # -------------------------------------------------------------
                # STEP 4: Cleanup temporary raw GRIB & intermediate files
                # -------------------------------------------------------------
                if not keep_grib:
                    print(f"\n--- Cleaning up temporary raw files for {var} ---")
                    deleter = DeleteFiles(RAW_DIR=self.raw_dir)
                    deleter.delete_all_files_for_var(var=var)

                self.progress["variables"][var] = {
                    "status": "COMPLETED",
                    "months": monthly_prefixes,
                    "updated_files": updated_master_files,
                    "completed_at": datetime.now().isoformat(),
                }
                stats["completed_vars"] += 1
                print(f"\n🎉 [✓] Variable {var} completely processed and merged across all months!")

            except Exception as e:
                self.progress["variables"][var] = {
                    "status": "FAILED",
                    "failed_at": datetime.now().isoformat(),
                    "error": str(e),
                }
                stats["failed_vars"] += 1
                print(f"\n[✗] ERROR: Failed processing variable {var}: {e}")

            self._save_progress()


        stats["end_time"] = datetime.now().isoformat()
        self.progress["summary"] = stats
        self._save_progress()

        print("\n" + "=" * 65)
        print("   GCM S2S VARIABLE-FIRST BATCH RETRIEVAL SUMMARY")
        print(f"   Total Variables Target : {stats['total_variables']}")
        print(f"   Variables Completed    : {stats['completed_vars']}")
        print(f"   Variables Skipped (OK) : {stats['skipped_vars']}")
        print(f"   Variables Failed       : {stats['failed_vars']}")
        print(f"   Total Monthly Chunks   : {stats['total_months']}")
        print("=" * 65)

        return stats


    def show_status(self):
        """Display current progress and master NetCDF time bounds."""
        print("=" * 60)
        print("  GCM S2S PROCESSED MASTER DATASETS STATUS")
        print("=" * 60)

        # Inspect files in PROCESSED
        master_files = sorted(list(self.proc_dir.glob("*.nc")))
        if not master_files:
            print(f"[i] No master files found in {self.proc_dir}. Checking baseline V0...")
            master_files = sorted(list(self.v0_dir.glob("*.nc")))

        for f in master_files:
            try:
                with xr.open_dataset(f) as ds:
                    num_times = len(ds.time)
                    t_min = str(ds.time.values[0])[:10]
                    t_max = str(ds.time.values[-1])[:10]
                    print(f"  {f.name:<32}: {num_times:>4} days ({t_min} to {t_max})")
            except Exception as e:
                print(f"  {f.name:<32}: Error reading ({e})")

        print("-" * 60)
        months_info = self.progress.get("months", {})
        if months_info:
            status_counts = {}
            for m_info in months_info.values():
                st = m_info.get("status", "UNKNOWN")
                status_counts[st] = status_counts.get(st, 0) + 1
            print("  Progress Tracker Breakdown (Months):")
            for st, count in sorted(status_counts.items()):
                print(f"    {st:<15}: {count} month(s)")
        print("=" * 60)

    run = run_batch  # Alias
    seed_v0_master_files = seed_from_v0  # Alias


GCMBatchOrchestrator = GCM_S2S_BatchOrchestrator  # Alias



def main():
    parser = argparse.ArgumentParser(description="Met_ML GCM S2S Monthly Batch Orchestrator CLI")
    parser.add_argument("--start-date", type=str, default=None, help="Start date (YYYY-MM-DD). Defaults to START_DATE in config.py")
    parser.add_argument("--end-date", type=str, default=None, help="End date (YYYY-MM-DD). Defaults to END_DATE in config.py")
    parser.add_argument("--vars", nargs="+", default=None, help="Variables to retrieve ('PRECIP', 'SRDS', 'T2M', 'D2M')")
    parser.add_argument("--models", nargs="+", default=None, help="Models to retrieve ('JMA', 'KMA', 'ECMWF')")
    parser.add_argument("--raw-dir", type=str, default=None, help="Custom RAW storage directory")
    parser.add_argument("--proc-dir", type=str, default=None, help="Custom PROCESSED storage directory")
    parser.add_argument("--seed-v0", action="store_true", help="Seed PROCESSED master files from _DATASET_DL_V0/GCM S2S")
    parser.add_argument("--force", action="store_true", help="Force re-download and reprocessing of all months")
    parser.add_argument("--retry-failed", action="store_true", help="Only retry months that previously failed")
    parser.add_argument("--keep-grib", action="store_true", help="Keep raw GRIB files")
    parser.add_argument("--status", action="store_true", help="Display progress status summary and exit")

    args = parser.parse_args()

    orchestrator = GCM_S2S_BatchOrchestrator(
        start_date=args.start_date,
        end_date=args.end_date,
        variables=args.vars,
        models=args.models,
        raw_dir=args.raw_dir,
        proc_dir=args.proc_dir,
    )

    if args.seed_v0:
        copied = orchestrator.seed_from_v0(overwrite=args.force)
        print(f"[✓] Seeded {copied} files from V0 to PROCESSED.")
        return

    if args.status:
        orchestrator.show_status()
        return

    orchestrator.run_batch(
        force_reprocess=args.force,
        retry_failed_only=args.retry_failed,
        keep_grib=args.keep_grib,
    )


if __name__ == "__main__":
    main()
