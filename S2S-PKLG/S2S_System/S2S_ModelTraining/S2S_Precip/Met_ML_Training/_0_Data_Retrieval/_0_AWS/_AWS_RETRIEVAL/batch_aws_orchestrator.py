"""Master Batch Orchestrator for AWS Stations Data Retrieval & Processing.

This module automates the execution of `run_aws_pipeline.py` sequentially across all
active stations found in `active_weather_stations.csv`.

Features:
- State Checkpointing (`station_progress.json`): Saves progress after each station; resumes automatically if interrupted.
- Error Isolation: Station-level error handling prevents a single station failure from aborting the entire batch.
- Auto-Recreation / Sync: Automatically regenerates and updates the station execution queue whenever a new CSV is generated.
- Configuration Integration: Automatically uses `start_date`, `end_date`, `_DATA_AWS/RAW`, and `_DATA_AWS/DAILY` from `config.py`.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime, date, timedelta
from typing import Optional, List, Dict, Any, Union
import polars as pl

# Path Resolution
SCRIPT_DIR = Path(__file__).resolve().parent
AWS_DIR = SCRIPT_DIR.parent
DATA_RETRIEVAL_DIR = AWS_DIR.parent
MET_ML_DIR = DATA_RETRIEVAL_DIR.parent
DEFAULT_STATIONS_CSV = AWS_DIR / "_AWS_IDENTIFIER" / "active_weather_stations.csv"

# Resolve retrieval config
try:
    from ...config import AWS_RAW_DIR, AWS_DAILY_DIR, START_DATE, END_DATE, DATA_AWS_DIR
except (ImportError, ValueError):
    try:
        config_path = DATA_RETRIEVAL_DIR / "config.py"
        if config_path.exists():
            import importlib.util
            spec = importlib.util.spec_from_file_location("config", str(config_path))
            cfg = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cfg)
            AWS_RAW_DIR = cfg.AWS_RAW_DIR
            AWS_DAILY_DIR = cfg.AWS_DAILY_DIR
            START_DATE = cfg.START_DATE
            END_DATE = cfg.END_DATE
            DATA_AWS_DIR = cfg.DATA_AWS_DIR
        else:
            DATA_AWS_DIR = MET_ML_DIR / "_DATASET_NEW" / "_DATA_AWS"
            AWS_RAW_DIR = DATA_AWS_DIR / "RAW"
            AWS_DAILY_DIR = DATA_AWS_DIR / "DAILY"
            START_DATE = None
            END_DATE = None
    except Exception:
        DATA_AWS_DIR = MET_ML_DIR / "_DATASET_NEW" / "_DATA_AWS"
        AWS_RAW_DIR = DATA_AWS_DIR / "RAW"
        AWS_DAILY_DIR = DATA_AWS_DIR / "DAILY"
        START_DATE = None
        END_DATE = None


DEFAULT_PROGRESS_FILE = DATA_AWS_DIR / "station_progress.json"

try:
    from .run_aws_pipeline import run_pipeline
except ImportError:
    from run_aws_pipeline import run_pipeline



class AWSBatchOrchestrator:
    """Orchestrates sequential execution of data retrieval and preprocessing for multiple AWS stations."""

    def __init__(
        self,
        stations_csv: Optional[Union[str, Path]] = None,
        progress_file: Optional[Union[str, Path]] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        raw_dir: Optional[Union[str, Path]] = None,
        daily_dir: Optional[Union[str, Path]] = None,
        enable_qc: bool = True,
        max_stations: Optional[int] = None,
    ):
        """Initialize AWSBatchOrchestrator.

        Parameters:
            stations_csv (str or Path, optional): Path to active_weather_stations.csv.
            progress_file (str or Path, optional): Path to station_progress.json checkpoint.
            start_date (date, optional): Forecast start date. Defaults to config START_DATE.
            end_date (date, optional): Forecast end date. Defaults to config END_DATE.
            raw_dir (str or Path, optional): Directory to store raw CSVs. Defaults to AWS_RAW_DIR.
            daily_dir (str or Path, optional): Directory to store daily CSV. Defaults to AWS_DAILY_DIR.
            enable_qc (bool): Whether to enable Quality Control. Defaults to True.
            max_stations (int, optional): Max stations to process (useful for simulations).
        """
        self.stations_csv = Path(stations_csv or DEFAULT_STATIONS_CSV)
        self.progress_file = Path(progress_file or DEFAULT_PROGRESS_FILE)
        self.start_date = start_date or START_DATE
        self.end_date = end_date or END_DATE
        self.raw_dir = Path(raw_dir or AWS_RAW_DIR)
        self.daily_dir = Path(daily_dir or AWS_DAILY_DIR)
        self.enable_qc = enable_qc
        self.max_stations = max_stations

        os.makedirs(self.progress_file.parent, exist_ok=True)
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.daily_dir, exist_ok=True)


        self.progress_state: Dict[str, Any] = {}
        self.load_or_init_progress()

    def load_or_init_progress(self) -> Dict[str, Any]:
        """Load existing progress state JSON or initialize a new state."""
        if self.progress_file.exists():
            try:
                with open(self.progress_file, "r", encoding="utf-8") as f:
                    self.progress_state = json.load(f)
                return self.progress_state
            except Exception as e:
                print(f"[WARN] Failed to parse existing progress file {self.progress_file}: {e}. Reinitializing.")

        self.progress_state = {
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "date_range": {
                "start": self.start_date.strftime("%Y-%m-%d") if self.start_date else None,
                "end": self.end_date.strftime("%Y-%m-%d") if self.end_date else None
            },
            "summary": {
                "total": 0,
                "completed": 0,
                "failed": 0,
                "pending": 0
            },
            "stations": {}
        }
        self.save_progress()
        return self.progress_state

    def save_progress(self):
        """Persist current progress state to JSON file."""
        self.progress_state["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Recalculate summary metrics
        stations = self.progress_state.get("stations", {})
        total = len(stations)
        completed = sum(1 for s in stations.values() if s.get("status") == "COMPLETED")
        failed = sum(1 for s in stations.values() if s.get("status") == "FAILED")
        pending = sum(1 for s in stations.values() if s.get("status") in ["PENDING", "IN_PROGRESS"])

        self.progress_state["summary"] = {
            "total": total,
            "completed": completed,
            "failed": failed,
            "pending": pending
        }

        with open(self.progress_file, "w", encoding="utf-8") as f:
            json.dump(self.progress_state, f, indent=2)

    def sync_stations_queue(self, force_reset: bool = False) -> List[Dict[str, Any]]:
        """Sync and re-create queue from active_weather_stations.csv using Polars.

        Filters active PWS stations and reconciles them with checkpoint progress.

        Parameters:
            force_reset (bool): If True, resets all stations status to PENDING.

        Returns:
            list[dict]: List of station metadata records to be processed.
        """
        if not self.stations_csv.exists():
            print(f"[ERROR] Stations list file not found at: {self.stations_csv}")
            return []

        df_stn = pl.read_csv(self.stations_csv, infer_schema_length=1000)
        print(f"[+] Loaded {df_stn.height} total stations from {self.stations_csv}")

        # Filter active PWS stations
        df_active = df_stn
        if "is_active" in df_active.columns:
            df_active = df_active.filter(pl.col("is_active").cast(pl.String).str.to_lowercase() == "active")

        # Only PWS stations have Wunderground dashboard hourly tables
        if "type" in df_active.columns:
            df_active = df_active.filter(pl.col("type").cast(pl.String).str.to_uppercase() == "PWS")

        print(f"[+] Filtered {df_active.height} active PWS stations for data retrieval.")

        active_stn_ids = set()
        stn_records = []

        for row in df_active.iter_rows(named=True):
            stn_id = str(row.get("station_id", "")).strip()
            if not stn_id or stn_id.lower() in ("nan", "none", "null"):
                continue

            active_stn_ids.add(stn_id)
            meta = {
                "station_id": stn_id,
                "station_name": str(row.get("station_name", "")),
                "neighborhood": str(row.get("neighborhood", "")),
                "latitude": row.get("latitude"),
                "longitude": row.get("longitude"),
                "type": str(row.get("type", "PWS"))
            }
            stn_records.append(meta)

            # Reconcile with state tracking
            if stn_id not in self.progress_state["stations"] or force_reset:
                self.progress_state["stations"][stn_id] = {
                    **meta,
                    "status": "PENDING",
                    "raw_files_count": 0,
                    "daily_records_count": 0,
                    "last_run": None,
                    "error": None
                }

        if self.max_stations and self.max_stations > 0:
            stn_records = stn_records[:self.max_stations]
            print(f"[+] Capping queue to first {len(stn_records)} stations (simulation/testing mode).")

        self.save_progress()
        return stn_records



    def run_all(
        self,
        retry_failed: bool = True,
        force_all: bool = False,
        inter_station_delay: float = 2.0
    ):
        """Execute sequential batch retrieval and preprocessing across all stations.

        Parameters:
            retry_failed (bool): If True, re-runs stations marked as FAILED.
            force_all (bool): If True, re-runs all stations even if COMPLETED.
            inter_station_delay (float): Sleep seconds between consecutive stations.
        """

        stn_records = self.sync_stations_queue(force_reset=force_all)

        if not stn_records:
            print("[!] No active stations found to process.")
            return

        total_stations = len(stn_records)
        print("\n============================================================")
        print("  STARTING BATCH AWS STATIONS ORCHESTRATION")
        print(f"  Total Active Stations : {total_stations}")
        print(f"  Target Date Range     : {self.start_date} to {self.end_date}")
        print(f"  RAW Data Storage      : {self.raw_dir}")
        print(f"  DAILY Data Storage    : {self.daily_dir}")
        print(f"  Progress Checkpoint   : {self.progress_file}")
        print("============================================================\n")

        for idx, stn_info in enumerate(stn_records, start=1):
            stn_id = stn_info["station_id"]
            curr_state = self.progress_state["stations"].get(stn_id, {})
            curr_status = curr_state.get("status", "PENDING")

            # Check skip condition
            if not force_all:
                if curr_status == "COMPLETED":
                    # Verify if all requested dates already exist on disk
                    stn_raw_dir = self.raw_dir / stn_id
                    all_dates_exist = False
                    if self.start_date and self.end_date and stn_raw_dir.exists():
                        delta = (self.end_date - self.start_date).days + 1
                        expected_files = [(self.start_date + timedelta(days=i)).strftime("%Y-%m-%d") + ".csv" for i in range(delta)]
                        if all((stn_raw_dir / f).exists() and (stn_raw_dir / f).stat().st_size > 100 for f in expected_files):
                            all_dates_exist = True
                    if all_dates_exist:
                        print(f"[{idx}/{total_stations}] Station '{stn_id}' ({stn_info['neighborhood']}) is already COMPLETED for {self.start_date}..{self.end_date}. Skipping.")
                        continue
                    else:
                        print(f"[{idx}/{total_stations}] Station '{stn_id}' previously COMPLETED, but requires new dates {self.start_date} to {self.end_date}. Processing.")
                if curr_status == "FAILED" and not retry_failed:
                    print(f"[{idx}/{total_stations}] Station '{stn_id}' previously FAILED. Skipping (use --retry-failed to retry).")
                    continue

            print(f"\n------------------------------------------------------------")
            print(f"[{idx}/{total_stations}] Processing Station: {stn_id} ({stn_info['neighborhood']})")
            print(f"------------------------------------------------------------")

            # Update status to IN_PROGRESS
            self.progress_state["stations"][stn_id]["status"] = "IN_PROGRESS"
            self.progress_state["stations"][stn_id]["last_run"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.save_progress()

            try:
                # Run single station pipeline
                df_daily = run_pipeline(
                    station_name=stn_id,
                    start_date=self.start_date,
                    end_date=self.end_date,
                    raw_dir=self.raw_dir,
                    daily_dir=self.daily_dir,
                    skip_download=False,
                    enable_qc=self.enable_qc,
                    force_re_retrieve=force_all
                )

                # Count raw CSV files downloaded
                stn_raw_dir = self.raw_dir / stn_id
                raw_count = len(list(stn_raw_dir.glob("*.csv"))) if stn_raw_dir.exists() else 0
                daily_count = len(df_daily) if df_daily is not None else 0

                # Mark as COMPLETED
                self.progress_state["stations"][stn_id]["status"] = "COMPLETED"
                self.progress_state["stations"][stn_id]["raw_files_count"] = raw_count
                self.progress_state["stations"][stn_id]["daily_records_count"] = daily_count
                self.progress_state["stations"][stn_id]["error"] = None
                print(f"[✓] Completed station {stn_id}: {raw_count} raw daily files, {daily_count} daily rows.")

            except Exception as err:
                print(f"[ERROR] Failed processing station {stn_id}: {err}")
                self.progress_state["stations"][stn_id]["status"] = "FAILED"
                self.progress_state["stations"][stn_id]["error"] = str(err)

            # Persist checkpoint immediately
            self.save_progress()

            # Optional pause between stations
            time.sleep(inter_station_delay)

        summary = self.progress_state.get("summary", {})
        print("\n============================================================")
        print("  BATCH AWS STATIONS ORCHESTRATION FINISHED")
        print(f"  Total Stations : {summary.get('total')}")
        print(f"  Completed      : {summary.get('completed')}")
        print(f"  Failed         : {summary.get('failed')}")
        print(f"  Pending        : {summary.get('pending')}")
        print(f"  Checkpoint File: {self.progress_file}")
        print("============================================================\n")
        return summary

    run = run_all  # Alias



def trigger_batch_orchestrator(
    stations_csv: Optional[Union[str, Path]] = None,
    retry_failed: bool = False,
    force_all: bool = False
):
    """Entrypoint function to trigger batch orchestration programmatically."""
    orchestrator = AWSBatchOrchestrator(stations_csv=stations_csv)
    orchestrator.run_all(retry_failed=retry_failed, force_all=force_all)


def main():
    parser = argparse.ArgumentParser(description="Master Batch Orchestrator for AWS Stations Data Retrieval & Processing")
    parser.add_argument("--stations-csv", type=str, default=None, help="Path to active_weather_stations.csv")
    parser.add_argument("--start-date", type=str, default=None, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="End date (YYYY-MM-DD)")
    parser.add_argument("--raw-dir", type=str, default=None, help="Raw data directory path")
    parser.add_argument("--daily-dir", type=str, default=None, help="Daily output directory path")
    parser.add_argument("--retry-failed", action="store_true", help="Retry stations that previously failed")
    parser.add_argument("--force", action="store_true", help="Force rerun all stations regardless of previous status")
    parser.add_argument("--disable-qc", action="store_true", help="Disable Quality Control checks")

    args = parser.parse_args()

    s_date = datetime.strptime(args.start_date, "%Y-%m-%d").date() if args.start_date else START_DATE
    e_date = datetime.strptime(args.end_date, "%Y-%m-%d").date() if args.end_date else END_DATE

    orchestrator = AWSBatchOrchestrator(
        stations_csv=args.stations_csv,
        start_date=s_date,
        end_date=e_date,
        raw_dir=args.raw_dir,
        daily_dir=args.daily_dir,
        enable_qc=not args.disable_qc
    )
    orchestrator.run_all(retry_failed=args.retry_failed, force_all=args.force)


if __name__ == "__main__":
    main()
