"""CLI Orchestrator Script for AWS Data Retrieval, Quality Control, and Preprocessing Pipeline.

Usage Example:
    python run_aws_pipeline.py --station IPEKAL5
    python run_aws_pipeline.py --station IPEKAL5 --start-date 2025-09-30 --end-date 2026-07-31
"""

import os
import sys
import argparse
from pathlib import Path
from datetime import datetime, date, timedelta
from typing import Optional, Union

# Ensure package directory is in sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.append(str(SCRIPT_DIR))

try:
    from .aws_retrieval import WunderMap_AWS_Retrieval
    from .aws_processing import AWS_Preprocess
except ImportError:
    from aws_retrieval import WunderMap_AWS_Retrieval
    from aws_processing import AWS_Preprocess


# Resolve retrieval config if available
try:
    from ...config import AWS_RAW_DIR, AWS_DAILY_DIR, START_DATE, END_DATE
except (ImportError, ValueError):
    try:
        config_path = SCRIPT_DIR.parent.parent / "config.py"
        if config_path.exists():
            import importlib.util
            spec = importlib.util.spec_from_file_location("config", str(config_path))
            cfg = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cfg)
            AWS_RAW_DIR = cfg.AWS_RAW_DIR
            AWS_DAILY_DIR = cfg.AWS_DAILY_DIR
            START_DATE = cfg.START_DATE
            END_DATE = cfg.END_DATE
        else:
            AWS_RAW_DIR = SCRIPT_DIR.parent.parent.parent / "_DATASET_NEW" / "_DATA_AWS" / "RAW"
            AWS_DAILY_DIR = SCRIPT_DIR.parent.parent.parent / "_DATASET_NEW" / "_DATA_AWS" / "DAILY"
            START_DATE = None
            END_DATE = None
    except Exception:
        AWS_RAW_DIR = Path("./_DATASET_NEW/_DATA_AWS/RAW")
        AWS_DAILY_DIR = Path("./_DATASET_NEW/_DATA_AWS/DAILY")
        START_DATE = None
        END_DATE = None



def run_pipeline(
    station_name: str,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    raw_dir: Optional[Union[str, Path]] = None,
    daily_dir: Optional[Union[str, Path]] = None,
    skip_download: bool = False,
    enable_qc: bool = True,
    force_re_retrieve: bool = False
):
    """Execute full AWS Retrieval -> QC -> Preprocessing -> Daily Aggregation pipeline for a single station.

    Parameters:
        station_name (str): Wunderground Station ID (e.g. 'IPEKAL5').
        start_date (date, optional): Starting date. Defaults to config START_DATE.
        end_date (date, optional): Ending date. Defaults to config END_DATE.
        raw_dir (str or Path, optional): Directory to store raw CSVs. Defaults to AWS_RAW_DIR.
        daily_dir (str or Path, optional): Directory to store daily CSV. Defaults to AWS_DAILY_DIR.
        skip_download (bool): Whether to skip HTTP retrieval and use existing raw CSVs.
        enable_qc (bool): Whether to apply meteorological Quality Control checks.
        force_re_retrieve (bool): If True, forces redownloading and overwriting existing raw daily CSVs.
    """
    s_date = start_date or START_DATE
    e_date = end_date or END_DATE
    r_dir = Path(raw_dir or AWS_RAW_DIR)
    d_dir = Path(daily_dir or AWS_DAILY_DIR)

    print("============================================================")
    print("  AWS METEOROLOGICAL DATA RETRIEVAL & QUALITY CONTROL PIPELINE")
    print(f"  Station Target  : {station_name}")
    print(f"  Date Range      : {s_date} to {e_date}")
    print(f"  RAW Storage     : {r_dir / station_name}")
    print(f"  DAILY Storage   : {d_dir / f'{station_name}.csv'}")
    print("============================================================")

    # Step 1: Download raw Wunderground data (7 target columns)
    if not skip_download:
        print("\n[STEP 1/3] Downloading observation records from Wunderground...")
        retriever = WunderMap_AWS_Retrieval(
            aws_name=station_name,
            start_date=s_date,
            end_date=e_date,
            aws_path=r_dir
        )
        retriever.download_daily_data_wundermap(skip_existing=not force_re_retrieve)
    else:
        print("\n[STEP 1/3] Skipping download (using existing raw CSV files)...")

    # Step 2 & 3: Quality Control & Preprocessing
    print("\n[STEP 2/3 & 3/3] Running Quality Control & Preprocessing Pipeline...")
    processor = AWS_Preprocess(
        aws_name=station_name,
        raw_path=r_dir,
        daily_path=d_dir,
        enable_qc=enable_qc
    )
    df_daily = processor.merge_and_process_all()

    if not df_daily.is_empty():
        print(f"\n[✓] Pipeline execution finished successfully for station '{station_name}'.")
        print(f"[✓] Daily summary shape: {df_daily.shape}")
    else:
        print(f"\n[!] Pipeline finished with warnings: No daily data produced for '{station_name}'.")

    return df_daily



def main():
    parser = argparse.ArgumentParser(description="AWS Data Retrieval & Quality Control Pipeline CLI")
    parser.add_argument("--station", type=str, default="IPEKAL5", help="AWS / PWS Station ID (e.g. IPEKAL5)")
    parser.add_argument("--start-date", type=str, default=None, help="Start date (YYYY-MM-DD). Defaults to config.py")
    parser.add_argument("--end-date", type=str, default=None, help="End date (YYYY-MM-DD). Defaults to config.py")
    parser.add_argument("--raw-dir", type=str, default=None, help="Raw data directory path (Defaults to _DATA_AWS/RAW)")
    parser.add_argument("--daily-dir", type=str, default=None, help="Daily output directory path (Defaults to _DATA_AWS/DAILY)")
    parser.add_argument("--skip-download", action="store_true", help="Skip HTTP retrieval and process existing CSV files")
    parser.add_argument("--disable-qc", action="store_true", help="Disable Quality Control checks")

    args = parser.parse_args()

    s_date = datetime.strptime(args.start_date, "%Y-%m-%d").date() if args.start_date else START_DATE
    e_date = datetime.strptime(args.end_date, "%Y-%m-%d").date() if args.end_date else END_DATE

    run_pipeline(
        station_name=args.station,
        start_date=s_date,
        end_date=e_date,
        raw_dir=args.raw_dir,
        daily_dir=args.daily_dir,
        skip_download=args.skip_download,
        enable_qc=not args.disable_qc
    )


if __name__ == "__main__":
    main()

