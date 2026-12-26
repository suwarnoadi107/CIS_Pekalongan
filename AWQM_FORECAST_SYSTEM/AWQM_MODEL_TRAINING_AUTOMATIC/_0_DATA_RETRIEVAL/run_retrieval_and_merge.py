"""
Master Automation Pipeline: Data Retrieval & Merging.

This script runs the full workflow:
1. Automate quarterly data retrieval (Q1, Q2, Q3, Q4) saving into a new DATASET_startdate_enddate folder.
2. Automate merging DATASET_V0 with all DATASET_*_* folders into _1_DATA_QC/DATASET.
"""

import os
import sys
import argparse
from datetime import datetime

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)

from automate_retrieval import run_automated_retrieval, DEFAULT_URL, DEFAULT_EMAIL, DEFAULT_STATIONS
from automate_merge import merge_datasets


def run_full_pipeline(url=DEFAULT_URL, email=DEFAULT_EMAIL, 
                      start_date=None, end_date=None, 
                      quarter=None, year=None,
                      stations=None, skip_retrieval=False,
                      with_marine=False):
    """
    Run quarterly retrieval (optional) and merge all DATASET_*_* into _1_DATA_QC/DATASET.
    """
    print("=" * 70)
    print("STARTING RETRIEVAL & MERGING AUTOMATION PIPELINE")
    print("=" * 70)

    if not skip_retrieval:
        print("\n>>> STEP 1: Running Automated Quarterly Data Retrieval...")
        try:
            folder_path = run_automated_retrieval(
                url=url,
                email=email,
                start_date=start_date,
                end_date=end_date,
                quarter=quarter,
                year=year,
                stations=stations
            )
            print(f">>> STEP 1 COMPLETE: Retrieved data saved in {folder_path}")
        except Exception as e:
            print(f"[Warning] Retrieval encountered an error: {e}")
            print("Proceeding to merge existing dataset folders...")
    else:
        print("\n>>> STEP 1: Retrieval skipped by user flag (--skip-retrieval).")

    if with_marine:
        print("\n>>> STEP 1B: Running Copernicus Marine Model Data Retrieval...")
        try:
            sys.path.insert(0, os.path.join(script_dir, "_0_COPERNICUS_RETRIEVAL"))
            from automate_marine_model_retrieval import build_and_merge_marine_dataset
            s_dt = str(start_date) if start_date else "2025-09-04"
            e_dt = str(end_date) if end_date else "2026-04-23"
            build_and_merge_marine_dataset(start_date=s_dt, end_date=e_dt)
            print(">>> STEP 1B COMPLETE: Marine Copernicus data updated.")
        except Exception as e:
            print(f"[Warning] Marine retrieval encountered an error: {e}")

    print("\n>>> STEP 2: Merging DATASET_V0 with all DATASET_*_* folders...")
    project_root = os.path.abspath(os.path.join(script_dir, ".."))
    qc_dataset_dir = os.path.join(project_root, "_1_DATA_QC", "DATASET")
    
    summary = merge_datasets(retrieval_dir=script_dir, output_dir=qc_dataset_dir)
    print("\n>>> STEP 2 COMPLETE: All station data merged successfully!")
    print("=" * 70)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Master automation pipeline for quarterly retrieval & dataset merging.")
    parser.add_argument("--url", type=str, default=DEFAULT_URL, help="ZCRA download URL")
    parser.add_argument("--email", type=str, default=DEFAULT_EMAIL, help="User email")
    parser.add_argument("--quarter", type=int, choices=[1, 2, 3, 4], default=None, help="Explicit quarter number (1, 2, 3, or 4)")
    parser.add_argument("--year", type=int, default=None, help="Explicit year for quarter selection (e.g. 2026)")
    parser.add_argument("--end-date", type=str, default=None, help="Custom end date (YYYY-MM-DD)")
    parser.add_argument("--start-date", type=str, default=None, help="Custom start date (YYYY-MM-DD)")
    parser.add_argument("--stations", nargs="+", default=DEFAULT_STATIONS, help="Station list")
    parser.add_argument("--skip-retrieval", action="store_true", help="Skip retrieval step and only perform merge")
    parser.add_argument("--with-marine", action="store_true", help="Also retrieve and sync Copernicus Marine model data")
    
    args = parser.parse_args()
    
    run_full_pipeline(
        url=args.url,
        email=args.email,
        start_date=args.start_date,
        end_date=args.end_date,
        quarter=args.quarter,
        year=args.year,
        stations=args.stations,
        skip_retrieval=args.skip_retrieval,
        with_marine=args.with_marine
    )
