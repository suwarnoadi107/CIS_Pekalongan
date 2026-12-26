"""
Automated 3-Month / Quarterly Data Retrieval Script for AWS & AWQ Monitoring Stations.

This script automates downloading quarterly windows of observation data from the ZCRA system.
The retrieved datasets are saved into a new directory named: DATASET_startdate_enddate
(e.g., DATASET_2026-01-01_2026-03-31).

Quarterly Schedule Mapping (Default behavior):
- Execution in Month 4 (April)   -> Downloads Q1 (Jan 01 to Mar 31)
- Execution in Month 7 (July)    -> Downloads Q2 (Apr 01 to Jun 30)
- Execution in Month 10 (October)-> Downloads Q3 (Jul 01 to Sep 30)
- Execution in Month 1 (January) -> Downloads Q4 (Oct 01 to Dec 31 of previous year)
"""

import os
import sys
import argparse
from datetime import datetime, date, timedelta

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)
from awqs_retrieval import retrieve_data

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(dotenv_path=None, **_kwargs):
        if dotenv_path and os.path.exists(dotenv_path):
            with open(dotenv_path, "r", encoding="utf-8") as _f:
                for _line in _f:
                    _line = _line.strip()
                    if _line and not _line.startswith("#") and "=" in _line:
                        _k, _v = _line.split("=", 1)
                        os.environ.setdefault(_k.strip(), _v.strip().strip("'\""))

project_root = os.path.abspath(os.path.join(script_dir, ".."))
cis_root = os.path.abspath(os.path.join(script_dir, "..", "..", ".."))
load_dotenv(os.path.join(script_dir, ".env"))
load_dotenv(os.path.join(project_root, ".env"))
load_dotenv(os.path.join(cis_root, ".env"))

DEFAULT_URL = os.getenv("DEFAULT_URL", os.getenv("ZCRA_URL", "https://zcra.cwssibu.org/data"))
DEFAULT_EMAIL = os.getenv("DEFAULT_EMAIL", os.getenv("ZCRA_EMAIL", ""))
DEFAULT_STATIONS = ["AWS1", "AWS2", "AWQ1", "AWQ2", "AWQ3"]
DEFAULT_AWSQ_QUERY = ["AWS1", "AWS2", "AWQ1", "AWQ2", "AWQ3"]


def get_quarterly_dates(ref_date: date = None, quarter: int = None, year: int = None):
    """
    Calculate start and end date for a calendar quarter.
    
    If quarter and year are specified, returns exact range for that quarter.
    Otherwise, determines the most recently completed quarter based on ref_date (default today).
    
    Schedule:
    - Month 4 (April)   -> Q1: Jan 01 to Mar 31
    - Month 7 (July)    -> Q2: Apr 01 to Jun 30
    - Month 10 (October)-> Q3: Jul 01 to Sep 30
    - Month 1 (January) -> Q4: Oct 01 to Dec 31 (of previous year)
    """
    if ref_date is None:
        ref_date = date.today()

    if quarter is not None:
        target_year = year if year is not None else ref_date.year
        if quarter == 1:
            return date(target_year, 1, 1), date(target_year, 3, 31)
        elif quarter == 2:
            return date(target_year, 4, 1), date(target_year, 6, 30)
        elif quarter == 3:
            return date(target_year, 7, 1), date(target_year, 9, 30)
        elif quarter == 4:
            return date(target_year, 10, 1), date(target_year, 12, 31)
        else:
            raise ValueError(f"Invalid quarter: {quarter}. Must be 1, 2, 3, or 4.")

    month = ref_date.month
    current_year = ref_date.year

    if month in [1, 2, 3]:
        # Q4 of previous year
        return date(current_year - 1, 10, 1), date(current_year - 1, 12, 31)
    elif month in [4, 5, 6]:
        # Q1 of current year
        return date(current_year, 1, 1), date(current_year, 3, 31)
    elif month in [7, 8, 9]:
        # Q2 of current year
        return date(current_year, 4, 1), date(current_year, 6, 30)
    else:  # [10, 11, 12]
        # Q3 of current year
        return date(current_year, 7, 1), date(current_year, 9, 30)


def run_automated_retrieval(url=DEFAULT_URL, email=DEFAULT_EMAIL, 
                           start_date=None, end_date=None, 
                           quarter=None, year=None,
                           stations=None):
    """
    Execute quarterly data retrieval and save output to new folder DATASET_startdate_enddate.
    """
    if start_date is not None or end_date is not None:
        # Custom explicit date range provided
        if end_date is None:
            end_dt = date.today()
        elif isinstance(end_date, str):
            end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
        else:
            end_dt = end_date

        if start_date is None:
            start_dt = end_dt - timedelta(days=90)
        elif isinstance(start_date, str):
            start_dt = datetime.strptime(start_date, "%Y-%m-%d").date()
        else:
            start_dt = start_date
    else:
        # Default quarterly calendar schedule
        start_dt, end_dt = get_quarterly_dates(ref_date=date.today(), quarter=quarter, year=year)

    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")
    folder_name = f"DATASET_{start_str}_{end_str}"
    
    output_folder_path = os.path.join(script_dir, folder_name)
    os.makedirs(output_folder_path, exist_ok=True)
    
    if stations is None:
        awsq_name_list = DEFAULT_STATIONS
        awsq_list = DEFAULT_AWSQ_QUERY
    else:
        awsq_name_list = stations
        awsq_list = stations

    print("=" * 70)
    print("AUTOMATED QUARTERLY DATA RETRIEVAL INITIALIZED")
    print(f"Time Range     : {start_str} to {end_str}")
    print(f"Target Folder  : {folder_name}")
    print(f"Target Path    : {output_folder_path}")
    print(f"Target Stations: {', '.join(awsq_name_list)}")
    print("=" * 70)

    try:
        retrieve_data(
            url=url,
            email=email,
            awsq_list=awsq_list,
            awsq_name_list=awsq_name_list,
            folder_path=output_folder_path,
            start_date=start_dt,
            end_date=end_dt
        )
        print(f"\n[SUCCESS] Automated retrieval completed. Data saved to folder: {folder_name}")
        return output_folder_path
    except Exception as e:
        print(f"\n[ERROR] Retrieval failed: {e}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automate quarterly AWS/AWQ data retrieval into DATASET_startdate_enddate.")
    parser.add_argument("--url", type=str, default=DEFAULT_URL, help="ZCRA download URL")
    parser.add_argument("--email", type=str, default=DEFAULT_EMAIL, help="User email")
    parser.add_argument("--quarter", type=int, choices=[1, 2, 3, 4], default=None, help="Explicit quarter number (1, 2, 3, or 4)")
    parser.add_argument("--year", type=int, default=None, help="Explicit year for quarter selection (e.g., 2026)")
    parser.add_argument("--end-date", type=str, default=None, help="Custom end date (YYYY-MM-DD)")
    parser.add_argument("--start-date", type=str, default=None, help="Custom start date (YYYY-MM-DD)")
    parser.add_argument("--stations", nargs="+", default=DEFAULT_STATIONS, help="Station list, e.g. AWS1 AWS2 AWQ1 AWQ2 AWQ3")
    
    args = parser.parse_args()
    
    run_automated_retrieval(
        url=args.url,
        email=args.email,
        start_date=args.start_date,
        end_date=args.end_date,
        quarter=args.quarter,
        year=args.year,
        stations=args.stations
    )
