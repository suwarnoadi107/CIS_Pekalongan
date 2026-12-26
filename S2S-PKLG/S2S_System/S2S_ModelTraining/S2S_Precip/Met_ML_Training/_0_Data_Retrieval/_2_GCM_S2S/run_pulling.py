"""Monthly GCM S2S data pulling, preprocessing, and master dataset updating workflow execution.

This module provides the main entry function `run_pulling` which iterates through target
meteorological variables ('PRECIP', 'SRDS', 'T2M', 'D2M') for a target month (or day subset),
downloads monthly GRIB forecasts from CDS API directly to `_DATA_GCM_S2S/RAW/<YYYYMM>_<VAR>_<MODEL>_<TYPE>.grib`,
processes and merges them into the master cumulative NetCDF files in `_DATA_GCM_S2S/PROCESSED/<VAR>_<TYPE>_<MODEL>.nc`,
and cleans up temporary raw GRIB files.
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime, date
from typing import Optional, Union, List

try:
    from .config import (
        RAW_DIR,
        PROC_DIR,
        LOGS_PATH,
        API_URL,
        KEY_API,
        EMAIL_API,
        LEVEL_VAR_SURFACE,
        AREA,
        DEFAULT_VARIABLES,
        DEFAULT_MODELS,
        START_DATE,
        START_DATE_STR,
    )
    from .gcms2s_data_pulling import data_pulling as DataPuller
    from .gcms2s_preprocessing import preprocess as Preprocess
    from .gcms2s_grib_deletion import DeleteFiles
except ImportError:
    from config import (
        RAW_DIR,
        PROC_DIR,
        LOGS_PATH,
        API_URL,
        KEY_API,
        EMAIL_API,
        LEVEL_VAR_SURFACE,
        AREA,
        DEFAULT_VARIABLES,
        DEFAULT_MODELS,
        START_DATE,
        START_DATE_STR,
    )
    from gcms2s_data_pulling import data_pulling as DataPuller
    from gcms2s_preprocessing import preprocess as Preprocess
    from gcms2s_grib_deletion import DeleteFiles


def run_pulling(
    year: Optional[int] = None,
    month: Optional[int] = None,
    days: Optional[List[Union[int, str]]] = None,
    target_date: Optional[Union[str, date, datetime]] = None,
    variables: Optional[List[str]] = None,
    models: Optional[List[str]] = None,
    raw_dir: Optional[Union[str, Path]] = None,
    proc_dir: Optional[Union[str, Path]] = None,
    keep_grib: bool = False,
) -> bool:
    """Execute the end-to-end GCM S2S pulling, preprocessing, and cleanup for a target month/days.

    Parameters:
        year (int, optional): Target year (e.g. 2025).
        month (int, optional): Target month (e.g. 10).
        days (list of int/str, optional): Target day subset in month (e.g. ['01', '02', '03']).
        target_date (str, date, datetime, optional): Target date fallback if year/month not passed.
        variables (list of str, optional): Variables to process. Defaults to ['PRECIP', 'SRDS', 'T2M', 'D2M'].
        models (list of str, optional): Models to retrieve. Defaults to ['JMA', 'KMA', 'ECMWF'].
        raw_dir (str or Path, optional): Custom RAW storage directory.
        proc_dir (str or Path, optional): Custom PROCESSED storage directory.
        keep_grib (bool, optional): Whether to keep raw GRIB files after merging. Defaults to False.

    Returns:
        bool: True if pipeline completed successfully for all variables in the monthly chunk.
    """
    if year is not None and month is not None:
        t_year = int(year)
        t_month = int(month)
    elif target_date is not None:
        if isinstance(target_date, datetime):
            td = target_date.date()
        elif isinstance(target_date, date):
            td = target_date
        else:
            try:
                td = datetime.strptime(str(target_date).strip(), '%Y-%m-%d').date()
            except ValueError:
                td = datetime.strptime(str(target_date).strip(), '%Y%m%d').date()
        t_year = td.year
        t_month = td.month
        if days is None:
            days = [td.day]
    elif START_DATE is not None:
        t_year = START_DATE.year
        t_month = START_DATE.month
    else:
        today = date.today()
        t_year = today.year
        t_month = today.month

    r_dir = str(raw_dir or RAW_DIR)
    p_dir = str(proc_dir or PROC_DIR)
    varlist = variables or DEFAULT_VARIABLES
    target_models = models or DEFAULT_MODELS

    month_str = f"{t_year}{t_month:02d}"

    os.makedirs(LOGS_PATH, exist_ok=True)
    log_file = f"{LOGS_PATH}/gcm_s2s_retrieval_{month_str}.log"
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s"
    )

    day_info = f"Days: {days}" if days is not None else "All days in month"
    print("=" * 60)
    print(f"  GCM S2S MONTHLY RETRIEVAL & PREPROCESSING PIPELINE")
    print(f"  Target Month   : {month_str} ({t_year}-{t_month:02d}, {day_info})")
    print(f"  Variables      : {varlist}")
    print(f"  Models         : {target_models}")
    print(f"  RAW Storage    : {r_dir}/{month_str}_*.grib")
    print(f"  PROCESSED NC   : {p_dir}/<var>_<type>_<model>.nc")
    print("=" * 60)

    logging.info(f"Starting GCM S2S retrieval for {month_str}")

    success_all = True

    for var in varlist:
        try:
            print(f"\n--- [1/3] Downloading {var} monthly GRIB forecasts for {month_str} ---")
            puller = DataPuller(
                RAW_DIR=r_dir,
                YEAR=t_year,
                MONTH=t_month,
                DAYS=days,
                API_URL=API_URL,
                KEY_API=KEY_API,
                EMAIL_API=EMAIL_API,
                LEVEL=LEVEL_VAR_SURFACE,
                AREA=AREA
            )
            puller.pull_the_data(var=var, models=target_models)
            logging.info(f"{var} monthly pulling successful for {month_str}")

            print(f"--- [2/3] Preprocessing and merging {var} into master NetCDF ---")
            processor = Preprocess(
                RAW_DIR=r_dir,
                PROC_DIR=p_dir,
                YEAR=t_year,
                MONTH=t_month
            )
            processor.grip_to_netcdf(VAR=var)
            processor.merge_netcdf(VAR=var, models=target_models)
            logging.info(f"{var} monthly preprocessing & merging successful for {month_str}")

            if not keep_grib:
                print(f"--- [3/3] Cleaning up temporary raw files for {var} ({month_str}) ---")
                deleter = DeleteFiles(RAW_DIR=r_dir, YEAR=t_year, MONTH=t_month)
                deleter.delete_files(var=var)

        except Exception as e:
            logging.error(f"Failed processing {var} for {month_str}: {e}", exc_info=True)
            print(f"[ERROR] Failed processing {var} for {month_str}: {e}")
            success_all = False

    if success_all:
        print(f"\n[✓] GCM S2S monthly pipeline finished successfully for: {month_str}")
    else:
        print(f"\n[!] GCM S2S monthly pipeline encountered errors for: {month_str}")

    return success_all


def main():
    parser = argparse.ArgumentParser(description="Met_ML GCM S2S Monthly Retrieval & Preprocessing CLI")
    parser.add_argument("--year", type=int, default=None, help="Target year (e.g. 2025)")
    parser.add_argument("--month", type=int, default=None, help="Target month (1-12)")
    parser.add_argument("--days", nargs="+", default=None, help="Target days in month (e.g. 01 02 03)")
    parser.add_argument("--date", type=str, default=None, help="Single target date (YYYY-MM-DD)")
    parser.add_argument("--vars", nargs="+", default=None, help="Target variables ('PRECIP', 'SRDS', 'T2M', 'D2M')")
    parser.add_argument("--models", nargs="+", default=None, help="Target models ('JMA', 'KMA', 'ECMWF')")
    parser.add_argument("--raw-dir", type=str, default=None, help="Custom RAW data directory")
    parser.add_argument("--proc-dir", type=str, default=None, help="Custom PROCESSED NetCDF directory")
    parser.add_argument("--keep-grib", action="store_true", help="Keep raw GRIB files instead of deleting after conversion")

    args = parser.parse_args()

    run_pulling(
        year=args.year,
        month=args.month,
        days=args.days,
        target_date=args.date,
        variables=args.vars,
        models=args.models,
        raw_dir=args.raw_dir,
        proc_dir=args.proc_dir,
        keep_grib=args.keep_grib
    )


if __name__ == "__main__":
    main()
