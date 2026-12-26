"""Data pulling workflow orchestration module.

This module provides the main entry function `run_pulling` which iterates through all target
meteorological variables ('PRECIP', 'SRDS', 'T2M', 'D2M'), downloads forecast GRIB files from CDS API,
processes them into unified NetCDF datasets, and cleans up raw files according to retention policy.
"""

import os
from pathlib import Path
from datetime import datetime, date
import polars as pl

try:
    from .gcms2s_data_pulling import data_pulling as DataPuller
    from .gcms2s_preprocessing import preprocess as Preprocess
    from .gcms2s_grib_deletion import DeleteFiles
    from .config import *
except ImportError:
    from gcms2s_data_pulling import data_pulling as DataPuller
    from gcms2s_preprocessing import preprocess as Preprocess
    from gcms2s_grib_deletion import DeleteFiles
    from config import *

import logging

def run_pulling(timenow):
    """Execute the end-to-end GCM S2S data pulling, preprocessing, and cleanup pipeline.

    Parameters:
        timenow (str or datetime): Forecast execution reference datetime.

    Raises:
        Exception: Re-raises any error encountered during pulling, preprocessing, or cleanup.
    """
    if isinstance(timenow, datetime):
        timenow_dt = timenow
    elif isinstance(timenow, date):
        timenow_dt = datetime.combine(timenow, datetime.min.time())
    else:
        try:
            timenow_dt = datetime.strptime(str(timenow).strip(), '%Y%m%d')
        except ValueError:
            timenow_dt = datetime.fromisoformat(str(timenow).strip())

    timenow_str = timenow_dt.strftime('%Y%m%d')

    os.makedirs(LOGS_PATH, exist_ok=True)
    logging.basicConfig(
        filename=f"{LOGS_PATH}/pipeline_{timenow_str}.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s"
    )
    
    logging.info(f"Starting pipeline for {timenow_dt}")


    try:
        varlist = ['PRECIP', 'SRDS', 'T2M', 'D2M']
        for var in varlist:
            # 1. Pull Data
            puller = DataPuller(RAW_DIR=RAW_DIR, TIME=timenow, API_URL=API_URL, 
                                KEY_API=KEY_API, EMAIL_API=EMAIL_API, 
                                LEVEL=LEVEL_VAR_SURFACE, AREA=AREA, LATENCY=LATENCY_PULLING_DAYS)
            puller.pull_the_data(var=var)
            logging.info(f"{var} data pulling successful")

            # 2. Preprocess
            processor = Preprocess(RAW_DIR=RAW_DIR, PROC_DIR=PROC_DIR, TIME=timenow, LATENCY=LATENCY_PULLING_DAYS)
            processor.grip_to_netcdf(VAR=var)
            processor.merge_netcdf(VAR=var)
            logging.info(f"{var} data preprocessing successful")

            # 3. Cleanup
            deleter = DeleteFiles(RAW_DIR=RAW_DIR, TIME=timenow)
            deleter.delete_files()
            deleter.delete_folder()
            logging.info("Cleanup successful")

    except Exception as e:
        logging.error(f"Pipeline failed: {str(e)}", exc_info=True)
        raise e



