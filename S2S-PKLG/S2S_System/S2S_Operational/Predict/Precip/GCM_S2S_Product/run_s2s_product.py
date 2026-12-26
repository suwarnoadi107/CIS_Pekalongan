"""Product generation runner script for GCM S2S outputs (Precip).

This module computes ensemble statistics (mean, std, min, max, median; Opsi B)
across individual GCMs ('ECMWF', 'KMA', 'JMA') and multi-model ensembles ('ALL'),
saves directly into a single master Zarr store per variable (incrementally appended daily),
and extracts nearest-gridpoint station values into CSV format.
"""

import os
import sys
import logging
from pathlib import Path
from datetime import datetime, date, timedelta
import polars as pl
import xarray as xr

from .modul import *
from .config import *
from .product_deletion import *

_ops_dir = str(Path(__file__).resolve().parents[3])
if _ops_dir not in sys.path:
    sys.path.insert(0, _ops_dir)
from zarr_storage import (
    process_operational_product,
    get_master_zarr_path,
    SHARED_DOWNSCALE_DS_CACHE,
)


def create_s2s_product(timenow, thresholds=None, LATENCY=0):
    """Generate statistical product in Zarr format and point-location CSV summaries from downscaled HRES datasets."""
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
    logging.info(f"Starting product pipeline for {timenow_dt}")

    if os.path.exists(f"{PATH_INPUT}/{timenow_str}"):
        daytime = timenow_dt
    else:
        daytime = (timenow_dt - timedelta(days=LATENCY))
    daytime_str = daytime.strftime('%Y%m%d')

    savepath = PRODUCT_PATH
    os.makedirs(savepath, exist_ok=True)
    filepath = f"{PATH_INPUT}/{daytime_str}"

    try:
        loaded_datasets = {}

        for GCM_NAME in ['ECMWF', 'KMA', 'JMA']:
            zarr_file = str(Path(filepath) / f"{GCM_NAME}.zarr")
            nc_file = str(Path(filepath) / f"{GCM_NAME}.nc")
            if zarr_file in SHARED_DOWNSCALE_DS_CACHE:
                loaded_datasets[GCM_NAME] = SHARED_DOWNSCALE_DS_CACHE[zarr_file]
            elif os.path.exists(zarr_file):
                try:
                    ds = xr.open_zarr(zarr_file, consolidated=False)
                    loaded_datasets[GCM_NAME] = ds
                except Exception as ex:
                    logging.error(f"Gagal membuka Zarr {zarr_file}: {ex}")
            elif os.path.exists(nc_file):
                try:
                    ds = xr.open_dataset(nc_file, engine='netcdf4')
                    loaded_datasets[GCM_NAME] = ds
                except Exception as ex:
                    logging.error(f"Gagal membuka NetCDF {nc_file}: {ex}")
            else:
                logging.warning(f"File {GCM_NAME}.zarr/.nc tidak ditemukan di {filepath}")

        if not loaded_datasets:
            logging.warning("Tidak ada model GCM yang berhasil dimuat untuk produk operasional.")
            return None

        is_precip = globals().get('IS_PRECIP', False)
        var_name = globals().get('VAR_KEY', 'precip')
        curr_var = globals().get('VAR_NAME', 'Precip')
        thresh = thresholds if thresholds is not None else globals().get('THRESHOLD_PROB', None)

        master_zarr = get_master_zarr_path(curr_var)
        day_ds, z_path = process_operational_product(
            loaded_datasets=loaded_datasets,
            var_name=var_name,
            reference_dt=daytime,
            is_precip=is_precip,
            thresholds=thresh if is_precip else None,
            master_zarr_path=master_zarr,
            local_extraction_csv=LOCAL_EXTRACTION,
            csv_output_dir=savepath
        )
        print(f"    [✓] Operational Product ({curr_var}) tersimpan ke master Zarr: {z_path.name}")
        logging.info(f"Produk operasional Zarr terpadu sukses diperbarui: {z_path}")

        delfiles = DeleteFiles(RAW_DIR=PRODUCT_PATH, TIME=timenow_dt, RETENTION=RETENTION_DAYS)
        delfiles.delete_files()
        delfiles.delete_folder()
        return z_path

    except Exception as e:
        logging.error(f"Pipeline failed: {str(e)}", exc_info=True)
        raise e
