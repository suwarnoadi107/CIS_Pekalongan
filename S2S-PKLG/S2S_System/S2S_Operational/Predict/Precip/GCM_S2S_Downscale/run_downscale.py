"""Downscaling task runner script (Precip).

This module provides the main entry function `run_downscale` which iterates across
GCM models ('KMA', 'JMA', 'ECMWF') and forecast lead steps (1 to 34), invokes preprocessing,
executes deep learning super-resolution downscaling, aggregates steps into Zarr stores,
and performs output retention cleanup.
"""

import logging

from .config import *
from .modul import *
from .data_preprocessing_modul import *
from .data_preprocessing import *
from .srdrn import *
from .downscale import *
from .downscale_deletion import *


def run_downscale(timenow, gcms=None, LATENCY=0):
    """Execute the GCM S2S spatial downscaling pipeline for all target models and lead steps."""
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
    daytime_dt = timenow_dt - timedelta(days=LATENCY)
    daytime_str = daytime_dt.strftime('%Y%m%d')
    target_gcms = gcms or ['KMA', 'JMA', 'ECMWF']

    os.makedirs(LOGS_PATH, exist_ok=True)
    logging.basicConfig(
        filename=f"{LOGS_PATH}/pipeline_{timenow_str}.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s"
    )
    logging.info(f"Starting pipeline for {timenow_dt}")

    try:
        for GCM_NAME in target_gcms:
            existing_zarr = Path(HRES_PATH) / daytime_str / f"{GCM_NAME}.zarr"
            if existing_zarr.exists() and ((existing_zarr / ".zgroup").exists() or (existing_zarr / ".zmetadata").exists()):
                print(f"    [✓] HRES {GCM_NAME:5s} (Precip) terverifikasi -> {existing_zarr.name}")
                continue

            for STEP_MODEL in range(1, 34 + 1):
                dp = DataPreprocessing(
                    INPUT_PATH=PATH_INPUT, HRES_PATH=HRES_PATH, TIME=timenow_dt, DEM_PATH=DEM_PATH,
                    GCM_MODEL_NAME=GCM_NAME, STEP=STEP_MODEL,
                    MEAN_STD_PAR=MEAN_STD_PAR, MEAN_STD_PATH=MEAN_STD_PATH,
                    CONTROL_INCLUDE=CONTROL_INCLUDE, PERTURBED_INCLUDE=PERTURBED_INCLUDE, MEMBER_VALUE=MEMBER_VALUE,
                    LOW_GRID=LOW_GRID, FINE_GRID=FINE_GRID, Z_SCORE_NORM=Z_SCORE, BATCH_SIZE_DATA=BATCH_SIZE_NUM,
                    SEQUENCE_LENGTH=SEQUENCE_LENGTH, AUGMENTATION=AUGMENTATION,
                    TEMPORAL_ENCODE=TEMP_ENCODE, MULTI_VAR=MULTI_VAR, PRECIP_ONLY=NON_VAR_PRECIP,
                    USE_TERRAIN=IS_TERRAIN, LATENCY=LATENCY
                )

                perturbed_xarray, predictor, dem_srtm_60 = dp.PrecipGCMPreprocess()
                if NON_VAR_PRECIP == True:
                    nonprecpredictor = dp.NonPrecipGCMPreprocess(variable_list=VAR_LIST)
                    predictor = dp.PredictorMerge(predictor_array=predictor, non_precip_vars_array=nonprecpredictor)

                if Z_SCORE == True:
                    predictor, dem = dp.DataTransformation(predictor_array=predictor, dem_array=dem_srtm_60)
                else:
                    dem = dem_srtm_60

                predictor_tensor = dp.ArrayToTensor(predictor_array=predictor)

                DownscaleToHRES = DownscaleGCMS2S(
                    MODEL_PATH=MODEL_PATH, MEAN_STD_PATH=MEAN_STD_PATH,
                    PREDICTOR_ARRAY=predictor_tensor, USE_TERRAIN=IS_TERRAIN, DEM_ARRAY=dem,
                    GCM_MODEL_NAME=GCM_NAME, STEP=STEP_MODEL,
                    Z_SCORE=Z_SCORE, IN_CHANNELS=NUM_IN_CHANNELS, OUT_CHANNELS=NUM_OUT_CHANNELS,
                    NUM_RES_BLOCK=NUM_RES_BLOCK, UPSCALE_FACTOR=UPSCALE_FACTOR, PIXEL_SHUFFLE_MODE=PIXEL_SHUFFLE,
                    DEVICE=device
                )
                model_ars = DownscaleToHRES.DefineModel()
                model = DownscaleToHRES.LoadModel(model_ars)
                hres_pred = DownscaleToHRES.PredictDownscale(model)

                if STEP_MODEL == 1:
                    hres_array = hres_pred.copy()
                else:
                    hres_array = np.concatenate([hres_array, hres_pred], axis=1)

                del model, model_ars, DownscaleToHRES, predictor_tensor, predictor

            # Koreksi transposisi sumbu spasial: memindahkan Latitude ke sumbu 2 dan Longitude ke sumbu 3
            hres_array = np.swapaxes(hres_array, -2, -1)

            zarr_path = dp.ArrayToZarr(array=hres_array, save_file=True)
            print(f"    [✓] HRES {GCM_NAME:5s} (Precip) tersimpan -> {Path(zarr_path).name}")
            logging.info(f"The HRES Zarr dataset is saved successfully: {zarr_path}")

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        delfiles = DeleteFiles(RAW_DIR=HRES_PATH, TIME=timenow_dt, RETENTION=RETENTION_DAYS)
        delfiles.delete_files()
        delfiles.delete_folder()

    except Exception as e:
        logging.error(f"Pipeline failed: {str(e)}", exc_info=True)
        raise e
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
