import matplotlib
matplotlib.use('Agg')
from modul import *
from config import *
from data_preprocessing_modul import *
from data_preprocessing import *
from srdrn import *
from metrics_evaluation import *
from evaluation import *

def main(
    gcm_list: Optional[List[str]] = None,
    step_range: Optional[Tuple[int, int]] = None,
    epochs: Optional[int] = None,
    patience: Optional[int] = None,
    force: bool = False
):
    try:
        import sys
        from pathlib import Path
        _root = Path(__file__).resolve().parent.parent
        if str(_root) not in sys.path:
            sys.path.insert(0, str(_root))
        from cache_cleaner import clean_pre_execution_cache
        clean_pre_execution_cache(verbose=True, clean_cuda=True)
    except Exception:
        pass

    target_gcms = gcm_list if gcm_list is not None else ['KMA', 'JMA', 'ECMWF']
    start_step, end_step = step_range if step_range is not None else (1, 34)
    num_epochs = epochs if epochs is not None else EPOCH_NUMBER
    patience_val = patience if patience is not None else PATIENCE

    for GCM_NAME in target_gcms:

        for STEP_MODEL in range(start_step, end_step + 1):

            NAME_FILE_MODEL = os.path.join(BASE_MOD_PATH, f"srdrn_{GCM_NAME}_{STEP_MODEL}.pth")
            EVAL_FILE_MODEL = os.path.join(BASE_MOD_PATH, f"metrics_{GCM_NAME}_{STEP_MODEL}.xlsx")

            if (not force) and (os.path.exists(NAME_FILE_MODEL)) and (os.path.exists(EVAL_FILE_MODEL)):
                print(f"\n{GCM_NAME} in STEP {STEP_MODEL} has been trained and evaluated.\n")
                continue
            else:
                effective_batch_size = BATCH_SIZE_ECMWF if GCM_NAME.upper() == 'ECMWF' else BATCH_SIZE_NUM
                dp = DataPreprocessing(BASE_DATA_PATH=BASE_DATA_PATH, BASE_VIZ_PATH=BASE_VIZ_PATH, BASE_LOADER_PATH=BASE_LOADER_PATH, NORM_PATH=BASE_MST_PATH, GCM_FOLDER=GCM_FOLDER,
                                        BLEND_GT_RESULT_POINT=pekalongan_interpolasi, BLEND_GT_RESULT_GRID=pekalongan_blending_grid, DEM_GRID=pekalongan_dem,
                                        GCM_MODEL_NAME=GCM_NAME, STEP=STEP_MODEL,
                                        CONTROL_INCLUDE=CONTROL_INCLUDE, PERTURBED_INCLUDE=PERTURBED_INCLUDE, MEMBER_VALUE=MEMBER_VALUE,
                                        LOW_GRID=LOW_GRID, FINE_GRID=FINE_GRID, Z_SCORE_NORM=Z_SCORE, BATCH_SIZE_DATA=effective_batch_size,
                                        SEQUENCE_LENGTH=SEQUENCE_LENGTH, AUGMENTATION=AUGMENTATION,
                                        TEMPORAL_ENCODE=TEMP_ENCODE, MULTI_VAR=MULTI_VAR, PRECIP_ONLY=NON_VAR_PRECIP,
                                        USE_TERRAIN=IS_TERRAIN, DAY_SKIP=DAY_SKIP)
                            
                null_indices, non_null_indices = dp.IdentifyNaNIndices()
                ta, precta, predictantr = dp.PredictantPreprocess(null_indices=null_indices)
                
                date_encode = dp.ArrayTemporalEncode(ta=ta, null_indices=null_indices)
                dem_regrid = dp.DEMPreprocess(ta=ta)
                
                xarray_control, predictant, predictor, dem_srtm_60 = dp.PrecipGCMPreprocess(precta=precta, predictantr=predictantr, 
                                                                                        date_encode=date_encode, dem_regrid=dem_regrid, null_indices=null_indices)
                G = SRDRN(
                    in_channels=NUM_IN_CHANNELS, out_channels=NUM_OUT_CHANNELS,
                    step_range=STEP_MODEL, num_res_blocks=16, upscale_factors=UPSCALE_FACTOR,
                    pixel_shuffle_mode=PIXEL_SHUFFLE, use_terrain=IS_TERRAIN
                ) 

                loader_file = os.path.join(BASE_LOADER_PATH, f"Loader_{GCM_NAME}_{STEP_MODEL}.pt")
                if (os.path.exists(NAME_FILE_MODEL)) and (not os.path.exists(EVAL_FILE_MODEL)) and (os.path.exists(loader_file)):
                    print(f"\n{GCM_NAME} in STEP {STEP_MODEL} has been trained, but it will be evaluated first.\n")
                    train_loader, val_loader = dp.DataLoaderPreps()
                    G = G.to(device); G.load_state_dict(torch.load(NAME_FILE_MODEL, map_location=device, weights_only=True))

                else:                  
                    print(f"\n{GCM_NAME} in STEP {STEP_MODEL} will be trained and evaluated.\n")
                    dp.SampleInputVisualization(predictor=predictor, idx_nn=10, non_null_indices=non_null_indices)
                    
                    if NON_VAR_PRECIP == True:
                        nonprecpredictor = dp.NonPrecipGCMPreprocess(variable_list=VAR_LIST, precta=precta, predictantr=predictantr, 
                                                                    date_encode=date_encode, dem_regrid=dem_regrid, null_indices=null_indices)
                        nonprecpredictor = dp.NonPrecipTransformation(non_precip_vars_array=nonprecpredictor)
                        predictor = dp.PredictorMerge(predictor_array=predictor, non_precip_vars_array=nonprecpredictor)

                    predictant, predictor = dp.NaNDeletion(predictor=predictor, predictant=predictant)
                    predictant_tensor, predictor_tensor, dem_srtm_60 = dp.PrecipTransformation(predictor=predictor, dem=dem_srtm_60, predictant=predictant)
                    train_idx, val_idx = dp.SplitData(predictor_norm_tensor=predictor_tensor)

                    dp.DataLoaderSave(predictor_norm_tensor=predictor_tensor, predictant_norm_tensor=predictant_tensor, dem=dem_srtm_60,
                                                                train_idx=train_idx, val_idx=val_idx)
                    train_loader, val_loader = dp.DataLoaderPreps()

                    range_value_data = np.abs(predictant_tensor.min() - predictant_tensor.max())
                    print(f'Start to train model for {GCM_NAME} in timestep {STEP_MODEL}')
                    G, history = train_srdrn(
                        model=G,
                        train_loader=train_loader, val_loader=val_loader, is_terrain=IS_TERRAIN,
                        num_epochs=num_epochs, patience=patience_val, lr=LR_RATE, loss_function=LOSS_FUNCTION,
                        range_value_data=range_value_data,
                        device=device
                    )

                    now = datetime.now(); timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    torch.save(G.state_dict(), NAME_FILE_MODEL)

                    # Konversi dictionary history ke DataFrame
                    actual_epochs = len(history["train_loss"])

                    df_log = pl.DataFrame({
                        "epoch": list(range(1, actual_epochs + 1)),
                        "train_loss": history["train_loss"],
                        "val_loss": history["val_loss"],
                        "epoch_time": history["epoch_time"]
                    })

                    # Save in CSV
                    log_filename = os.path.join(BASE_MOD_PATH, f"log_train_srdrn_{GCM_NAME}_{STEP_MODEL}.csv")
                    df_log.write_csv(log_filename)
                    print(f"Log berhasil disimpan ke {log_filename}")

                    # Plot the training history
                    hist_train_pictname = os.path.join(BASE_MOD_PATH, f"hist_train_srdrn_{GCM_NAME}_{STEP_MODEL}.png")
                    plot_training_results(df=df_log, epoch='epoch', train_loss='train_loss', val_loss='val_loss', 
                                        directory_path=hist_train_pictname)

                # Evaluation
                norm_file = os.path.join(BASE_MST_PATH, f"Wind_{GCM_NAME}_{STEP_MODEL}.csv")
                if not os.path.exists(norm_file):
                    norm_file = os.path.join(BASE_MST_PATH, f"Tmin_{GCM_NAME}_{STEP_MODEL}.csv")
                if not os.path.exists(norm_file):
                    norm_file = os.path.join(BASE_MST_PATH, f"Tavg_{GCM_NAME}_{STEP_MODEL}.csv")
                if not os.path.exists(norm_file):
                    norm_file = os.path.join(BASE_MST_PATH, f"Precip_{GCM_NAME}_{STEP_MODEL}.csv")
                rv = ResultVisualization(MODEL=G, VAL_LOADER=val_loader, PRECIP_NORM_FILE=norm_file,
                                        XARRAY_INPUT=xarray_control, XARRAY_TARGET=ta,
                                        BASE_VIZ_PATH=BASE_VIZ_PATH, BASE_MODEL_PATH=BASE_MOD_PATH, 
                                        GCM_MODEL=GCM_NAME, STEP=STEP_MODEL,
                                        Z_SCORE_NORM=Z_SCORE, USE_TERRAIN=IS_TERRAIN, DEVICE=device)
                lr_img, hr_img, sr_img, consolidated_predictions, consolidated_ground_truth = rv.PredictData()
                rv.VisualizeResult(); rv.PlotLineR2()
                rv.CalculateMetrics()

                for _v in ['predictor', 'predictant', 'predictor_tensor', 'predictant_tensor', 'train_loader', 'val_loader', 'G']:
                    if _v in locals():
                        try:
                            del locals()[_v]
                        except Exception:
                            pass
            reset_memory()

    # Auto-promote trained models to S2S_Ops/GCM_S2S_Downscale/Model/
    ops_model_dir = PROJECT_ROOT / "S2S_Ops" / "GCM_S2S_Downscale" / "Model"
    os.makedirs(ops_model_dir, exist_ok=True)
    promoted_count = 0
    for pth_file in Path(BASE_MOD_PATH).glob("*.pth"):
        target_pth = ops_model_dir / pth_file.name
        try:
            if target_pth.exists() or target_pth.is_symlink():
                target_pth.unlink()
            os.symlink(pth_file, target_pth)
            promoted_count += 1
        except Exception:
            shutil.copy2(pth_file, target_pth)
            promoted_count += 1
    if promoted_count > 0:
        print(f"[✓] Auto-Promote: {promoted_count} DL model weights successfully promoted to {ops_model_dir.name}/")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SRDRN Deep Learning Training Pipeline for S2S Tavg")
    parser.add_argument("--gcms", nargs="+", default=None, help="Target GCMs: KMA JMA ECMWF (default: all)")
    parser.add_argument("--start-step", type=int, default=1, help="Start lead step (default: 1)")
    parser.add_argument("--end-step", type=int, default=34, help="End lead step (default: 34)")
    parser.add_argument("--epochs", type=int, default=None, help="Max epochs override")
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience override")
    parser.add_argument("--force", action="store_true", help="Force retrain and overwrite existing models")

    args = parser.parse_args()

    main(
        gcm_list=args.gcms,
        step_range=(args.start_step, args.end_step),
        epochs=args.epochs,
        patience=args.patience,
        force=args.force
    )