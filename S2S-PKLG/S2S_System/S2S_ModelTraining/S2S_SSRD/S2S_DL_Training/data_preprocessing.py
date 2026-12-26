import sys
from pathlib import Path
from typing import Union, Optional, Tuple, List, Dict
import numpy as np
import pandas as pd
import polars as pl
import xarray as xr
import torch

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
SYSTEM_ROOT = CURRENT_DIR.parent.parent.parent
if str(SYSTEM_ROOT) not in sys.path:
    sys.path.insert(0, str(SYSTEM_ROOT))

try:
    from training_timeline_policy import get_training_cutoff_date
except Exception:
    def get_training_cutoff_date():
        _today = pd.Timestamp.now()
        return f"{_today.year - 1}-12-31" if 1 <= _today.month <= 6 else f"{_today.year}-06-30"


try:
    from .modul import *
    from .config import *
    from .data_preprocessing_modul import *
except (ImportError, ValueError):
    from modul import *
    from config import *
    from data_preprocessing_modul import *


def resolve_dl_path(base_dir: Union[str, Path], filename: str) -> Path:
    # 1. If filename is already absolute or exists
    p_direct = Path(filename)
    if p_direct.exists():
        return p_direct
    # 2. Check base_dir / filename
    p = Path(base_dir) / filename
    if p.exists():
        return p
    # 3. Check well-known directories in new pipeline
    candidate_folders = [
        Path(base_dir),
        PKLG_DATA_DIR,
        GCM_PROCESSED_DIR,
        TOPO_DIR,
        V0_DATASET_DIR,
        CURRENT_DIR
    ]
    for d in candidate_folders:
        cand = d / filename
        if cand.exists():
            return cand
        for ext in [".zarr", ".nc", ".parquet", ".csv", ".tif"]:
            cand_ext = (d / filename).with_suffix(ext)
            if cand_ext.exists():
                return cand_ext
            cand_raw = d / f"{filename}{ext}"
            if cand_raw.exists():
                return cand_raw
    return p


def open_dl_dataset(filepath: Union[str, Path], decode_times: bool = True) -> xr.Dataset:
    p = Path(filepath)
    if not p.exists():
        for ext in [".zarr", ".nc"]:
            if p.with_suffix(ext).exists():
                p = p.with_suffix(ext)
                break
    if str(p).endswith(".zarr") or p.is_dir():
        return xr.open_zarr(str(p), consolidated=True, decode_times=decode_times)
    return xr.open_dataset(str(p), decode_times=decode_times)


class DataPreprocessing():
  def __init__(self, BASE_DATA_PATH, BASE_VIZ_PATH, BASE_LOADER_PATH, NORM_PATH, GCM_FOLDER,
               BLEND_GT_RESULT_POINT, BLEND_GT_RESULT_GRID, DEM_GRID,
               GCM_MODEL_NAME, STEP,
               CONTROL_INCLUDE, PERTURBED_INCLUDE, MEMBER_VALUE,
               LOW_GRID, FINE_GRID, Z_SCORE_NORM, BATCH_SIZE_DATA, AUGMENTATION,
               SEQUENCE_LENGTH, TEMPORAL_ENCODE, MULTI_VAR, PRECIP_ONLY,
               USE_TERRAIN, DAY_SKIP, primary_var: Optional[str] = None):
    
    self.base_data_path = BASE_DATA_PATH 
    self.base_viz_path = BASE_VIZ_PATH
    self.base_loader_path = BASE_LOADER_PATH
    self.normalize_path = NORM_PATH
    self.gcm_folder = GCM_FOLDER
    
    self.blend_gt_result_point = BLEND_GT_RESULT_POINT
    self.blend_gt_result_grid = BLEND_GT_RESULT_GRID
    self.dem_data = DEM_GRID

    self.gcm_model_name = GCM_MODEL_NAME
    self.step_range = STEP
    self.primary_var = primary_var or (PRIMARY_VAR if 'PRIMARY_VAR' in globals() else 't2m')

    self.inc_control = CONTROL_INCLUDE
    self.inc_perturbed = PERTURBED_INCLUDE
    self.member_value = MEMBER_VALUE

    self.dim_target = LOW_GRID
    self.dim_targeta = FINE_GRID
    self.z_score = Z_SCORE_NORM
    self.batch_size_num = BATCH_SIZE_DATA
    self.augment_data_do = AUGMENTATION

    self.sequence_length = SEQUENCE_LENGTH
    self.temp_encode = TEMPORAL_ENCODE
    self.multi_var = MULTI_VAR
    self.non_var_precip = PRECIP_ONLY

    self.is_terrain = USE_TERRAIN
    self.day_cut = DAY_SKIP
 
  # 1. NaN Index
  ###########################
  def IdentifyNaNIndices(self):
    grid_path = resolve_dl_path(self.base_data_path, self.blend_gt_result_grid)
    target_path = resolve_dl_path(self.base_data_path, self.blend_gt_result_point)

    null_date_set = set()
    null_prec_corr_indices = []
    non_null_prec_corr_indices = []

    # 1. Periksa NaN langsung dari NetCDF Ground Truth Grid
    if grid_path.exists():
        ta_ds = open_dl_dataset(grid_path)
        ta_dates = pd.to_datetime(ta_ds['Date'].values)
        corr_var_name = 'srds_corr' if 'srds_corr' in ta_ds else ('ssrd_corr' if 'ssrd_corr' in ta_ds else ('ws_corr' if 'ws_corr' in ta_ds else ('prec_corr' if 'prec_corr' in ta_ds else list(ta_ds.data_vars.keys())[0])))
        corr_vals = ta_ds[corr_var_name].values
        nan_mask = np.isnan(corr_vals).any(axis=(1, 2))
        null_prec_corr_indices = np.where(nan_mask)[0].tolist()
        non_null_prec_corr_indices = np.where(~nan_mask)[0].tolist()
        null_date_set.update(ta_dates[nan_mask].strftime('%Y-%m-%d'))
        ta_ds.close()

    # 2. Periksa NaN dari blend.parquet jika tersedia
    if target_path.exists():
        try:
            df = pl.read_parquet(target_path) if target_path.suffix == ".parquet" else pl.read_csv(target_path)
            if 'Method' in df.columns:
                # Filter dinamis mengikuti active_production_method dari eksplorasi terbaik
                cfg_p = Path(__file__).resolve().parents[1] / 'Met_ML_Training' / '_3_Precip_HRES_PKLG' / '_1_Error_Interpolation' / 'best_interpolation_config.json'
                active_m = 'IDW Orde 1'
                if cfg_p.exists():
                    try:
                        import json
                        with open(cfg_p) as f_cfg:
                            active_m = json.load(f_cfg).get('active_production_method', 'IDW Orde 1')
                    except Exception:
                        pass
                if active_m in df['Method'].unique().to_list():
                    df = df.filter(pl.col('Method') == active_m)
            date_col = 'Date' if 'Date' in df.columns else 'date'
            corr_col = 'ws_corr' if 'ws_corr' in df.columns else ('prec_corr' if 'prec_corr' in df.columns else ('CH CORRECTED' if 'CH CORRECTED' in df.columns else 'blend_precip_mm'))
            if date_col in df.columns and corr_col in df.columns:
                null_df = df.filter(pl.col(corr_col).is_null())
                if len(null_df) > 0:
                    null_date_set.update(null_df.select(pl.col(date_col).cast(pl.Utf8).str.slice(0, 10)).to_series().to_list())
        except Exception:
            pass

    self.null_date_set = null_date_set
    self.null_indices = null_prec_corr_indices
    self.non_null_indices = non_null_prec_corr_indices

    print(f"Total Tanggal HRES: {len(null_prec_corr_indices) + len(non_null_prec_corr_indices)}")
    print(f"Indices of null ground truth values: {len(null_prec_corr_indices)}")
    print(f"Indices of non-null ground truth values: {len(non_null_prec_corr_indices)}")

    return null_prec_corr_indices, non_null_prec_corr_indices

  # 2. Data Target
  ###########################
  def PredictantPreprocess(self, null_indices=None):
    grid_path = resolve_dl_path(self.base_data_path, self.blend_gt_result_grid)
    ta = open_dl_dataset(grid_path)
    ta = ta.transpose('Date', 'lat', 'lon')
    corr_col = 'srds_corr' if 'srds_corr' in ta else ('ssrd_corr' if 'ssrd_corr' in ta else ('ws_corr' if 'ws_corr' in ta else ('prec_corr' if 'prec_corr' in ta else list(ta.data_vars.keys())[0])))
    precta = ta[corr_col].values
    precta = precta.reshape([precta.shape[0], 1, precta.shape[1], precta.shape[2]])
    precta = regrid_array(precta, row_index=2, col_index=3, col_target=self.dim_targeta, row_target=self.dim_targeta)

    if self.sequence_length != 1:
      precta = make_sequence_array(precta, sequence_length=1, stride=1)
    predictantr = precta.copy()
    self.ta = ta
    self.precta = precta

    print(f"Longitude: {ta['lon'].values.min()} - {ta['lon'].values.max()} deg")
    print(f"Latitude: {ta['lat'].values.min()} - {ta['lat'].values.max()} deg")

    return ta, precta, predictantr

  # 3. Temporal Array
  ###########################
  def ArrayTemporalEncode(self, ta, null_indices=None):
    if self.temp_encode == True:
      all_dates = ta['Date'].values
      num_dates = len(all_dates)

      orig_lat_dim, orig_lon_dim = ta.sizes['lat'], ta.sizes['lon']
      temp_date_features_orig_res = np.zeros((num_dates, 2, orig_lat_dim, orig_lon_dim), dtype=np.float32)

      for i, date_val in enumerate(all_dates):
        day_of_year = pd.to_datetime(date_val).dayofyear
        sin_time = np.sin(2 * np.pi * day_of_year / 365.25)
        cos_time = np.cos(2 * np.pi * day_of_year / 365.25)
        temp_date_features_orig_res[i, 0, :, :], temp_date_features_orig_res[i, 1, :, :] = sin_time, cos_time

      date_encode = regrid_array(temp_date_features_orig_res, row_index=2, col_index=3, col_target=self.dim_target, row_target=self.dim_target)
      self.date_encode = date_encode
      return date_encode

  # 4. Digital Elevation Model
  ###########################
  def DEMPreprocess(self, ta):
    dem_path = str(resolve_dl_path(self.base_data_path, self.dem_data))

    # Extract bounds from the 'ta' xarray dataset
    min_lon, max_lon = ta['lon'].min().item(), ta['lon'].max().item()
    min_lat, max_lat = ta['lat'].min().item(), ta['lat'].max().item()

    print(f"Extracted geographical bounds from 'ta':")
    print(f"  Min Longitude: {min_lon:.2f}, Max Longitude: {max_lon:.2f}")
    print(f"  Min Latitude: {min_lat:.2f}, Max Latitude: {max_lat:.2f}")

    geometries = [box(min_lon, min_lat, max_lon, max_lat)]
    with rasterio.open(dem_path) as src:
        out_image, out_transform = mask(src, geometries, crop=True)

    print(f"Clipped DEM image shape: {out_image.shape}")
    print(f"Clipped DEM image transform: {out_transform}")

    #out_image[out_image > 3000] = 3000
    #print("Values in out_image greater than 3000 have been replaced with zero.")

    out_image = out_image.reshape(1, 1, out_image.shape[1], out_image.shape[2])
    dem_regrid = regrid_array(out_image, row_index=2, col_index=3, col_target=self.dim_targeta, row_target=self.dim_targeta)
    self.dem_regrid = dem_regrid
   
    return dem_regrid

  # 5. Temporal Alignment Engine
  ###########################
  def ComputeTemporalAlignment(self, co_dataset, var_list=None):
    """
    Menghitung indeks perataan temporal yang valid antara GCM dan Ground Truth HRES Pekalongan.
    Menemukan tanggal inisialisasi GCM yang valid di seluruh variabel (precip, t2m, d2m, srds),
    menambahkan lead_step hari, dan mencocokkan dengan tanggal ground truth HRES tanpa NaN.
    """
    hres_dates = pd.to_datetime(self.ta['Date'].values)
    null_dates = getattr(self, 'null_date_set', set())

    # Standardisasi Siklus Retraining 6-Bulanan (Enforce Strict Cycle Cutoff)
    cutoff_date_str = getattr(self, 'cutoff_date', None)
    if cutoff_date_str is None:
        try:
            from training_timeline_policy import get_training_cutoff_date
            cutoff_date_str = get_training_cutoff_date()
        except Exception:
            _today = pd.Timestamp.now()
            cutoff_date_str = f"{_today.year - 1}-12-31" if 1 <= _today.month <= 6 else f"{_today.year}-06-30"
    
    cutoff_ts = pd.to_datetime(cutoff_date_str) if cutoff_date_str else None
    print(f"[*] Training Timeline Policy: Enforcing Cycle Cutoff Date <= {cutoff_date_str}")

    raw_start_ts = pd.to_datetime('2024-12-01')
    hres_date_to_idx = {
        d.strftime('%Y-%m-%d'): idx
        for idx, d in enumerate(hres_dates)
        if (d.strftime('%Y-%m-%d') not in null_dates) and (d >= raw_start_ts) and (cutoff_ts is None or d <= cutoff_ts)
    }

    # Cari interseksi tanggal inisialisasi GCM (T0) pada seluruh variabel yang diminta
    primary_var = getattr(self, 'primary_var', 't2m')
    gcm_vars_to_check = [primary_var]
    if self.non_var_precip and var_list:
        gcm_vars_to_check.extend([v for v in var_list if v != primary_var])

    common_t0 = None
    for v in gcm_vars_to_check:
        candidates = [v, 't2m'] if v in ['mn2t', 'mx2t', 'tmin', 'tmax', 'ws', 'wind', 'ws_corr'] else [v]
        v_path = None
        for cand_v in candidates:
            p_check = resolve_dl_path(Path(self.base_data_path) / self.gcm_folder, f'{cand_v}_control_{self.gcm_model_name.lower()}')
            if p_check.exists():
                v_path = p_check
                break
        if v_path is None:
            v_path = resolve_dl_path(Path(self.base_data_path) / self.gcm_folder, f'{v}_control_{self.gcm_model_name.lower()}')
        v_ds = open_dl_dataset(v_path)
        v_times = set(pd.to_datetime(v_ds['time'].values).strftime('%Y-%m-%d'))
        common_t0 = v_times if common_t0 is None else common_t0.intersection(v_times)
        v_ds.close()

    common_t0 = sorted(list(common_t0))
    gcm_t0_to_idx = {d: idx for idx, d in enumerate(pd.to_datetime(co_dataset['time'].values).strftime('%Y-%m-%d'))}

    lead_delta = pd.Timedelta(days=self.step_range)
    valid_gcm_idx = []
    valid_hres_idx = []

    for t0_str in common_t0:
        if t0_str in gcm_t0_to_idx:
            t0_dt = pd.to_datetime(t0_str)
            if t0_dt < raw_start_ts:
                continue
            target_dt = t0_dt + lead_delta
            if cutoff_ts is not None and target_dt > cutoff_ts:
                continue
            target_str = target_dt.strftime('%Y-%m-%d')
            if target_str in hres_date_to_idx:
                valid_gcm_idx.append(gcm_t0_to_idx[t0_str])
                valid_hres_idx.append(hres_date_to_idx[target_str])

    self.aligned_gcm_indices = np.array(valid_gcm_idx, dtype=int)
    self.aligned_hres_indices = np.array(valid_hres_idx, dtype=int)
    self.common_gcm_t0 = common_t0
    print(f"[*] Temporal Alignment Complete: {len(self.aligned_gcm_indices)} valid matched pairs for Step {self.step_range}.")
    return self.aligned_gcm_indices, self.aligned_hres_indices

  # 6. Primary GCM Preprocess (t2m for S2S_Tavg / precip for Precipitation)
  ###########################
  def PrecipGCMPreprocess(self, precta, predictantr, date_encode, dem_regrid, null_indices=None):
    select_step = self.step_range - 1
    primary_var = getattr(self, 'primary_var', 't2m')

    if self.inc_control == True:
      primary_candidates = [primary_var, 'mn2t', 'tmin', 'tmax', 'ws', 'wind', 't2m']
      co_path = None
      for p_var in primary_candidates:
          cand_path = resolve_dl_path(Path(self.base_data_path) / self.gcm_folder, f'{p_var}_control_{self.gcm_model_name.lower()}')
          if cand_path.exists():
              co_path = cand_path
              break
      if co_path is None:
          co_path = resolve_dl_path(Path(self.base_data_path) / self.gcm_folder, f'{primary_var}_control_{self.gcm_model_name.lower()}')

      co = open_dl_dataset(co_path)
      if 'longitude' in co.dims or 'longitude' in co.coords:
        co = co.rename({'longitude':'lon', 'latitude':'lat'})
      co = co.sel(lon=slice(106.5, 112.5)); co = co.sel(lat=slice(-3, -11))

      # Lakukan penyelarasan temporal otomatis berbasis tanggal
      self.ComputeTemporalAlignment(co, var_list=VAR_LIST if self.non_var_precip else None)

      # Deteksi nama variabel data di dataset GCM
      var_candidates = [primary_var, 'mn2t', 'tmin', 't2m', 'precip_realtime', 'tp']
      var_key = next((c for c in var_candidates if c in co.data_vars), list(co.data_vars.keys())[0])

      # Regrid only target step and aligned dates (26x speedup)
      precco_step = co[var_key].values[self.aligned_gcm_indices, select_step:select_step+1, :, :]
      precco_step = np.flip(precco_step, axis=2)
      precco_regrida = regrid_array(precco_step, col_target=self.dim_target, row_target=self.dim_target)
      precco_regrid = precco_regrida[:, 0, :, :]
      pepredictant = precta[self.aligned_hres_indices, :, :, :]

      if self.temp_encode == True:
        dadate_encode = date_encode[self.aligned_hres_indices, :, :, :]

      if self.sequence_length != 1:
        precco_sequence = make_sequence_array(precco_regrid, sequence_length=self.sequence_length, stride=1)
      else:
        precco_sequence = precco_regrid.copy()

      if self.multi_var == True:
        precco_sequence = precco_sequence.reshape(precco_sequence.shape[0], 1, precco_sequence.shape[1], precco_sequence.shape[2])
        perturbed_val = np.full_like(precco_sequence, 0)
        precco_sequence = np.concatenate([precco_sequence, perturbed_val], axis=1)

      predictor = precco_sequence.copy()
      predictant = pepredictant.copy()
      if self.temp_encode == True:
        tempray = dadate_encode.copy()

      matched_dates = np.array([
          d.strftime('%Y-%m-%d')
          for d in pd.to_datetime(self.ta['Date'].values[self.aligned_hres_indices])
      ])
      control_dates = matched_dates.copy()

    if self.inc_perturbed == True:
      primary_candidates = [primary_var, 'mn2t', 'tmin', 'tmax', 'ws', 'wind', 't2m']
      pe_path = None
      for p_var in primary_candidates:
          cand_path = resolve_dl_path(Path(self.base_data_path) / self.gcm_folder, f'{p_var}_perturbed_{self.gcm_model_name.lower()}')
          if cand_path.exists():
              pe_path = cand_path
              break
      if pe_path is None:
          pe_path = resolve_dl_path(Path(self.base_data_path) / self.gcm_folder, f'{primary_var}_perturbed_{self.gcm_model_name.lower()}')

      pe = open_dl_dataset(pe_path)
      if 'longitude' in pe.dims or 'longitude' in pe.coords:
        pe = pe.rename({'longitude':'lon', 'latitude':'lat'})
      if self.inc_control and 'co' in locals():
        if np.isnan(pe['lat'].values).any() or np.isnan(pe['lon'].values).any():
          pe = pe.assign_coords(lat=co['lat'].values, lon=co['lon'].values)
      pe = pe.sel(lon=slice(106.5, 112.5)); pe = pe.sel(lat=slice(-3, -11))

      if not hasattr(self, 'aligned_gcm_indices') or self.aligned_gcm_indices is None:
        self.ComputeTemporalAlignment(pe, var_list=VAR_LIST if self.non_var_precip else None)
        matched_dates = np.array([
            d.strftime('%Y-%m-%d')
            for d in pd.to_datetime(self.ta['Date'].values[self.aligned_hres_indices])
        ])

      members = pe.number.values
      if self.member_value is not None:
        members = [self.member_value]
        pe = pe.sel(number=members)

      print(f"[*] Processing {len(members)} perturbed members vectorized...")
      pe_var_key = next((c for c in var_candidates if c in pe.data_vars), list(pe.data_vars.keys())[0])
      pe_step_all = pe[pe_var_key].isel(step=select_step).values
      if pe_step_all.ndim == 3:
        pe_step_all = pe_step_all[np.newaxis, ...]
      pe_step_all = pe_step_all[:, self.aligned_gcm_indices, :, :]
      pe_step_all = np.flip(pe_step_all, axis=2)

      if pe_step_all.shape[2] != self.dim_target or pe_step_all.shape[3] != self.dim_target:
        pe_step_all = regrid_array(pe_step_all, row_index=2, col_index=3, col_target=self.dim_target, row_target=self.dim_target)

      N_mem, N_time, H, W = pe_step_all.shape
      pe_pert_stacked = pe_step_all.reshape(N_mem * N_time, 1, H, W)

      if self.multi_var == True:
        mem_channel = np.repeat(members, N_time).reshape(N_mem * N_time, 1, 1, 1)
        mem_channel_grid = np.broadcast_to(mem_channel, (N_mem * N_time, 1, H, W))
        predictor_pert = np.concatenate([pe_pert_stacked, mem_channel_grid], axis=1)
      else:
        predictor_pert = pe_pert_stacked

      predictant_pert = np.tile(pepredictant, (N_mem, 1, 1, 1))

      if self.temp_encode == True:
        dadate_pert = np.tile(dadate_encode, (N_mem, 1, 1, 1))

      pert_dates = np.tile(matched_dates, N_mem)

      if self.inc_control == True:
        predictor = np.concatenate([predictor, predictor_pert], axis=0)
        predictant = np.concatenate([predictant, predictant_pert], axis=0)
        if self.temp_encode == True:
          tempray = np.concatenate([tempray, dadate_pert], axis=0)
        self.sample_dates = np.concatenate([control_dates, pert_dates], axis=0)
      else:
        predictor = predictor_pert.copy()
        predictant = predictant_pert.copy()
        if self.temp_encode == True:
          tempray = dadate_pert.copy()
        self.sample_dates = pert_dates.copy()
    else:
      self.sample_dates = control_dates.copy()

    if self.temp_encode == True:
      predictor = np.concatenate([predictor, tempray], axis=1)

    member_channel_data = predictor[:, 1, :, :]
    unique_member_values = np.unique(member_channel_data.flatten())
    print(f"Unique values in predictor along axis 1 (member channel): {unique_member_values}")
    print(f' Predictor Shape : ', predictor.shape); print(f' Predictant Shape : ', predictant.shape)

    if self.sequence_length != 1:
      predictant = predictant.reshape(predictant.shape[0], predictant.shape[1], predictant.shape[3], predictant.shape[4])
    else:
      if self.multi_var == False:
        predictant = predictant.reshape(predictant.shape[0], predictant.shape[2], predictant.shape[3])

    print(f'New Predictor Shape : ', predictor.shape)
    print(f'New Predictant Shape : ', predictant.shape)

    if self.is_terrain == True:
      batch_size = predictor.shape[0]
      dem_srtm_60 = np.repeat(dem_regrid, batch_size, axis=0)
      dem_srtm_60 = torch.from_numpy(dem_srtm_60).float()
      print(dem_srtm_60.shape)
    else:
      dem_srtm_60 = None

    return co, predictant, predictor, dem_srtm_60

  # 7. Sample Input Visualization
  ###########################
  def SampleInputVisualization(self, predictor, idx_nn=0, non_null_indices=None):
    idx_to_check = 0
    if self.multi_var == True:
      predictor_array_to_plot = predictor[idx_to_check, 0, :, :]
    else:
      predictor_array_to_plot = predictor[idx_to_check, :, :]

    plt.figure(figsize=(6, 5))
    plt.imshow(predictor_array_to_plot, cmap='viridis', origin='lower')
    plt.colorbar(label='Normalized Value')
    plt.title(f'Predictor Array (First Frame) at index {idx_to_check}')
    plt.xlabel('Longitude Index')
    plt.ylabel('Latitude Index')
    plt.savefig(os.path.join(self.base_viz_path, f'sample_input_{self.gcm_model_name}_{self.step_range}.png'), dpi=300)
    plt.close('all')

  # 8. Non-Precip Array
  ###########################
  def NonPrecipGCMPreprocess(self, variable_list, precta, predictantr, date_encode, dem_regrid, null_indices=None):
    vars = variable_list
    select_step = self.step_range - 1

    for i, var in enumerate(vars):
      co_path = resolve_dl_path(Path(self.base_data_path) / self.gcm_folder, f'{var}_control_{self.gcm_model_name.lower()}')
      co = open_dl_dataset(co_path)
      if 'longitude' in co.dims or 'longitude' in co.coords:
        co = co.rename({'longitude':'lon', 'latitude':'lat'})
      co = co.sel(lon=slice(106.5, 112.5)); co = co.sel(lat=slice(-3, -11))
      # Petakan indeks waktu variabel non-precip ke tanggal common_t0
      var_t0_map = {d: idx for idx, d in enumerate(pd.to_datetime(co['time'].values).strftime('%Y-%m-%d'))}
      var_gcm_indices = np.array([var_t0_map[t0_str] for t0_str in getattr(self, 'common_gcm_t0', []) if t0_str in var_t0_map][:len(self.aligned_gcm_indices)], dtype=int)

      var_candidates = [var, 'precip_realtime', 'tp', 't2m', 'd2m', 'srds']
      var_key = next((c for c in var_candidates if c in co.data_vars), list(co.data_vars.keys())[0])

      varco_step = co[var_key].values[var_gcm_indices, select_step:select_step+1, :, :]
      varco_step = np.flip(varco_step, axis=2)
      varco_regrida = regrid_array(varco_step, col_target=self.dim_target, row_target=self.dim_target)
      varco_regrid = varco_regrida[:, 0, :, :]

      if self.sequence_length != 1:
        varco_sequence = make_sequence_array(varco_regrid, sequence_length=self.sequence_length, stride=1)
      else:
        varco_sequence = varco_regrid.copy()

      if self.multi_var == True:
        varco_sequence = varco_sequence.reshape(varco_sequence.shape[0], 1, varco_sequence.shape[1], varco_sequence.shape[2])

      if i == 0:
        var_additional = varco_sequence.copy()
      else:
        var_additional = np.concatenate([var_additional, varco_sequence], axis=1)

    print("Non-precip control shape:", var_additional.shape)

    if self.inc_perturbed == True:
      pe_additional_list = []
      for i, var in enumerate(vars):
        pe_path = resolve_dl_path(Path(self.base_data_path) / self.gcm_folder, f'{var}_perturbed_{self.gcm_model_name.lower()}')
        pe = open_dl_dataset(pe_path)
        if 'longitude' in pe.dims or 'longitude' in pe.coords:
          pe = pe.rename({'longitude':'lon', 'latitude':'lat'})
        if 'co' in locals():
          if np.isnan(pe['lat'].values).any() or np.isnan(pe['lon'].values).any():
            pe = pe.assign_coords(lat=co['lat'].values, lon=co['lon'].values)
        pe = pe.sel(lon=slice(106.5, 112.5)); pe = pe.sel(lat=slice(-3, -11))

        pe_t0_map = {d: idx for idx, d in enumerate(pd.to_datetime(pe['time'].values).strftime('%Y-%m-%d'))}
        pe_gcm_indices = np.array([pe_t0_map[t0_str] for t0_str in getattr(self, 'common_gcm_t0', []) if t0_str in pe_t0_map][:len(self.aligned_gcm_indices)], dtype=int)

        members = pe.number.values
        if self.member_value is not None:
          members = [self.member_value]
          pe = pe.sel(number=members)

        pe_var_candidates = [var, 'precip_realtime', 'tp', 't2m', 'd2m', 'srds']
        pe_var_key = next((c for c in pe_var_candidates if c in pe.data_vars), list(pe.data_vars.keys())[0])

        pe_var_all = pe[pe_var_key].isel(step=select_step).values
        if pe_var_all.ndim == 3:
          pe_var_all = pe_var_all[np.newaxis, ...]
        pe_var_all = pe_var_all[:, pe_gcm_indices, :, :]
        pe_var_all = np.flip(pe_var_all, axis=2)

        if pe_var_all.shape[2] != self.dim_target or pe_var_all.shape[3] != self.dim_target:
          pe_var_all = regrid_array(pe_var_all, row_index=2, col_index=3, col_target=self.dim_target, row_target=self.dim_target)

        N_mem, N_time, H, W = pe_var_all.shape
        var_pert_stacked = pe_var_all.reshape(N_mem * N_time, 1, H, W)
        pe_additional_list.append(var_pert_stacked)

      var_additional_pert = np.concatenate(pe_additional_list, axis=1)
      varpre_additional = np.concatenate([var_additional, var_additional_pert], axis=0)
    else:
      varpre_additional = var_additional

    print("Non-precip full shape:", varpre_additional.shape)
    return varpre_additional

  def NonPrecipTransformation(self, non_precip_vars_array):
    var_names = []
    means = []
    stds = []
    current_var_list = VAR_LIST if 'VAR_LIST' in globals() else ['d2m', 'srds', 'precip']
    for c in range(non_precip_vars_array.shape[1]):
      v_name = current_var_list[c] if c < len(current_var_list) else f"channel_{c}"
      mean_val = float(np.nanmean(non_precip_vars_array[:, c]))
      std_val = float(np.nanstd(non_precip_vars_array[:, c]))
      if std_val < 1e-8 or np.isnan(std_val):
        std_val = 1.0
      non_precip_vars_array[:, c] = (non_precip_vars_array[:, c] - mean_val) / std_val
      var_names.append(v_name)
      means.append(mean_val)
      stds.append(std_val)

    df = pl.DataFrame({
      'Variable': var_names,
      'Mean': means,
      'STD': stds
    }) 
    df.write_csv(f'{self.normalize_path}/NonPrecip_{self.gcm_model_name}_{self.step_range}.csv')
    
    return non_precip_vars_array

  def PredictorMerge(self, predictor_array, non_precip_vars_array):
    predictor = np.concatenate([predictor_array, non_precip_vars_array], axis=1)
    print(predictor.shape)
    return predictor
  
  # 8. Nan Data Deletion
  ###########################
  def NaNDeletion(self, predictor, predictant):
    if predictor.shape[0] != predictant.shape[0]:
        print(f"Warning: Predictor and Predictant have different batch sizes. Aligning to minimum. Predictor: {predictor.shape[0]}, Predictant: {predictant.shape[0]}")
        min_samples = min(predictor.shape[0], predictant.shape[0])
        predictor = predictor[:min_samples]
        predictant = predictant[:min_samples]
        if hasattr(self, 'sample_dates') and self.sample_dates is not None:
            self.sample_dates = self.sample_dates[:min_samples]
        print(f"New Predictor batch size: {predictor.shape[0]}, New Predictant batch size: {predictant.shape[0]}")


    # Check for NaNs in data and remove corresponding rows
    if np.isnan(predictant).any() or np.isnan(predictor).any():
        print("Warning: Data contains NaN values. Removing rows with NaNs.")

        # Find rows (samples) that contain any NaN value in predictant
        nan_rows_predictant = np.any(np.isnan(predictant), axis=tuple(range(1, predictant.ndim)))

        # Also check for NaNs in predictor
        nan_rows_predictor = np.any(np.isnan(predictor), axis=tuple(range(1, predictor.ndim)))

        # Combine indices to remove from both arrays to maintain alignment
        all_nan_rows = np.logical_or(nan_rows_predictant, nan_rows_predictor)

        predictor = predictor[~all_nan_rows]
        predictant = predictant[~all_nan_rows]
        if hasattr(self, 'sample_dates') and self.sample_dates is not None:
            self.sample_dates = self.sample_dates[~all_nan_rows]

        # After removal, re-check for NaNs
        if np.isnan(predictant).any() or np.isnan(predictor).any():
            print("Warning: NaNs still present after filtering! This might indicate a problem in data or filtering logic.")
        else:
            print("NaNs successfully removed.")
    else:
        print("No NaN values found in data.")
    
    if hasattr(self, 'sample_dates') and self.sample_dates is not None:
        print(f"[*] Total valid sample dates retained: {len(self.sample_dates)} ({len(np.unique(self.sample_dates))} unique dates)")

    return predictant, predictor
  
  def PrecipTransformation(self, predictor, dem, predictant):
    # Predictor
    mu_X, std_X = compute_mean_std(predictor, self.multi_var)
    print(f"mu_X: {mu_X}, std_X: {std_X}")

    # Predictant (Temperature)
    mu_y, std_y = compute_mean_std(predictant, self.multi_var)
    print(f"mu_y: {mu_y}, std_y: {std_y}")

    # 1. Simpan artefak normalisasi primer SSRD
    df_ssrd = pl.DataFrame({
      'Variable': ['SSRDX', 'SSRDY'],
      'Mean': [mu_X, mu_y],
      'STD': [std_X, std_y]
    }) 
    df_ssrd.write_csv(f'{self.normalize_path}/SSRD_{self.gcm_model_name}_{self.step_range}.csv')
    try:
        update_normalization_registry(
            self.normalize_path, self.gcm_model_name, self.step_range,
            "SSRD", mu_X, std_X, mu_y, std_y
        )
    except Exception as _e:
        print(f"Warning updating registry parquet: {_e}")

    # Normalization
    epsilon = 1e-8
    if self.z_score == True:
      predictor_norm = predictor.copy()
      predictant_norm = predictant.copy()

      predictor_norm[:, 0, :, :] = (predictor_norm[:, 0, :, :] - mu_X) / (std_X + epsilon)
      predictant_norm[:, 0, :, :] = (predictant_norm[:, 0, :, :] - mu_y) / (std_y + epsilon)

      minval = 0.0
      maxval1 = float(np.nanmax(predictor_norm[:, 1, :, :].reshape(-1)))
      if maxval1 > minval:
        predictor_norm[:, 1, :, :] = (predictor_norm[:, 1, :, :] - minval) / (maxval1 - minval)
      else:
        predictor_norm[:, 1, :, :] = 0.0

      if self.is_terrain == True:
        # Selaraskan batch DEM agar tepat sama dengan predictor_norm
        if dem is not None and dem.shape[0] == predictor_norm.shape[0]:
          dem_np = dem.numpy() if isinstance(dem, torch.Tensor) else dem
        elif hasattr(self, 'dem_regrid') and self.dem_regrid is not None:
          dem_np = np.repeat(self.dem_regrid, predictor_norm.shape[0], axis=0)
        elif dem is not None:
          dem_np = dem[:predictor_norm.shape[0]].numpy() if isinstance(dem, torch.Tensor) else dem[:predictor_norm.shape[0]]
        else:
          dem_np = None

        if dem_np is not None:
          mu_dem, std_dem = compute_mean_std(dem_np, False)
          dem_norm = (dem_np - mu_dem) / (std_dem + epsilon)
          dem_tensor = torch.from_numpy(dem_norm).float()
        else:
          dem_tensor = None
      else:
        dem_tensor = None

    else:
      predictor_norm = predictor.copy()
      predictant_norm = predictant.copy()
      if self.is_terrain == True and dem is not None:
        dem_tensor = dem[:predictor_norm.shape[0]] if isinstance(dem, torch.Tensor) else torch.from_numpy(dem[:predictor_norm.shape[0]]).float()
      else:
        dem_tensor = None

    # To tensor
    predictor_norm_tensor = torch.from_numpy(predictor_norm).float()
    predictant_norm_tensor = torch.from_numpy(predictant_norm).float()

    return predictant_norm_tensor, predictor_norm_tensor, dem_tensor

  # 9. Split Data
  ###########################
  def SplitData(self, predictor_norm_tensor, dates=None):
    N = predictor_norm_tensor.shape[0]
    all_indices = np.arange(N)

    group_dates = dates if dates is not None else getattr(self, 'sample_dates', None)

    if group_dates is not None and len(group_dates) == N:
        unique_dates = np.unique(group_dates)
        print(f"[*] Applying GroupShuffleSplit grouped by Date ({len(unique_dates)} distinct dates across {N} ensemble samples)...")
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx_arr, val_idx_arr = next(gss.split(all_indices, groups=group_dates))
        train_idx = torch.tensor(train_idx_arr, dtype=torch.long)
        val_idx = torch.tensor(val_idx_arr, dtype=torch.long)

        # Verification check: strictly 0 overlapping dates
        train_dates = set(group_dates[train_idx_arr])
        val_dates = set(group_dates[val_idx_arr])
        overlap = train_dates.intersection(val_dates)
        print(f"    -> Train set: {len(train_idx)} samples ({len(train_dates)} distinct dates)")
        print(f"    -> Val set:   {len(val_idx)} samples ({len(val_dates)} distinct dates)")
        print(f"    -> Zero-leakage check: {len(overlap)} overlapping dates (PASSED)")
        assert len(overlap) == 0, "Data leakage detected: Overlapping dates between Train and Val sets!"
    else:
        print("[!] Warning: sample_dates not available or length mismatch. Falling back to train_test_split...")
        train_idx, val_idx = train_test_split(
            torch.arange(N),
            test_size=0.2,
            random_state=42,
            shuffle=True
        )

    return train_idx, val_idx

  def DataLoaderSave(self, predictor_norm_tensor, predictant_norm_tensor, dem,
                      train_idx, val_idx):
    train_predictant = predictant_norm_tensor[train_idx]
    p80 = np.percentile(train_predictant.flatten().numpy(), 80)
    extreme_indices_train = torch.where(train_predictant.mean(dim=(1,2,3)) > p80)[0]

    save_dict = {
        "predictor": predictor_norm_tensor,
        "predictant": predictant_norm_tensor,
        "dem": dem,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "extreme_indices_train": extreme_indices_train,
        "sample_dates": getattr(self, 'sample_dates', None),
        "config": {
            "batch_size": self.batch_size_num,
            "is_terrain": self.is_terrain,
            "augment": self.augment_data_do
        }
    }
    save_path = os.path.join(self.base_loader_path, f"Loader_{self.gcm_model_name}_{self.step_range}.pt")
    torch.save(save_dict, save_path)

  def DataLoaderPreps(self):
    load_path = os.path.join(self.base_loader_path, f"Loader_{self.gcm_model_name}_{self.step_range}.pt")
    checkpoint = torch.load(load_path, weights_only=False)

    predictor_norm_tensor = checkpoint["predictor"]
    predictant_norm_tensor = checkpoint["predictant"]
    dem = checkpoint["dem"]
    train_idx = checkpoint["train_idx"]
    val_idx = checkpoint["val_idx"]
    extreme_indices_train = checkpoint["extreme_indices_train"]

    config = checkpoint["config"]
    
    train_dataset = SRDRNDataset(
        predictor_norm_tensor[train_idx],
        predictant_norm_tensor[train_idx],
        dem[train_idx] if self.is_terrain == True and dem is not None else None,
        extreme_idx=extreme_indices_train if self.augment_data_do == True else None,
        augment_ratio=0.5 if self.augment_data_do == True else 0.0,
        training=True,
        is_terrain=self.is_terrain
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=self.batch_size_num,
        shuffle=True,
        num_workers=2, 
        pin_memory=True,
        persistent_workers=False
    )

    val_dataset = SRDRNDataset(
        predictor_norm_tensor[val_idx],
        predictant_norm_tensor[val_idx],
        dem[val_idx] if self.is_terrain == True and dem is not None else None,
        extreme_idx=None,     
        augment_ratio=0.0,     
        training=False,
        is_terrain=self.is_terrain
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=self.batch_size_num,
        shuffle=False,         
        num_workers=2, 
        pin_memory=True,
        persistent_workers=False
    )

    print("Checking train_loader batch shapes:")
    for lr_img, hr_img, dem in train_loader:
        print(f"  Input (lr_img) shape: {lr_img.shape}")
        print(f"  Input (dem) shape: {dem.shape}") if self.is_terrain == True else None
        print(f"  Target (hr_img) shape: {hr_img.shape}")
        break # Only take one batch

    print("\nChecking val_loader batch shapes:")
    for lr_img, hr_img, dem in val_loader:
        print(f"  Input (lr_img) shape: {lr_img.shape}")
        print(f"  Input (dem) shape: {dem.shape}") if self.is_terrain == True else None
        print(f"  Target (hr_img) shape: {hr_img.shape}")
        break # Only take one batch
    
    return train_loader, val_loader

#