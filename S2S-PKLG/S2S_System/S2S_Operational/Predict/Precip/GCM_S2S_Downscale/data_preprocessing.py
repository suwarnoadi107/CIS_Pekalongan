"""Data preprocessing pipeline for GCM S2S downscaling (Precip).

This module contains the `DataPreprocessing` class which orchestrates temporal encoding,
Digital Elevation Model (DEM) cropping, normalization parameter loading, GCM predictor
extraction, multi-variable feature merging, tensor transformation, and Zarr output generation.
"""

import os
import sys
from pathlib import Path
from .modul import *
from .config import *
from .data_preprocessing_modul import *

_ops_dir = str(Path(__file__).resolve().parents[3])
if _ops_dir not in sys.path:
    sys.path.insert(0, _ops_dir)
from zarr_storage import (
    save_downscale_to_zarr,
    resolve_gcm_input_dir,
    SHARED_DEM_CACHE,
    SHARED_GCM_CACHE,
    SHARED_REG_CACHE,
    LAT_MIN,
    LAT_MAX,
    LON_MIN,
    LON_MAX,
)


class DataPreprocessing():
  """Pipeline class for preprocessing raw/processed GCM data for downscaling."""

  def __init__(self, INPUT_PATH, HRES_PATH, DEM_PATH, TIME,
               GCM_MODEL_NAME, STEP,
               MEAN_STD_PAR, MEAN_STD_PATH,
               CONTROL_INCLUDE, PERTURBED_INCLUDE, MEMBER_VALUE,
               LOW_GRID, FINE_GRID, Z_SCORE_NORM, BATCH_SIZE_DATA, AUGMENTATION,
               SEQUENCE_LENGTH, TEMPORAL_ENCODE, MULTI_VAR, PRECIP_ONLY,
               USE_TERRAIN, LATENCY):
    if isinstance(TIME, datetime):
        time = TIME
    elif isinstance(TIME, date):
        time = datetime.combine(TIME, datetime.min.time())
    else:
        try:
            time = datetime.strptime(str(TIME).strip(), "%Y%m%d")
        except ValueError:
            time = datetime.fromisoformat(str(TIME).strip())

    self.LATENCY = LATENCY
    self.daytime = (time - timedelta(days=self.LATENCY))
    self.day = self.daytime.day
    self.month = self.daytime.month
    self.year = self.daytime.year

    self.input_path = resolve_gcm_input_dir(INPUT_PATH, self.daytime, latency=self.LATENCY)
    self.save_nc_path = os.path.join(HRES_PATH, f"{self.year}{self.month:02d}{self.day:02d}")
    os.makedirs(self.save_nc_path, exist_ok=True)

    self.dem_path = DEM_PATH
    self.mean_std_path = MEAN_STD_PATH
    self.mean_std_par = MEAN_STD_PAR

    self.gcm_model_name = GCM_MODEL_NAME
    self.step_range = STEP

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
    self.primary_loaded_var = PRIMARY_VAR if 'PRIMARY_VAR' in globals() else 'precip'

  def MeanStdVar(self, variable='PRECIP'):
    return self.NormParameter(variable)

  def ArrayTemporalEncode(self, data):
    """Generate sine and cosine date encoding arrays for the forecast step."""
    if self.temp_encode == True:
      try:
          t_val = data['time'].values
          if np.ndim(t_val) > 0:
              t_val = t_val.flat[0]
          base_dt = datetime.utcfromtimestamp(float(t_val))
      except Exception:
          base_dt = self.daytime
      all_dates = [base_dt + timedelta(days=int(self.step_range) - 1)]
      num_dates = 1

      orig_lat_dim, orig_lon_dim = data.sizes['lat'], data.sizes['lon']
      temp_date_features_orig_res = np.zeros((num_dates, 2, orig_lat_dim, orig_lon_dim), dtype=np.float32)

      for i, date_val in enumerate(all_dates):
        if isinstance(date_val, datetime):
            day_of_year = date_val.timetuple().tm_yday
        else:
            day_of_year = datetime.fromisoformat(str(date_val)[:10]).timetuple().tm_yday
        sin_time, cos_time = np.sin(2 * np.pi * day_of_year / 365.25), np.cos(2 * np.pi * day_of_year / 365.25)
        temp_date_features_orig_res[i, 0, :, :], temp_date_features_orig_res[i, 1, :, :] = sin_time, cos_time

      date_encode = regrid_array(temp_date_features_orig_res, row_index=2, col_index=3, col_target=self.dim_target, row_target=self.dim_target)
      return date_encode

  def DEMPreprocess(self, data=None):
    """Crop and regrid the Digital Elevation Model (DEM) to the Pekalongan target domain grid."""
    dem_path = f'{self.dem_path}'
    cache_key = (dem_path, int(self.dim_targeta))
    if cache_key in SHARED_DEM_CACHE:
        return SHARED_DEM_CACHE[cache_key].copy()

    min_lon, max_lon = float(LON_MIN), float(LON_MAX)
    min_lat, max_lat = float(LAT_MIN), float(LAT_MAX)

    geometries = [box(min_lon, min_lat, max_lon, max_lat)]
    with rasterio.open(dem_path) as src:
        out_image, out_transform = mask(src, geometries, crop=True)

    out_image = out_image.reshape(1, 1, out_image.shape[1], out_image.shape[2]).astype(np.float32)
    dem_regrid = regrid_array(out_image, row_index=2, col_index=3, col_target=self.dim_targeta, row_target=self.dim_targeta)
    SHARED_DEM_CACHE[cache_key] = dem_regrid.copy()
    return dem_regrid

  def NormParameter(self, variable):
    """Extract historical mean and standard deviation for normalization using Polars with session caching."""
    subsystem_name = Path(__file__).resolve().parent.parent.name
    reg_file = Path(self.mean_std_path) / 'normalization_registry.parquet'
    reg_key = str(reg_file)

    if reg_key not in SHARED_REG_CACHE:
        if reg_file.exists():
            try:
                SHARED_REG_CACHE[reg_key] = pl.read_parquet(reg_file)
            except Exception:
                SHARED_REG_CACHE[reg_key] = None
        else:
            SHARED_REG_CACHE[reg_key] = None

    reg_df = SHARED_REG_CACHE.get(reg_key)
    if reg_df is not None:
        step_int = int(self.step_range)
        gcm_str = self.gcm_model_name.upper()
        var_clean = variable.strip().lower()

        match = reg_df.filter(
            (pl.col('gcm') == gcm_str) &
            (pl.col('step') == step_int) &
            (pl.col('variable').str.to_lowercase() == var_clean)
        )
        if len(match) > 0:
            return float(match['mean'][0]), float(match['std'][0])

        prim_cfg = PRIMARY_VAR.lower() if 'PRIMARY_VAR' in globals() else subsystem_name.lower()
        if var_clean in [prim_cfg, 'primary', 'precx', 'x', f'{subsystem_name.lower()}x']:
            p_match = reg_df.filter(
                (pl.col('gcm') == gcm_str) &
                (pl.col('step') == step_int) &
                (pl.col('role') == 'predictor')
            )
            if len(p_match) > 0:
                return float(p_match['mean'][0]), float(p_match['std'][0])

        if var_clean in ['t', 't2m', 'd2m']:
            t_match = reg_df.filter(
                (pl.col('gcm') == gcm_str) &
                (pl.col('step') == step_int) &
                (pl.col('variable').str.to_lowercase().is_in(['t', 't2m', 'd2m']))
            )
            if len(t_match) > 0:
                return float(t_match['mean'][0]), float(t_match['std'][0])

    # Fallback ke CSV kanonikal jika parquet tidak tersedia
    primary_file = Path(self.mean_std_path) / f'{subsystem_name}_{self.gcm_model_name.upper()}_{self.step_range}.csv'
    if not primary_file.exists():
        for fb_prefix in ['Tavg', 'Tmin', 'Tmax', 'D2M', 'Wind', 'SSRD', 'Precip']:
            fb_file = Path(self.mean_std_path) / f'{fb_prefix}_{self.gcm_model_name.upper()}_{self.step_range}.csv'
            if fb_file.exists():
                primary_file = fb_file
                break

    nonprec_file = Path(self.mean_std_path) / f'NonPrecip_{self.gcm_model_name.upper()}_{self.step_range}.csv'

    is_primary = False
    prim_cfg = PRIMARY_VAR.lower() if 'PRIMARY_VAR' in globals() else subsystem_name.lower()
    if variable.lower() in [prim_cfg, 'primary', 'precx', 'x', f'{subsystem_name.lower()}x']:
        is_primary = True
    elif nonprec_file.exists():
        try:
            np_df = pl.read_csv(nonprec_file)
            if variable.lower() not in [v.lower() for v in np_df['Variable'].to_list()]:
                is_primary = True
        except Exception:
            is_primary = True
    else:
        is_primary = True

    if is_primary and primary_file.exists():
        df = pl.read_csv(primary_file)
        match_x = df.filter(pl.col('Variable').str.ends_with('X'))
        if len(match_x) > 0:
            return float(match_x['Mean'][0]), float(match_x['STD'][0])
        elif len(df) > 0:
            return float(df['Mean'][0]), float(df['STD'][0])

    if nonprec_file.exists():
        try:
            nonprec_df = pl.read_csv(nonprec_file)
            v_match = nonprec_df.filter(pl.col('Variable').str.to_lowercase() == variable.lower())
            if len(v_match) > 0:
                return float(v_match['Mean'][0]), float(v_match['STD'][0])
            if variable.upper() in ['T', 'T2M', 'D2M']:
                v_fb = nonprec_df.filter(pl.col('Variable').is_in(['T', 't2m', 'd2m']))
                if len(v_fb) > 0:
                    return float(v_fb['Mean'][0]), float(v_fb['STD'][0])
        except Exception:
            pass

    return 0.0, 1.0

  def _load_and_regrid_gcm(self, nc_file, preferred_vars):
    """Load and regrid GCM NetCDF dataset across all members and steps with in-memory caching."""
    cache_key = (str(nc_file), int(self.dim_target), str(self.member_value))
    if cache_key in SHARED_GCM_CACHE:
        return SHARED_GCM_CACHE[cache_key]

    ds = xr.load_dataset(nc_file, decode_times=False)
    if 'longitude' in ds.dims or 'longitude' in ds.coords:
        ds = ds.rename({'longitude': 'lon', 'latitude': 'lat'})
    ds = ds.sel(lon=slice(106.5, 112.5)).sel(lat=slice(-3, -11))

    var_key = next((c for c in preferred_vars if c in ds.data_vars), list(ds.data_vars.keys())[0])
    members = ds.number.values
    if self.member_value is not None:
        members = np.array([self.member_value])

    regrid_list = []
    for m in members:
        pe_mem = ds.sel(number=m)
        arr = pe_mem[var_key].values
        arr = np.flip(arr, axis=2)
        arr = arr.reshape(1, arr.shape[0], arr.shape[1], arr.shape[2])
        arr_regrid = regrid_array(arr, col_target=self.dim_target, row_target=self.dim_target)
        regrid_list.append(arr_regrid)

    all_regrid = np.concatenate(regrid_list, axis=0).astype(np.float32)
    SHARED_GCM_CACHE[cache_key] = (ds, members, var_key, all_regrid)
    return SHARED_GCM_CACHE[cache_key]

  def PrecipGCMPreprocess(self):
      """Preprocess primary GCM dataset and construct predictor arrays."""
      prim_var = (PRIMARY_VAR if 'PRIMARY_VAR' in globals() else 'precip').lower()
      if prim_var == 'precip':
          nc_candidates = [f'{self.input_path}/PRECIP_{self.gcm_model_name}.nc']
          preferred_vars = ['precip_realtime', 'precip', 'tp']
      elif prim_var == 'd2m':
          nc_candidates = [
              f'{self.input_path}/D2M_{self.gcm_model_name}.nc',
              f'{self.input_path}/T2M_{self.gcm_model_name}.nc',
          ]
          preferred_vars = ['d2m', 't2m']
      elif prim_var in ('srds', 'ssrd'):
          nc_candidates = [
              f'{self.input_path}/SRDS_{self.gcm_model_name}.nc',
              f'{self.input_path}/T2M_{self.gcm_model_name}.nc',
          ]
          preferred_vars = ['srds', 'ssrd', 't2m']
      elif prim_var == 'wind':
          nc_candidates = [
              f'{self.input_path}/WIND_{self.gcm_model_name}.nc',
              f'{self.input_path}/T2M_{self.gcm_model_name}.nc',
          ]
          preferred_vars = ['wind', 'ws', 't2m']
      else:
          nc_candidates = [
              f'{self.input_path}/{prim_var.upper()}_{self.gcm_model_name}.nc',
              f'{self.input_path}/T2M_{self.gcm_model_name}.nc',
              f'{self.input_path}/PRECIP_{self.gcm_model_name}.nc',
          ]
          preferred_vars = [prim_var, 't2m', 'precip_realtime', 'precip', 'tp']

      file_candidate = next((p for p in nc_candidates if os.path.exists(p)), nc_candidates[0])
      pe, members, var_key, all_regrid = self._load_and_regrid_gcm(file_candidate, preferred_vars)
      self.primary_loaded_var = var_key

      select_step = self.step_range - 1
      step_slice = all_regrid[:, select_step:select_step+1, :, :].copy()

      if self.multi_var == True:
          mem_col = members.reshape(-1, 1, 1, 1).astype(np.float32)
          mem_grid = np.broadcast_to(mem_col, step_slice.shape).copy()
          predictor = np.concatenate([step_slice, mem_grid], axis=1)
      else:
          predictor = step_slice

      if self.temp_encode == True:
          array_date = self.ArrayTemporalEncode(pe)
          tempray = np.repeat(array_date, len(members), axis=0)
          predictor = np.concatenate([predictor, tempray], axis=1)

      if self.is_terrain == True:
          dem_srtm_60 = self.DEMPreprocess(pe)
      else:
          dem_srtm_60 = None

      return pe, predictor, dem_srtm_60

  def NonPrecipGCMPreprocess(self, variable_list):
    """Preprocess auxiliary non-primary GCM variables (e.g., T2M, D2M, SRDS)."""
    select_step = self.step_range - 1
    aux_channels = []
    for var in variable_list:
        nc_candidates = [
            f'{self.input_path}/{var.upper()}_{self.gcm_model_name}.nc',
            f'{self.input_path}/{var.lower()}_{self.gcm_model_name}.nc',
            f'{self.input_path}/T2M_{self.gcm_model_name}.nc',
        ]
        nc_file = next((p for p in nc_candidates if os.path.exists(p)), nc_candidates[0])
        preferred_vars = [var.lower(), 'precip_realtime', 'precip', 'tp', 't2m', 'd2m', 'srds']
        _, _, _, all_regrid = self._load_and_regrid_gcm(nc_file, preferred_vars)
        var_step = all_regrid[:, select_step:select_step+1, :, :].copy()
        aux_channels.append(var_step)

    var_additional_pert = np.concatenate(aux_channels, axis=1)
    return var_additional_pert

  def PredictorMerge(self, predictor_array, non_precip_vars_array):
    """Concatenate primary predictors with auxiliary variable arrays along channel axis."""
    predictor = np.concatenate([predictor_array, non_precip_vars_array], axis=1)
    return predictor

  def DataTransformation(self, predictor_array, dem_array=None, epsilon=1e-8):
    """Apply Z-score feature scaling and normalization across predictor channels."""
    expected_channels = NUM_IN_CHANNELS if 'NUM_IN_CHANNELS' in globals() else predictor_array.shape[1]
    if predictor_array.shape[1] == expected_channels or predictor_array.shape[1] >= 2:
      if self.z_score == True:
        if self.mean_std_par == True:
          prim_var = PRIMARY_VAR if 'PRIMARY_VAR' in globals() else 'PRIMARY'
          mean_prim, std_prim = self.NormParameter(variable=prim_var)
          sample_mean = float(np.nanmean(predictor_array[:, 0, :, :]))
          loaded_var = getattr(self, 'primary_loaded_var', prim_var).lower()
          if loaded_var != prim_var.lower() and abs(sample_mean - mean_prim) > 5.0 * max(std_prim, 1.0):
              fb_mean, fb_std = self.NormParameter(variable=loaded_var)
              if (fb_mean, fb_std) != (0.0, 1.0) and abs(sample_mean - fb_mean) <= 5.0 * max(fb_std, 1.0):
                  mean_prim, std_prim = fb_mean, fb_std
              else:
                  mean_prim = sample_mean
                  std_prim = max(float(np.nanstd(predictor_array[:, 0, :, :])), 1e-3)
          predictor_array[:, 0, :, :] = (predictor_array[:, 0, :, :] - mean_prim) / (std_prim + epsilon)

          aux_vars = VAR_LIST if 'VAR_LIST' in globals() else []
          for c_idx, v_name in enumerate(aux_vars):
            ch_idx = 4 + c_idx
            if ch_idx < predictor_array.shape[1]:
              mean_aux, std_aux = self.NormParameter(variable=v_name)
              if (mean_aux, std_aux) == (0.0, 1.0):
                  mean_aux = float(np.nanmean(predictor_array[:, ch_idx, :, :]))
                  std_aux = max(float(np.nanstd(predictor_array[:, ch_idx, :, :])), 1e-3)
              predictor_array[:, ch_idx, :, :] = (predictor_array[:, ch_idx, :, :] - mean_aux) / (std_aux + epsilon)
        else:
          mean_prim, std_prim = np.mean(predictor_array[:, 0, :, :]), np.std(predictor_array[:, 0, :, :])
          predictor_array[:, 0, :, :] = (predictor_array[:, 0, :, :] - mean_prim) / (std_prim + epsilon)
          for ch_idx in range(4, predictor_array.shape[1]):
            m_a, s_a = np.mean(predictor_array[:, ch_idx, :, :]), np.std(predictor_array[:, ch_idx, :, :])
            predictor_array[:, ch_idx, :, :] = (predictor_array[:, ch_idx, :, :] - m_a) / (s_a + epsilon)

        min_member, max_member = 0.0, float(np.nanmax(predictor_array[:, 1, :, :].reshape(-1)))
        if max_member > min_member:
          predictor_array[:, 1, :, :] = (predictor_array[:, 1, :, :] - min_member) / (max_member - min_member + epsilon)
        else:
          predictor_array[:, 1, :, :] = 0.0

        if self.is_terrain == True and dem_array is not None:
          if isinstance(dem_array, torch.Tensor):
              dem_array = dem_array.detach().cpu().numpy()
          if dem_array.ndim == 4 and dem_array.shape[0] > 1:
              dem_array = dem_array[:1]
          x_flat = dem_array[0, 0, :, :].reshape(-1)
          mu_dem = np.nanmean(x_flat)
          std_dem = np.nanstd(x_flat)
          dem_array = (dem_array - mu_dem) / (std_dem + epsilon)
    else:
      print(f'Data Transformation is refused. Expected {expected_channels} channels, got {predictor_array.shape[1]}')

    return predictor_array, dem_array

  def ArrayToTensor(self, predictor_array):
    """Convert NumPy predictor array into a PyTorch FloatTensor."""
    return torch.from_numpy(predictor_array).float()

  def ArrayToZarr(self, array, save_file=True):
    """Convert downscaled prediction array into Zarr format."""
    prim_var = getattr(self, 'primary_var', PRIMARY_VAR if 'PRIMARY_VAR' in globals() else 'precip')
    save_dir = getattr(self, 'save_nc_path', str(Path(HRES_PATH) / f"{self.year}{self.month:02d}{self.day:02d}"))
    z_path = save_downscale_to_zarr(
        array=array,
        gcm_model_name=self.gcm_model_name,
        primary_var=prim_var,
        daytime=self.daytime,
        save_dir=save_dir
    )
    return str(z_path)

  def ArrayToNetCDF(self, array, save_file=True):
    """Deprecated: redirects to ArrayToZarr."""
    return self.ArrayToZarr(array, save_file=save_file)
