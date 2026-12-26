"""GRIB-to-NetCDF conversion and cumulative multi-temporal dataset merger for Met_ML GCM S2S.

This module provides the `preprocess` class to read raw monthly GRIB files from `_DATA_GCM_S2S/RAW`
with naming pattern `<YYYYMM>_<VAR>_<MODEL>_<TYPE>.grib`, slice spatial extent, compute realtime
precipitation differences, standardize units, and merge the monthly batch into the cumulative
master NetCDF files in `_DATA_GCM_S2S/PROCESSED/` seeded from `_DATASET_DL_V0/GCM S2S/`.
"""

import os
import glob
import shutil
import calendar
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, Union, List, Tuple
import numpy as np
import polars as pl
import xarray as xr

try:
    from .config import (
        RAW_DIR,
        PROC_DIR,
        DATASET_DL_V0_GCM_DIR,
        INA_EXTENT,
        DEFAULT_MODELS,
    )
except ImportError:
    from config import (
        RAW_DIR,
        PROC_DIR,
        DATASET_DL_V0_GCM_DIR,
        INA_EXTENT,
        DEFAULT_MODELS,
    )


class preprocess:
    """Preprocessor class managing monthly GRIB parsing and cumulative NetCDF dataset updating.

    Attributes:
        rawdir (str): Base raw input directory path (_DATA_GCM_S2S/RAW).
        procdir (str): Base processed output directory path (_DATA_GCM_S2S/PROCESSED).
        v0_dir (Path): Baseline V0 dataset directory (_DATASET_DL_V0/GCM S2S).
        year (int): Target year.
        month (int): Target month.
        month_str (str): Month formatted as YYYYMM.
        base_dir (str): RAW directory path.
        procdirname (str): PROCESSED directory path.
    """

    def __init__(
        self,
        RAW_DIR: Union[str, Path] = RAW_DIR,
        PROC_DIR: Union[str, Path] = PROC_DIR,
        YEAR: Optional[int] = None,
        MONTH: Optional[int] = None,
        TIME: Optional[Union[str, date, datetime]] = None,
        V0_DIR: Optional[Union[str, Path]] = None,
    ):
        """Initialize preprocess instance for a target month.

        Parameters:
            RAW_DIR (str or Path): Base path to raw downloaded files.
            PROC_DIR (str or Path): Base path to save processed NetCDF outputs.
            YEAR (int, optional): Target year.
            MONTH (int, optional): Target month.
            TIME (str, date, datetime, optional): Fallback date reference if YEAR/MONTH not passed.
            V0_DIR (str or Path, optional): Baseline historical DL dataset directory.
        """
        self.rawdir = str(RAW_DIR)
        self.procdir = str(PROC_DIR)
        self.v0_dir = Path(V0_DIR or DATASET_DL_V0_GCM_DIR)

        if YEAR is not None and MONTH is not None:
            self.year = int(YEAR)
            self.month = int(MONTH)
        elif TIME is not None:
            if isinstance(TIME, datetime):
                t_date = TIME.date()
            elif isinstance(TIME, date):
                t_date = TIME
            else:
                try:
                    t_date = datetime.strptime(str(TIME).strip(), "%Y-%m-%d").date()
                except ValueError:
                    t_date = datetime.strptime(str(TIME).strip(), "%Y%m%d").date()
            self.year = t_date.year
            self.month = t_date.month
        else:
            today = date.today()
            self.year = today.year
            self.month = today.month

        self.month_str = f"{self.year}{self.month:02d}"
        self.base_dir = self.rawdir
        self.procdirname = self.procdir

        os.makedirs(self.base_dir, exist_ok=True)
        os.makedirs(self.procdirname, exist_ok=True)

    def grip_to_netcdf(self, VAR: str) -> List[str]:
        """Convert monthly raw GRIB files for a variable into sliced, unit-adjusted NetCDF files.

        Parameters:
            VAR (str): Variable identifier ('PRECIP', 'SRDS', 'T2M', 'D2M').

        Returns:
            list of str: List of created individual NetCDF filepaths.
        """
        self.var = VAR
        ina_extent = INA_EXTENT

        if not os.path.exists(self.base_dir):
            print(f"[WARN] Raw directory does not exist: {self.base_dir}")
            return []

        # Find files matching: <YYYYMM>_<VAR>_*.grib
        grib_files = [
            os.path.join(self.base_dir, f)
            for f in os.listdir(self.base_dir)
            if f.startswith(self.month_str) and f.endswith(".grib") and f"_{self.var}_" in f
        ]

        converted_files = []

        for grib_file in grib_files:
            nc_name_file = f"{grib_file[:-5]}.nc"

            if os.path.exists(nc_name_file) and os.path.getsize(nc_name_file) > 1000:
                converted_files.append(nc_name_file)
                print(f"  [✓] Reusing existing converted NC: {os.path.basename(nc_name_file)}")
                continue

            # Clean any corrupted 0-byte index files
            for idx_f in glob.glob(f"{grib_file}*.idx"):
                try:
                    if os.path.getsize(idx_f) == 0:
                        os.remove(idx_f)
                except Exception:
                    pass

            try:
                print(f"  [+] Parsing GRIB to NetCDF: {os.path.basename(grib_file)}...")
                ds = xr.load_dataset(grib_file, engine='cfgrib')


                ds = ds.sel(
                    longitude=slice(ina_extent[0], ina_extent[2]),
                    latitude=slice(ina_extent[3], ina_extent[1])
                )

                if self.var == 'PRECIP':
                    if 'tp' in ds.data_vars:
                        ds = ds.rename_vars({'tp': 'precip'})
                    ds['precip'] = ds['precip'] * 1.0
                    ds['precip'].attrs['units'] = 'mm'

                    ds['precip_realtime'] = ds['precip'].diff(dim='step')
                    ds['precip_realtime'] = ds['precip_realtime'].fillna(ds['precip'].isel(step=0))

                    start_index_day = 1 if 'ECMWF' in grib_file else 0
                    ds = ds.isel(step=slice(start_index_day, start_index_day + 34))

                elif self.var == 'SRDS':
                    if 'ssrd' in ds.data_vars:
                        ds = ds.rename_vars({'ssrd': 'srds'})

                    start_index_step = 1 if 'ECMWF' in grib_file else 0
                    ds = ds.isel(step=slice(start_index_step, None, 1))
                    ds = ds.isel(step=slice(0, 34))

                elif self.var in ['T2M', 'D2M', 'TMIN', 'TMAX']:
                    var_candidates = [
                        self.var.lower(),
                        't2m' if self.var == 'T2M' else None,
                        'd2m' if self.var == 'D2M' else None,
                        'mn2t' if self.var == 'TMIN' else None,
                        'mx2t' if self.var == 'TMAX' else None,
                        'tmin' if self.var == 'TMIN' else None,
                        'tmax' if self.var == 'TMAX' else None,
                        'mn2t24' if self.var == 'TMIN' else None,
                        'mx2t24' if self.var == 'TMAX' else None,
                        '2t' if self.var == 'T2M' else None,
                    ]
                    matched_var = None
                    for v_name in [v for v in var_candidates if v]:
                        if v_name in ds.data_vars:
                            matched_var = v_name
                            break

                    if matched_var:
                        if float(ds[matched_var].mean()) > 100.0:
                            ds[matched_var] = ds[matched_var] - 273.15
                        ds[matched_var].attrs['units'] = 'Celsius'

                        target_v = self.var.lower()
                        if matched_var != target_v:
                            ds = ds.rename_vars({matched_var: target_v})

                    ds = ds.isel(step=slice(0, 34))

                elif self.var == 'WIND':
                    target_v = 'wind'
                    if 'ws' in ds.data_vars:
                        ds = ds.rename_vars({'ws': target_v})
                    elif '10si' in ds.data_vars:
                        ds = ds.rename_vars({'10si': target_v})
                    elif 'si10' in ds.data_vars:
                        ds = ds.rename_vars({'si10': target_v})
                    elif 'wind' in ds.data_vars:
                        pass
                    elif 'u10' in ds.data_vars and 'v10' in ds.data_vars:
                        ds[target_v] = np.sqrt(ds['u10'] ** 2 + ds['v10'] ** 2)
                    elif '10u' in ds.data_vars and '10v' in ds.data_vars:
                        ds[target_v] = np.sqrt(ds['10u'] ** 2 + ds['10v'] ** 2)

                    if target_v in ds.data_vars:
                        ds[target_v] = np.maximum(ds[target_v], 0.0)
                        ds[target_v].attrs['units'] = 'm s**-1'

                    ds = ds.isel(step=slice(0, 34))

                # Ensure time is a dimension
                if 'time' not in ds.dims:
                    ds = ds.expand_dims('time', axis=0)

                # Standardize CONTROL and PERTURBED dimension ordering
                if 'CONTROL' in grib_file:
                    # Target dims: ('time', 'step', 'latitude', 'longitude')
                    if 'number' in ds.coords:
                        ds = ds.drop_vars('number', errors='ignore')
                    order = [d for d in ['time', 'step', 'latitude', 'longitude'] if d in ds.dims]
                    ds = ds.transpose(*order)

                elif 'PERTURBED' in grib_file:
                    # Target dims: ('number', 'time', 'step', 'latitude', 'longitude')
                    if 'number' not in ds.dims and 'number' in ds.coords:
                        ds = ds.expand_dims('number', axis=0)
                    order = [d for d in ['number', 'time', 'step', 'latitude', 'longitude'] if d in ds.dims]
                    ds = ds.transpose(*order)


                ds.to_netcdf(nc_name_file, mode='w')
                converted_files.append(nc_name_file)
                print(f"  [✓] Successfully converted GRIB to NC: {os.path.basename(nc_name_file)}")

            except Exception as e:
                print(f"[ERROR] Failed GRIB-to-NC conversion for {grib_file}: {e}")

        return converted_files

    def _update_master_dataset(
        self,
        monthly_nc_file: str,
        master_file_name: str,
        is_perturbed: bool = False
    ) -> bool:
        """Merge a monthly NetCDF dataset into the master continuous NetCDF dataset in PROCESSED.

        Parameters:
            monthly_nc_file (str): Path to monthly NetCDF file in RAW.
            master_file_name (str): Name of the destination master file in PROCESSED.
            is_perturbed (bool): Whether the dataset is perturbed ensemble.

        Returns:
            bool: True if master dataset was updated successfully.
        """
        master_path = Path(self.procdirname) / master_file_name
        v0_path = self.v0_dir / master_file_name

        if not os.path.exists(monthly_nc_file):
            return False

        try:
            with xr.open_dataset(monthly_nc_file) as new_ds:
                new_ds = new_ds.load()

                # Step 1: Open base master dataset (from PROCESSED if exists, else from V0)
                if master_path.exists() and master_path.stat().st_size > 1000:
                    with xr.open_dataset(master_path) as master_ds:
                        base_ds = master_ds.load()
                elif v0_path.exists() and v0_path.stat().st_size > 1000:
                    print(f"  [+] Seeding {master_file_name} from baseline V0 dataset: {v0_path.name}")
                    with xr.open_dataset(v0_path) as master_ds:
                        base_ds = master_ds.load()
                else:
                    base_ds = None

                # Step 2: Merge or initialize
                if base_ds is not None:
                    new_times = new_ds['time'].values
                    existing_times = base_ds['time'].values

                    # Filter out any overlapping dates from base dataset to avoid duplicates
                    overlap_mask = np.isin(existing_times, new_times)
                    if np.any(overlap_mask):
                        print(f"  [i] Replacing {np.sum(overlap_mask)} overlapping dates in master {master_file_name}")
                        base_filtered = base_ds.isel(time=~overlap_mask)
                        merged_ds = xr.concat([base_filtered, new_ds], dim='time').sortby('time')
                    else:
                        print(f"  [+] Appending {len(new_times)} new dates to master {master_file_name}")
                        merged_ds = xr.concat([base_ds, new_ds], dim='time').sortby('time')
                else:
                    merged_ds = new_ds

                # Step 3: Write updated master file atomically
                temp_out = f"{str(master_path)}.tmp.nc"
                merged_ds.to_netcdf(temp_out, mode='w')
                shutil.move(temp_out, str(master_path))

                time_count = len(merged_ds.time)
                t_min = str(merged_ds.time.values[0])[:10]
                t_max = str(merged_ds.time.values[-1])[:10]
                print(f"  [✓] Successfully updated master {master_file_name} (Total: {time_count} dates, {t_min} to {t_max})")
                return True

        except Exception as e:
            print(f"[ERROR] Failed updating master dataset {master_file_name} with {monthly_nc_file}: {e}")
            return False

    def merge_netcdf(self, VAR: str, models: Optional[List[str]] = None) -> List[str]:
        """Merge monthly control and perturbed forecasts into master cumulative NetCDFs.

        Parameters:
            VAR (str): Target variable identifier ('PRECIP', 'SRDS', 'T2M', 'D2M').
            models (list of str, optional): Models to merge ('JMA', 'KMA', 'ECMWF').

        Returns:
            list of str: List of updated master NetCDF filepaths.
        """
        self.var = VAR
        models_to_merge = models or DEFAULT_MODELS
        var_lower = self.var.lower()

        updated_files = []

        for GCM_MODEL in models_to_merge:
            gcm_lower = GCM_MODEL.lower()

            # 1. Update Control Master: <var>_control_<model>.nc
            control_monthly_nc = os.path.join(self.base_dir, f"{self.month_str}_{self.var}_{GCM_MODEL}_CONTROL.nc")
            control_master_name = f"{var_lower}_control_{gcm_lower}.nc"

            if os.path.exists(control_monthly_nc):
                success_ctrl = self._update_master_dataset(
                    monthly_nc_file=control_monthly_nc,
                    master_file_name=control_master_name,
                    is_perturbed=False
                )
                if success_ctrl:
                    updated_files.append(str(Path(self.procdirname) / control_master_name))

            # 2. Update Perturbed Master: <var>_perturbed_<model>.nc
            perturbed_monthly_nc = os.path.join(self.base_dir, f"{self.month_str}_{self.var}_{GCM_MODEL}_PERTURBED.nc")
            perturbed_master_name = f"{var_lower}_perturbed_{gcm_lower}.nc"

            if os.path.exists(perturbed_monthly_nc):
                success_pert = self._update_master_dataset(
                    monthly_nc_file=perturbed_monthly_nc,
                    master_file_name=perturbed_master_name,
                    is_perturbed=True
                )
                if success_pert:
                    updated_files.append(str(Path(self.procdirname) / perturbed_master_name))

        return updated_files

    def _update_master_dataset_batch(
        self,
        nc_files: List[str],
        master_file_name: str,
        is_perturbed: bool = False
    ) -> bool:
        """Merge multiple monthly NetCDF chunks into master dataset in a single consolidated pass."""
        valid_files = [f for f in nc_files if os.path.exists(f)]
        if not valid_files:
            return False

        master_path = Path(self.procdirname) / master_file_name
        v0_path = self.v0_dir / master_file_name

        try:
            # 1. Load and concatenate all newly converted monthly chunks
            new_datasets = [xr.open_dataset(f).load() for f in valid_files]
            if len(new_datasets) == 1:
                combined_new = new_datasets[0]
            else:
                combined_new = xr.concat(new_datasets, dim='time').sortby('time')

            # Deduplicate any duplicate time steps in new dataset
            if 'time' in combined_new.coords:
                _, unique_idx = np.unique(combined_new['time'].values, return_index=True)
                combined_new = combined_new.isel(time=unique_idx)

            # 2. Open base master dataset (from PROCESSED if exists, else from V0)
            if master_path.exists() and master_path.stat().st_size > 1000:
                with xr.open_dataset(master_path) as master_ds:
                    base_ds = master_ds.load()
            elif v0_path.exists() and v0_path.stat().st_size > 1000:
                print(f"  [+] Seeding {master_file_name} from baseline V0 dataset: {v0_path.name}")
                with xr.open_dataset(v0_path) as master_ds:
                    base_ds = master_ds.load()
            else:
                base_ds = None

            # 3. Merge base and new datasets
            if base_ds is not None:
                new_times = combined_new['time'].values
                existing_times = base_ds['time'].values

                overlap_mask = np.isin(existing_times, new_times)
                if np.any(overlap_mask):
                    print(f"  [i] Replacing {np.sum(overlap_mask)} overlapping dates in master {master_file_name}")
                    base_filtered = base_ds.isel(time=~overlap_mask)
                    merged_ds = xr.concat([base_filtered, combined_new], dim='time').sortby('time')
                else:
                    print(f"  [+] Appending {len(new_times)} new dates to master {master_file_name}")
                    merged_ds = xr.concat([base_ds, combined_new], dim='time').sortby('time')
            else:
                merged_ds = combined_new

            # 4. Write updated master file atomically
            temp_out = f"{str(master_path)}.tmp.nc"
            merged_ds.to_netcdf(temp_out, mode='w')
            shutil.move(temp_out, str(master_path))

            time_count = len(merged_ds.time)
            t_min = str(merged_ds.time.values[0])[:10]
            t_max = str(merged_ds.time.values[-1])[:10]
            print(f"  [✓] Successfully updated master {master_file_name} (Total: {time_count} dates, {t_min} to {t_max})")
            return True

        except Exception as e:
            print(f"[ERROR] Failed batch updating master dataset {master_file_name}: {e}")
            return False

    def merge_netcdf_batch(
        self,
        VAR: str,
        monthly_prefixes: List[str],
        models: Optional[List[str]] = None
    ) -> List[str]:
        """Batch merge all monthly control and perturbed chunks for a variable across models.

        Parameters:
            VAR (str): Target variable identifier ('PRECIP', 'SRDS', 'T2M', 'D2M').
            monthly_prefixes (list of str): List of month strings (e.g. ['202607', '202608']).
            models (list of str, optional): Models to merge.

        Returns:
            list of str: List of updated master NetCDF filepaths.
        """
        self.var = VAR
        models_to_merge = models or DEFAULT_MODELS
        var_lower = self.var.lower()
        updated_files = []

        for GCM_MODEL in models_to_merge:
            gcm_lower = GCM_MODEL.lower()

            # 1. Merge all Control chunks for this model
            ctrl_files = [
                os.path.join(self.base_dir, f"{m_pref}_{self.var}_{GCM_MODEL}_CONTROL.nc")
                for m_pref in monthly_prefixes
            ]
            ctrl_master_name = f"{var_lower}_control_{gcm_lower}.nc"
            if any(os.path.exists(f) for f in ctrl_files):
                success_ctrl = self._update_master_dataset_batch(
                    nc_files=ctrl_files,
                    master_file_name=ctrl_master_name,
                    is_perturbed=False
                )
                if success_ctrl:
                    updated_files.append(str(Path(self.procdirname) / ctrl_master_name))

            # 2. Merge all Perturbed chunks for this model
            pert_files = [
                os.path.join(self.base_dir, f"{m_pref}_{self.var}_{GCM_MODEL}_PERTURBED.nc")
                for m_pref in monthly_prefixes
            ]
            pert_master_name = f"{var_lower}_perturbed_{gcm_lower}.nc"
            if any(os.path.exists(f) for f in pert_files):
                success_pert = self._update_master_dataset_batch(
                    nc_files=pert_files,
                    master_file_name=pert_master_name,
                    is_perturbed=True
                )
                if success_pert:
                    updated_files.append(str(Path(self.procdirname) / pert_master_name))

        return updated_files

