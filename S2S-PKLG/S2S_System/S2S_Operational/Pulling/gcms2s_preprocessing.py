"""GRIB-to-NetCDF conversion and ensemble merging preprocessor.

This module provides the `preprocess` class to read raw GRIB datasets via `cfgrib`, slice spatial extent,
calculate real-time precipitation differences, standardize units, expand control member coordinates,
and merge control and perturbed ensemble forecasts into combined NetCDF files.
"""

import os
import glob
import numpy as np
import polars as pl
import xarray as xr
from pathlib import Path
from datetime import datetime, date, timedelta
try:
    from .config import *
except ImportError:
    from config import *

# Set Up
class preprocess():
    """Preprocessor class managing GRIB parsing and NetCDF dataset creation.

    Attributes:
        rawdir (str): Base raw input directory path.
        procdir (str): Base processed output directory path.
        time (datetime): Execution reference datetime.
        LATENCY (int): Data latency in days.
        day (int): Calculated target day.
        month (int): Calculated target month.
        year (int): Calculated target year.
        base_dir (str): Input directory path for GRIB files.
        procdirname (str): Output directory path for processed NetCDF datasets.
    """

    def __init__(self, RAW_DIR, PROC_DIR, TIME, LATENCY=LATENCY_PULLING_DAYS):
        """Initialize preprocess instance.

        Parameters:
            RAW_DIR (str): Base path to raw downloaded files.
            PROC_DIR (str): Base path to save processed NetCDF outputs.
            TIME (str or datetime): Execution reference datetime.
            LATENCY (int, optional): Latency offset in days. Defaults to LATENCY_PULLING_DAYS.
        """
        self.rawdir = RAW_DIR
        self.procdir = PROC_DIR
        if isinstance(TIME, datetime):
            self.time = TIME
        elif isinstance(TIME, date):
            self.time = datetime.combine(TIME, datetime.min.time())
        else:
            try:
                self.time = datetime.strptime(str(TIME).strip(), "%Y%m%d")
            except ValueError:
                self.time = datetime.fromisoformat(str(TIME).strip())

        self.LATENCY = LATENCY

    
        daytime = (self.time - timedelta(days=self.LATENCY)); 
        self.day = daytime.day; self.month = daytime.month; self.year = daytime.year
        self.base_dir = f'{self.rawdir}/{self.year}{self.month:02d}{self.day:02d}'

        self.procdirname = f'{self.procdir}/{self.year}{self.month:02d}{self.day:02d}'
        os.makedirs(self.procdirname, exist_ok=True)

    def grip_to_netcdf(self, VAR):
        """Convert raw GRIB files for a variable into sliced, unit-adjusted individual NetCDF files.

        Parameters:
            VAR (str): Variable identifier ('PRECIP', 'SRDS', 'T2M', 'D2M').
        """
        self.var = VAR
        # Convert and Simple Preprocessing to NetCDF
        ina_extent = (95,-10, 125, 5)
        grib_files = [
            os.path.join(self.base_dir, f)
            for f in os.listdir(self.base_dir)
            if f.endswith(".grib")
        ]
        grib_files = [f for f in grib_files if self.var in f]

        for grib_file in grib_files:
            nc_name_file = f'{grib_file[:-5]}.nc'
            #if os.path.exists(nc_name_file):
            #    continue

            ds = xr.load_dataset(grib_file, engine='cfgrib')
            ds = ds.sel(
                longitude=slice(ina_extent[0], ina_extent[2]),
                latitude=slice(ina_extent[3], ina_extent[1])
                )

            #cut_off_date = datetime(self.year, self.month, self.day)
            #ds = ds.sel(time=slice(cut_off_date, None))
            
            if self.var == 'PRECIP':
                ds = ds.rename_vars({'tp':'precip'})
                ds['precip'] = ds['precip'] * 1; ds['precip'].attrs['units'] = 'mm'
                
                ds['precip_realtime'] = ds['precip'].diff(dim='step')
                ds['precip_realtime'] = ds['precip_realtime'].fillna(ds['precip'].isel(step=0))

                #start_index_step = 4 if 'ECMWF' in grib_file else 3
                #ds = ds.isel(step=slice(start_index_step, None, 4)); 
                start_index_day = 1 if 'ECMWF' in grib_file else 0
                ds = ds.isel(step=slice(start_index_day, start_index_day+34))
           
            elif self.var == 'SRDS':
                ds = ds.rename_vars({'ssrd':'srds'})
                
                start_index_step = 1 if 'ECMWF' in grib_file else 0
                ds = ds.isel(step=slice(start_index_step, None, 1)); 
                ds = ds.isel(step=slice(0, 34))

            elif self.var in ['T2M', 'D2M']:
                temp_lower = self.var.lower()
                ds[temp_lower] = ds[temp_lower] - 273.15
                ds[temp_lower].attrs['units'] = 'Celcius'

                ds = ds.isel(step=slice(0, 34))

            if 'CONTROL' in grib_file:
                ds = ds.assign_coords(number=('number', [0]))

                if self.var == 'PRECIP':
                    target_vars = ['precip', 'precip_realtime']
                    for target_var in target_vars:
                        if target_var in ds.data_vars:
                            if 'number' not in ds[target_var].dims:
                                ds[target_var] = ds[target_var].expand_dims('number', axis=0).assign_coords(number=[0])
                            elif ds[target_var].dims[0] != 'number':
                                ds[target_var] = ds[target_var].transpose('number', ...)
                                if not np.array_equal(ds[target_var]['number'].values, np.array([0])):
                                    ds[target_var] = ds[target_var].assign_coords(number=[0])
                            print(f"Dimensions of dsco['{target_var}'] after modification: {ds}")
                        else:
                            print(f"Variable '{target_var}' not found in dsco.")

                elif self.var in ['SRDS','T2M', 'D2M']:
                    var_lower = self.var.lower()

                    if var_lower in ds.data_vars:
                        if 'number' not in ds[var_lower].dims:
                            ds[var_lower] = ds[var_lower].expand_dims('number', axis=0).assign_coords(number=[0])
                        elif ds[var_lower].dims[0] != 'number':
                            ds[var_lower] = ds[var_lower].transpose('number', ...)
                            if not np.array_equal(ds[var_lower]['number'].values, np.array([0])):
                                ds[var_lower] = ds[var_lower].assign_coords(number=[0])
                        print(f"Dimensions of dsco['{var_lower}'] after modification: {ds}")
                    else:
                        print(f"Variable '{var_lower}' not found in dsco.")

            ds.to_netcdf(nc_name_file, mode='w')

    def merge_netcdf(self, VAR):
        """Merge control and perturbed forecast NetCDF datasets into combined ensemble files.

        Parameters:
            VAR (str): Target variable identifier ('PRECIP', 'SRDS', 'T2M', 'D2M').
        """
        self.var = VAR

        # Merge NetCDF Dataset
        nc_files = [
            os.path.join(self.base_dir, f)
            for f in os.listdir(self.base_dir)
            if f.endswith(".nc")
        ]

        GCM_MODELS = ['JMA', 'KMA', 'ECMWF']
        for GCM_MODEL in GCM_MODELS:
            gcm_nc_files = [f for f in nc_files if GCM_MODEL in f]

            if len(gcm_nc_files) > 0:
                control_nc_files = [f for f in gcm_nc_files if 'CONTROL' in f]
                control_nc_files = [f for f in control_nc_files if self.var in f]
                
                perturbed_nc_files = [f for f in gcm_nc_files if 'PERTURBED' in f]
                perturbed_nc_files = [f for f in perturbed_nc_files if self.var in f]
                
                with xr.open_mfdataset(perturbed_nc_files, concat_dim='number', combine='nested') as perturbed:
                    with xr.open_dataset(control_nc_files[0]) as control:
                        ds = xr.concat([control, perturbed], dim='number')
                        ds.to_netcdf(f'{self.procdirname}/{self.var}_{GCM_MODEL}.nc', mode='w')


