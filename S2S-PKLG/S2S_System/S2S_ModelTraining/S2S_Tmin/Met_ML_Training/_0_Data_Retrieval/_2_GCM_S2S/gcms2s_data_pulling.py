"""CDS API monthly data retrieval engine for Met_ML GCM S2S training dataset.

This module provides the `data_pulling` class to download monthly GRIB forecast files directly into
`_DATA_GCM_S2S/RAW` with naming pattern `<YYYYMM>_<VAR>_<MODEL>_<TYPE>.grib` across target climate
models (ECMWF, JMA, KMA), significantly minimizing CDS request counts and avoiding system limits.
"""

import os
import sys
import calendar
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, Union, List
import polars as pl
import cdsapi

try:
    from .config import (
        RAW_DIR,
        EMAIL_API,
        API_URL,
        KEY_API,
        CONTROL_TYPE,
        PERTURBED_TYPE,
        ECMWF_CODE,
        JMA_CODE,
        KMA_CODE,
        ECMWF_STEPS,
        JMA_STEPS,
        KMA_STEPS,
        AREA,
        PRECIP_VAR_CODE,
        LEVEL_VAR_SURFACE,
        T2M_VAR_CODE,
        D2M_VAR_CODE,
        SRDS_VAR_CODE,
        TMIN_VAR_CODE,
        TMAX_VAR_CODE,
        WIND_VAR_CODE,
        DEFAULT_MODELS,
    )
except ImportError:
    from config import (
        RAW_DIR,
        EMAIL_API,
        API_URL,
        KEY_API,
        CONTROL_TYPE,
        PERTURBED_TYPE,
        ECMWF_CODE,
        JMA_CODE,
        KMA_CODE,
        ECMWF_STEPS,
        JMA_STEPS,
        KMA_STEPS,
        AREA,
        PRECIP_VAR_CODE,
        LEVEL_VAR_SURFACE,
        T2M_VAR_CODE,
        D2M_VAR_CODE,
        SRDS_VAR_CODE,
        TMIN_VAR_CODE,
        TMAX_VAR_CODE,
        WIND_VAR_CODE,
        DEFAULT_MODELS,
    )


class data_pulling:
    """Client class managing monthly/multi-day CDS API data downloads for S2S forecast models.

    Attributes:
        rawdir (str): Base raw output directory path (_DATA_GCM_S2S/RAW).
        year (int): Target year.
        month (int): Target month.
        days (list of str): List of days in the month (e.g. ['01', '02', ..., '31']).
        month_str (str): Month formatted as YYYYMM.
        API_URL (str): CDS API server URL.
        KEY_API (str): CDS API access key.
        EMAIL_API (str): User account email.
        LEVEL (str): Atmospheric level parameter (e.g. 'single_level').
        AREA (list): Bounding box spatial coordinates [N, W, S, E].
    """

    def __init__(
        self,
        RAW_DIR: Union[str, Path] = RAW_DIR,
        YEAR: Optional[int] = None,
        MONTH: Optional[int] = None,
        DAYS: Optional[List[Union[int, str]]] = None,
        TIME: Optional[Union[str, date, datetime]] = None,
        API_URL: str = API_URL,
        KEY_API: str = KEY_API,
        EMAIL_API: str = EMAIL_API,
        LEVEL: str = LEVEL_VAR_SURFACE,
        AREA: List[float] = AREA,
    ):
        """Initialize data_pulling client for a target month and optional day subset.

        Parameters:
            RAW_DIR (str or Path): Output raw directory path.
            YEAR (int, optional): Target year (e.g. 2025).
            MONTH (int, optional): Target month (e.g. 10).
            DAYS (list of int/str, optional): Target days in the month. If None, uses all days in the month.
            TIME (str, date, datetime, optional): Fallback single date reference if YEAR/MONTH not explicitly passed.
            API_URL (str): CDS API URL endpoint.
            KEY_API (str): CDS API key string.
            EMAIL_API (str): Account email address.
            LEVEL (str): Target level type.
            AREA (list): Bounding box coordinates [N, W, S, E].
        """
        self.rawdir = str(RAW_DIR)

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
            if DAYS is None:
                DAYS = [t_date.day]
        else:
            today = date.today()
            self.year = today.year
            self.month = today.month

        # Determine days list
        if DAYS is not None and len(DAYS) > 0:
            self.days = [f"{int(d):02d}" for d in DAYS]
        else:
            # All days of the month
            _, num_days = calendar.monthrange(self.year, self.month)
            self.days = [f"{d:02d}" for d in range(1, num_days + 1)]

        self.month_str = f"{self.year}{self.month:02d}"
        self.API_URL = API_URL
        self.KEY_API = KEY_API 
        self.EMAIL_API = EMAIL_API 
        self.LEVEL = LEVEL
        self.AREA = AREA

        self.main_dir = self.rawdir
        os.makedirs(self.main_dir, exist_ok=True)

    def pull_data_cdsapi_s2s(self, NAME_FILE: str, GCM_CODE: str, VAR_CODE: str, STEPS: List[str], TYPE: str):
        """Execute a single CDS API request for the target month/days and download the resulting GRIB file.

        Parameters:
            NAME_FILE (str): Output destination filepath for the downloaded GRIB file.
            GCM_CODE (str): Origin model code ('ecmwf', 'jma', 'kma').
            VAR_CODE (str): Target variable code string.
            STEPS (list of str): List of lead time step strings.
            TYPE (str): Forecast type ('control_forecast' or 'perturbed_forecast').
        """
        server = cdsapi.Client(
            url=self.API_URL,
            key=self.KEY_API
        )

        product_name = "s2s-forecasts"
        request = {
            "origin": GCM_CODE,
            "year": [str(self.year)],
            "month": [f"{self.month:02d}"],
            "day": self.days,
            "time": "00:00",
            "level_type": self.LEVEL,
            "variable": [VAR_CODE],
            "forecast_type": TYPE,
            "leadtime_hour": STEPS,
            "data_format": "grib",
            "area": self.AREA
        }

        print(f"[+] Sending CDS API request for {GCM_CODE} ({TYPE}) on {self.month_str} (Days: {len(self.days)})...")
        server.retrieve(product_name, request).download(NAME_FILE)

    def step_accumvar_gcm(self, MODEL: str = 'ECMWF', MODEL_TS: int = 100) -> List[str]:
        """Generate lead time step lists for accumulated variables (e.g. PRECIP, SRDS).

        Parameters:
            MODEL (str): GCM model identifier.
            MODEL_TS (int): Maximum forecast lead time steps in hours.

        Returns:
            list of str: List of lead time hour strings.
        """
        step = 24
        value_range = MODEL_TS / step + 1
        step_values = [i * step for i in range(0, int(value_range))]
        step_values = [f"{i}" for i in step_values if i <= 24 * 34] 
        steps = step_values if MODEL in ['ECMWF'] else step_values[1:]
        return steps

    def step_instantvar_gcm(self, MODEL: str = 'ECMWF', MODEL_TS: int = 100) -> List[str]:
        """Generate lead time range strings for instantaneous variables (e.g. T2M, D2M).

        Parameters:
            MODEL (str): GCM model identifier.
            MODEL_TS (int): Maximum forecast lead time in hours.

        Returns:
            list of str: List of lead time range strings in format 'start_end'.
        """
        step = 24
        step_ranges = [f"{i}_{i+step}" for i in range(0, MODEL_TS, step)]
        return step_ranges

    def pull_the_data(self, var: str, models: Optional[List[str]] = None) -> bool:
        """Download monthly control and perturbed forecasts for a variable across target GCM models.

        Parameters:
            var (str): Target variable identifier ('PRECIP', 'SRDS', 'T2M', 'D2M').
            models (list of str, optional): Models to pull ('JMA', 'KMA', 'ECMWF').

        Returns:
            bool: True if pulling succeeded or files already existed.
        """
        models_to_pull = models or DEFAULT_MODELS

        model_code_map = {
            'JMA': (JMA_CODE, JMA_STEPS),
            'KMA': (KMA_CODE, KMA_STEPS),
            'ECMWF': (ECMWF_CODE, ECMWF_STEPS)
        }

        for GCM in models_to_pull:
            if GCM not in model_code_map:
                continue

            GCM_CODE, GCM_STEP = model_code_map[GCM]

            # Resolve variable code and step bounds
            if var == 'PRECIP':
                var_code = PRECIP_VAR_CODE
                steps_lt = self.step_accumvar_gcm(MODEL=GCM, MODEL_TS=GCM_STEP)
            elif var == 'SRDS':
                var_code = SRDS_VAR_CODE
                steps_lt = self.step_accumvar_gcm(MODEL=GCM, MODEL_TS=GCM_STEP)
            elif var == 'T2M':
                var_code = T2M_VAR_CODE
                steps_lt = self.step_instantvar_gcm(MODEL=GCM, MODEL_TS=GCM_STEP)
            elif var == 'D2M':
                var_code = D2M_VAR_CODE
                steps_lt = self.step_instantvar_gcm(MODEL=GCM, MODEL_TS=GCM_STEP)
            elif var == 'TMIN':
                var_code = TMIN_VAR_CODE
                steps_lt = self.step_instantvar_gcm(MODEL=GCM, MODEL_TS=GCM_STEP)
            elif var == 'TMAX':
                var_code = TMAX_VAR_CODE
                steps_lt = self.step_instantvar_gcm(MODEL=GCM, MODEL_TS=GCM_STEP)
            elif var == 'WIND':
                var_code = WIND_VAR_CODE
                steps_lt = self.step_instantvar_gcm(MODEL=GCM, MODEL_TS=GCM_STEP)
            else:
                print(f"[WARN] Unsupported variable: {var}")
                continue

            # 1. CONTROL FORECAST: <RAW_DIR>/<YYYYMM>_<VAR>_<GCM>_CONTROL.grib
            control_file = f"{self.main_dir}/{self.month_str}_{var}_{GCM}_CONTROL.grib"
            control_nc = f"{self.main_dir}/{self.month_str}_{var}_{GCM}_CONTROL.nc"

            if os.path.exists(control_file) and os.path.getsize(control_file) > 1000:
                print(f"  [✓] Existing CONTROL GRIB found: {os.path.basename(control_file)}")
            elif os.path.exists(control_nc) and os.path.getsize(control_nc) > 1000:
                print(f"  [✓] Existing CONTROL NC found: {os.path.basename(control_nc)}")
            else:
                self.pull_data_cdsapi_s2s(
                    GCM_CODE=GCM_CODE,
                    TYPE=CONTROL_TYPE,
                    VAR_CODE=var_code,
                    STEPS=steps_lt,
                    NAME_FILE=control_file
                )

            # 2. PERTURBED FORECAST: <RAW_DIR>/<YYYYMM>_<VAR>_<GCM>_PERTURBED.grib
            perturbed_file = f"{self.main_dir}/{self.month_str}_{var}_{GCM}_PERTURBED.grib"
            perturbed_nc = f"{self.main_dir}/{self.month_str}_{var}_{GCM}_PERTURBED.nc"

            if os.path.exists(perturbed_file) and os.path.getsize(perturbed_file) > 1000:
                print(f"  [✓] Existing PERTURBED GRIB found: {os.path.basename(perturbed_file)}")
            elif os.path.exists(perturbed_nc) and os.path.getsize(perturbed_nc) > 1000:
                print(f"  [✓] Existing PERTURBED NC found: {os.path.basename(perturbed_nc)}")
            else:
                self.pull_data_cdsapi_s2s(
                    GCM_CODE=GCM_CODE,
                    TYPE=PERTURBED_TYPE,
                    VAR_CODE=var_code,
                    STEPS=steps_lt,
                    NAME_FILE=perturbed_file
                )

        return True
