"""CDS API data retrieval engine for GCM S2S datasets.

This module provides the `data_pulling` class to construct CDS API requests and download
raw GRIB files for control and perturbed forecasts across different climate models.
"""

import os
from datetime import datetime, date, timedelta
from pathlib import Path
import polars as pl
import time
import random
import cdsapi
try:
    from .config import *
except ImportError:
    from config import *

class data_pulling():
    """Client class managing CDS API data downloads for S2S forecast models.

    Attributes:
        rawdir (str): Base raw output directory path.
        time (datetime): Execution reference datetime.
        API_URL (str): CDS API server URL.
        KEY_API (str): CDS API access key.
        EMAIL_API (str): User account email associated with API access.
        LEVEL (str): Atmospheric level parameter (e.g. 'single_level').
        AREA (list): Bounding box spatial coordinates [North, West, South, East].
        LATENCY (int): Data retrieval latency in days.
        DAY (int): Adjusted target day.
        MONTH (int): Adjusted target month.
        YEAR (int): Adjusted target year.
        main_dir (str): Target directory path for storing downloaded GRIB files.
    """
    def __init__(self, RAW_DIR, TIME, API_URL, KEY_API, EMAIL_API, LEVEL, AREA, LATENCY=LATENCY_PULLING_DAYS):
        """Initialize data_pulling client.

        Parameters:
            RAW_DIR (str): Output raw directory path.
            TIME (str or datetime): Forecast initialization reference datetime.
            API_URL (str): CDS API URL endpoint.
            KEY_API (str): CDS API key string.
            EMAIL_API (str): Account email address.
            LEVEL (str): Target level type.
            AREA (list): Bounding box coordinates [N, W, S, E].
            LATENCY (int, optional): Retrieval latency in days. Defaults to LATENCY_PULLING_DAYS.
        """
        self.rawdir = RAW_DIR
        if isinstance(TIME, datetime):
            self.time = TIME
        elif isinstance(TIME, date):
            self.time = datetime.combine(TIME, datetime.min.time())
        else:
            try:
                self.time = datetime.strptime(str(TIME).strip(), "%Y%m%d")
            except ValueError:
                self.time = datetime.fromisoformat(str(TIME).strip())

        self.API_URL = API_URL
        self.KEY_API = KEY_API 
        self.EMAIL_API = EMAIL_API 


        self.LEVEL = LEVEL
        self.AREA = AREA
        
        self.LATENCY = LATENCY
        
        # Set Time
        daytime = (self.time - timedelta(days=self.LATENCY)); 
        self.DAY = daytime.day; self.MONTH = daytime.month; self.YEAR = daytime.year

        # Set Directory
        self.main_dir = f'{self.rawdir}/{self.YEAR}{self.MONTH:02d}{self.DAY:02d}'
        os.makedirs(f'{self.main_dir}', exist_ok=True)

    def pull_data_cdsapi_s2s(self, NAME_FILE, GCM_CODE, VAR_CODE, STEPS, TYPE, max_retries=5, base_delay=10.0):
        """Execute a single CDS API request with exponential backoff retry and download the resulting GRIB file.

        Parameters:
            NAME_FILE (str): Output destination filepath for the downloaded GRIB file.
            GCM_CODE (str): Origin model code ('ecmwf', 'jma', 'kma').
            VAR_CODE (str): Target variable code string.
            STEPS (list of str): List of lead time step strings.
            TYPE (str): Forecast type ('control_forecast' or 'perturbed_forecast').
            max_retries (int): Maximum number of retry attempts upon failure (default: 5).
            base_delay (float): Initial backoff delay in seconds (default: 10.0s).
        """
        self.GCM_CODE = GCM_CODE
        self.STEPS = STEPS
        self.TYPE = TYPE 
        self.NAME_FILE = NAME_FILE
        self.VAR_CODE = VAR_CODE

        server = cdsapi.Client(
            url=self.API_URL,
            key=self.KEY_API
        )

        product_name = "s2s-forecasts"
        request = {
            "origin": self.GCM_CODE,
            "year": self.YEAR, "month": self.MONTH, "day": self.DAY,
            "time": "00:00", "level_type": self.LEVEL,
            "variable": [self.VAR_CODE],
            "forecast_type": self.TYPE, "leadtime_hour": self.STEPS,
            "data_format": "grib", "area": self.AREA
        }

        print(f"[*] CDS API Request [{self.GCM_CODE} {self.VAR_CODE} {self.TYPE}] Destination: {os.path.basename(self.NAME_FILE)}")
        for k, v in request.items():
            print(f"    {k} : {v}")

        temp_download_file = f"{self.NAME_FILE}.part"

        for attempt in range(1, max_retries + 1):
            try:
                print(f"[CDS API] Attempt {attempt}/{max_retries} downloading to temporary file...")
                server.retrieve(product_name, request).download(temp_download_file)

                if os.path.exists(temp_download_file) and os.path.getsize(temp_download_file) > 0:
                    if os.path.exists(self.NAME_FILE):
                        os.unlink(self.NAME_FILE)
                    os.rename(temp_download_file, self.NAME_FILE)
                    file_sz_mb = os.path.getsize(self.NAME_FILE) / (1024 * 1024)
                    print(f"[+] [CDS API SUCCESS] Saved: {self.NAME_FILE} ({file_sz_mb:.2f} MB)")
                    return
                else:
                    raise RuntimeError("Downloaded file is empty (0 bytes)")

            except Exception as exc:
                print(f"[!] [CDS API WARNING] Attempt {attempt}/{max_retries} failed: {exc}")
                if os.path.exists(temp_download_file):
                    try:
                        os.unlink(temp_download_file)
                    except OSError:
                        pass

                if attempt < max_retries:
                    backoff = base_delay * (2 ** (attempt - 1)) + random.uniform(1.0, 5.0)
                    print(f"[*] Waiting {backoff:.1f}s before retrying CDS API request...")
                    time.sleep(backoff)
                else:
                    print(f"[x] [CDS API ERROR] All {max_retries} attempts failed for {self.NAME_FILE}")
                    raise

    def step_accumvar_gcm(self, MODEL='ECMWF', MODEL_TS=100):
        """Generate lead time step lists for accumulated variables (e.g. PRECIP, SRDS).

        Parameters:
            MODEL (str, optional): GCM model identifier. Defaults to 'ECMWF'.
            MODEL_TS (int, optional): Maximum forecast lead time steps in hours. Defaults to 100.

        Returns:
            list of str: List of lead time hour strings.
        """
        step = 24; value_range = MODEL_TS / step + 1
        step_values = [i * step for i in range(0, int(value_range))]
        step_values = [f"{i}" for i in step_values if i <= 24 * 34] 
        steps = step_values if MODEL in ['ECMWF'] else step_values[1:]
        return steps

    def step_instantvar_gcm(self, MODEL='ECMWF', MODEL_TS=100):
        """Generate lead time range strings for instantaneous variables (e.g. T2M, D2M).

        Parameters:
            MODEL (str, optional): GCM model identifier. Defaults to 'ECMWF'.
            MODEL_TS (int, optional): Maximum forecast lead time in hours. Defaults to 100.

        Returns:
            list of str: List of lead time range strings in format 'start_end'.
        """
        step = 24; step_ranges = [f"{i}_{i+step}" for i in range(0, MODEL_TS, step)]
        return step_ranges
    
    def pull_the_data(self, var):
        """Loop through supported GCM models and download control and perturbed forecasts for a variable.

        Parameters:
            var (str): Target variable identifier ('PRECIP', 'SRDS', 'T2M', 'D2M').
        """
        self.var = var
        GCM_MODEL = ['JMA', 'KMA','ECMWF']
        GCM_CODES = [JMA_CODE, KMA_CODE, ECMWF_CODE]
        GCM_STEPS = [JMA_STEPS, KMA_STEPS, ECMWF_STEPS]

        for GCM, GCM_CODE, GCM_STEP in zip(GCM_MODEL, GCM_CODES, GCM_STEPS):
            
            # CONTROL FORECAST
            CONTROL_DIR = f'{self.main_dir}/{self.var}_{GCM}_CONTROL.grib'
            if self.var in ['PRECIP', 'SRDS']:
                GCM_STEPS_LT = self.step_accumvar_gcm(MODEL=GCM, MODEL_TS=GCM_STEP)
                if self.var == 'PRECIP':
                    self.VAR_CODE = PRECIP_VAR_CODE
                elif self.var == 'SRDS':
                    self.VAR_CODE = SRDS_VAR_CODE
            elif self.var in ['T2M', 'D2M']:
                GCM_STEPS_LT = self.step_instantvar_gcm(MODEL=GCM, MODEL_TS=GCM_STEP)
                if self.var == 'T2M':
                    self.VAR_CODE = T2M_VAR_CODE
                elif self.var == 'D2M':
                    self.VAR_CODE = D2M_VAR_CODE
            
            if os.path.exists(CONTROL_DIR) and os.path.getsize(CONTROL_DIR) > 0:
                continue
            elif os.path.exists(f"{CONTROL_DIR[:-5]}.nc") and os.path.getsize(f"{CONTROL_DIR[:-5]}.nc") > 0:
                continue
            else:
                self.pull_data_cdsapi_s2s(
                    GCM_CODE=GCM_CODE, TYPE=CONTROL_TYPE, VAR_CODE=self.VAR_CODE,
                    STEPS=GCM_STEPS_LT, NAME_FILE=CONTROL_DIR)
            
            # PERTURBED FORECAST
            PERTURBED_DIR = f'{self.main_dir}/{self.var}_{GCM}_PERTURBED.grib'
            if os.path.exists(PERTURBED_DIR) and os.path.getsize(PERTURBED_DIR) > 0:
                continue
            elif os.path.exists(f"{PERTURBED_DIR[:-5]}.nc") and os.path.getsize(f"{PERTURBED_DIR[:-5]}.nc") > 0:
                continue
            else:
                self.pull_data_cdsapi_s2s(
                    GCM_CODE=GCM_CODE,  TYPE=PERTURBED_TYPE, VAR_CODE=self.VAR_CODE,
                    STEPS=GCM_STEPS_LT, NAME_FILE=PERTURBED_DIR)
