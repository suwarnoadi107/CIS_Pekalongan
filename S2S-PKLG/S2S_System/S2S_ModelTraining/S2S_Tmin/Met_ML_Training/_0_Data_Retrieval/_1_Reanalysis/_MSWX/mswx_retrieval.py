"""MSWX Satellite & Multi-Source Temperature (Tavg) and Relative Humidity Retrieval Engine.

This module automates the retrieval, subsetting, and consolidation of MSWX V1.00
Daily Temperature (air_temperature in °C) and Relative Humidity (relative_humidity in %)
gridded datasets directly from Google Drive:
1. Queries Google Drive folders (`Past` and `NRT` daily catalogs) for target `YYYYJJJ.nc` files.
2. Caches catalog listings locally in `.cache/` to accelerate subsequent runs.
3. Concurrently downloads raw global NetCDF rasters to a temporary directory.
4. Slices the target meteorological variable precisely to the Central Java domain.
5. Consolidates daily slices into clean monthly NetCDF time-series in `_DATASET_NEW/_DATA_MSWX/`:
   - `mswx_tavg_{year}_{month:02d}.nc` (air_temperature in °C)
   - `mswx_relhum_{year}_{month:02d}.nc` (relative_humidity in %)
6. Automatically purges raw global NetCDFs immediately.
"""

import os
import sys
import json
import shutil
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, Union, List, Tuple, Dict, Any

import requests
import xarray as xr
import numpy as np
import polars as pl
import gdown
from gdown.download_folder import _parse_embedded_folder_view, _get_session

# Global mutex to prevent concurrent C-library calls into NetCDF4 / libhdf5
_NETCDF_LOCK = threading.Lock()

try:
    from .config import (
        MSWX_NEW_DIR,
        MSWX_RAW_DIR,
        MSWX_PROCESSED_DIR,
        MSWX_NRT_TMIN_DAILY_ID,
        MSWX_PAST_TMIN_DAILY_ID,
        MSWX_NRT_TMAX_DAILY_ID,
        MSWX_PAST_TMAX_DAILY_ID,
        MSWX_NRT_TEMP_DAILY_ID,
        MSWX_PAST_TEMP_DAILY_ID,
        MSWX_NRT_RELHUM_DAILY_ID,
        MSWX_PAST_RELHUM_DAILY_ID,
        MSWX_NRT_SWD_DAILY_ID,
        MSWX_PAST_SWD_DAILY_ID,
        MSWX_NRT_WIND_DAILY_ID,
        MSWX_PAST_WIND_DAILY_ID,
        CACHE_DIR,
        CENTRAL_JAVA_EXTENT,
        START_DATE,
        END_DATE,
        LOGS_DIR,
    )
except (ImportError, ValueError):
    current_dir = Path(__file__).resolve().parent
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    from config import (
        MSWX_NEW_DIR,
        MSWX_RAW_DIR,
        MSWX_PROCESSED_DIR,
        MSWX_GDRIVE_ROOT_ID,
        MSWX_NRT_TMIN_DAILY_ID,
        MSWX_PAST_TMIN_DAILY_ID,
        MSWX_NRT_TMAX_DAILY_ID,
        MSWX_PAST_TMAX_DAILY_ID,
        MSWX_NRT_TEMP_DAILY_ID,
        MSWX_PAST_TEMP_DAILY_ID,
        MSWX_NRT_RELHUM_DAILY_ID,
        MSWX_PAST_RELHUM_DAILY_ID,
        MSWX_NRT_SWD_DAILY_ID,
        MSWX_PAST_SWD_DAILY_ID,
        MSWX_NRT_WIND_DAILY_ID,
        MSWX_PAST_WIND_DAILY_ID,
        CACHE_DIR,
        CENTRAL_JAVA_EXTENT,
        START_DATE,
        END_DATE,
        LOGS_DIR,
    )

try:
    from retrieval_history import RetrievalHistoryManager
except ImportError:
    for parent in Path(__file__).resolve().parents:
        if (parent / "retrieval_history.py").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            from retrieval_history import RetrievalHistoryManager
            break


# Variable catalog and processing configurations
VARIABLE_CONFIG = {
    "Tmin": {
        "nrt_id": MSWX_NRT_TMIN_DAILY_ID,
        "past_id": MSWX_PAST_TMIN_DAILY_ID,
        "var_candidates": ["air_temperature", "tmin", "temp", "tair", "temperature"],
        "std_name": "air_temperature",
        "units": "degree_Celsius",
        "long_name": "Daily Minimum Near-Surface Air Temperature (MSWX V1.00)",
        "file_prefix": "mswx_tmin",
        "cache_file": "catalog_tmin.json",
    },
    "Tmax": {
        "nrt_id": MSWX_NRT_TMAX_DAILY_ID,
        "past_id": MSWX_PAST_TMAX_DAILY_ID,
        "var_candidates": ["air_temperature", "tmax", "temp", "tair", "temperature"],
        "std_name": "air_temperature",
        "units": "degree_Celsius",
        "long_name": "Daily Maximum Near-Surface Air Temperature (MSWX V1.00)",
        "file_prefix": "mswx_tmax",
        "cache_file": "catalog_tmax.json",
    },
    "Temp": {
        "nrt_id": MSWX_NRT_TEMP_DAILY_ID,
        "past_id": MSWX_PAST_TEMP_DAILY_ID,
        "var_candidates": ["air_temperature", "temp", "tavg", "tair", "temperature"],
        "std_name": "air_temperature",
        "units": "degree_Celsius",
        "long_name": "Daily Mean Near-Surface Air Temperature (MSWX V1.00)",
        "file_prefix": "mswx_tavg",
        "cache_file": "catalog_temp.json",
    },
    "RelHum": {
        "nrt_id": MSWX_NRT_RELHUM_DAILY_ID,
        "past_id": MSWX_PAST_RELHUM_DAILY_ID,
        "var_candidates": ["relative_humidity", "RelHum", "rel_hum", "rh"],
        "std_name": "relative_humidity",
        "units": "%",
        "long_name": "Near-Surface Relative Humidity (MSWX V1.00)",
        "file_prefix": "mswx_relhum",
        "cache_file": "catalog_relhum.json",
    },
    "SWd": {
        "nrt_id": MSWX_NRT_SWD_DAILY_ID,
        "past_id": MSWX_PAST_SWD_DAILY_ID,
        "var_candidates": ["downward_shortwave_flux", "SWdown", "swd", "ssrd", "rsds", "sw_down"],
        "std_name": "surface_downwelling_shortwave_flux_in_air",
        "units": "W m-2",
        "long_name": "Daily Surface Downwelling Shortwave Radiation (MSWX V1.00)",
        "file_prefix": "mswx_ssrd",
        "cache_file": "catalog_swd.json",
    },
    "Wind": {
        "nrt_id": MSWX_NRT_WIND_DAILY_ID,
        "past_id": MSWX_PAST_WIND_DAILY_ID,
        "var_candidates": ["wind_speed", "Wind", "ws", "sfcWind", "wind"],
        "std_name": "wind_speed",
        "units": "m s-1",
        "long_name": "Daily 10m Wind Speed (MSWX V1.00)",
        "file_prefix": "mswx_wind",
        "cache_file": "catalog_wind.json",
    },
}


def resolve_var_key(variable: str) -> str:
    """Map user-provided variable name to canonical VARIABLE_CONFIG key."""
    v = str(variable).lower().strip()
    if "tmax" in v or "max" in v:
        return "Tmax"
    elif "tmin" in v or "min" in v:
        return "Tmin"
    elif "swd" in v or "ssrd" in v or "solar" in v or "radiation" in v:
        return "SWd"
    elif "wind" in v or "ws" in v:
        return "Wind"
    elif v.startswith("temp") or v.startswith("tavg"):
        return "Temp"
    else:
        return "RelHum"


class MSWXRetrieval:
    """High-performance downloader and preprocessor for MSWX Temperature & RelHum datasets."""

    def __init__(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        extent: Optional[Tuple[float, float, float, float]] = None,
        max_workers: int = 1,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
        num_workers: Optional[int] = None,
    ):
        """Initialize MSWX Retrieval processor.

        Parameters:
            output_dir: Destination folder for processed NetCDFs (defaults to _DATASET_NEW/_DATA_MSWX).
            extent: Spatial bounding box (lon_min, lat_min, lon_max, lat_max).
            max_workers: Number of concurrent worker threads.
            start_date: Optional default start date.
            end_date: Optional default end date.
            num_workers: Alias for max_workers.
        """
        self.output_dir = Path(output_dir or MSWX_NEW_DIR)
        self.temp_raw_dir = self.output_dir / ".temp_raw"
        self.extent = extent or CENTRAL_JAVA_EXTENT
        self.max_workers = num_workers if num_workers is not None else max_workers
        self.start_date = self._parse_date(start_date) if start_date else START_DATE
        self.end_date = self._parse_date(end_date) if end_date else END_DATE

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.temp_raw_dir, exist_ok=True)
        os.makedirs(LOGS_DIR, exist_ok=True)
        os.makedirs(CACHE_DIR, exist_ok=True)

        self.drive_catalogs: Dict[str, Dict[str, str]] = {}
        self._session = None

        # History tracker
        try:
            self.history_mgr = RetrievalHistoryManager()
        except Exception:
            self.history_mgr = None

    def run(
        self,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
        variable: Optional[str] = None,
        variables: Optional[List[str]] = None,
    ) -> List[Path]:
        """Convenience entry point matching orchestrator signature."""
        return self.process_date_range(start_date or self.start_date, end_date or self.end_date, variable=variable, variables=variables)

    @staticmethod
    def _parse_date(target: Union[str, date, datetime]) -> date:
        """Parse arbitrary date input into standard date object."""
        if isinstance(target, datetime):
            return target.date()
        if isinstance(target, date):
            return target
        clean_str = str(target).strip()[:10]
        return datetime.strptime(clean_str, "%Y-%m-%d").date()

    @staticmethod
    def date_to_filename(d: date) -> str:
        """Convert a date to MSWX standard filename format (YYYYJJJ.nc)."""
        doy = d.timetuple().tm_yday
        return f"{d.year}{doy:03d}.nc"

    def _init_session(self):
        """Initialize requests session configured for Google Drive transfers."""
        if self._session is None:
            user_agent = (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            )
            self._session, _ = _get_session(proxy=None, use_cookies=True, user_agent=user_agent)

    def load_drive_catalog(
        self,
        variable: str = "Tmin",
        force_refresh: bool = False,
        query_past_if_needed: bool = False,
        min_year: int = 2021,
    ) -> Dict[str, str]:
        """Fetch and cache Google Drive file IDs for the specified variable (NRT and Past)."""
        var_key = resolve_var_key(variable)
        if var_key in self.drive_catalogs and not force_refresh:
            return self.drive_catalogs[var_key]

        cfg = VARIABLE_CONFIG[var_key]
        cache_path = CACHE_DIR / cfg["cache_file"]

        catalog: Dict[str, str] = {}
        cache_loaded = False

        if cache_path.exists() and not force_refresh:
            try:
                with open(cache_path, "r", encoding="utf-8") as fp:
                    catalog = json.load(fp)
                if catalog:
                    cache_loaded = True
                    print(f"  [✓] Loaded cached catalog for MSWX {var_key}: {len(catalog)} files from {cache_path.name}")
            except Exception as e:
                print(f"  [!] Cache load error for {var_key}: {e}")

        # If cache was missing or force_refresh is requested, fetch from Google Drive
        if not cache_loaded:
            self._init_session()
            print(f"[*] Inspecting MSWX Google Drive catalogs ({var_key} NRT & Past Daily)...")

            # 1. Fetch NRT Daily items (Near Real-Time)
            try:
                _, items_nrt = _parse_embedded_folder_view(self._session, cfg["nrt_id"])
                for file_id, name, _ in items_nrt:
                    if name.endswith(".nc"):
                        catalog[name] = file_id
                print(f"  [✓] Cataloged {len(items_nrt)} files from NRT {var_key} Daily folder.")
            except Exception as e:
                print(f"  [!] Warning: Failed to catalog NRT {var_key} folder: {e}")

            # 2. Fetch Past Daily items if min_year < 2021 or query_past_if_needed
            if query_past_if_needed or min_year < 2021:
                try:
                    _, items_past = _parse_embedded_folder_view(self._session, cfg["past_id"])
                    for file_id, name, _ in items_past:
                        if name.endswith(".nc") and name not in catalog:
                            catalog[name] = file_id
                    print(f"  [✓] Cataloged {len(items_past)} files from Past {var_key} Daily folder.")
                except Exception as e:
                    print(f"  [!] Warning: Failed to catalog Past {var_key} folder: {e}")

            # Save to cache
            if catalog:
                try:
                    with open(cache_path, "w", encoding="utf-8") as fp:
                        json.dump(catalog, fp)
                    print(f"  [✓] Saved {len(catalog)} file IDs to {cache_path}")
                except Exception as e:
                    print(f"  [!] Failed to save cache: {e}")

        self.drive_catalogs[var_key] = catalog
        return catalog

    def download_daily_netcdf(self, target_date: date, variable: str = "Tmin") -> Optional[Path]:
        """Download remote MSWX global NetCDF from Google Drive to local temp directory with timeout."""
        var_key = resolve_var_key(variable)
        fname = self.date_to_filename(target_date)
        cat = self.load_drive_catalog(var_key, min_year=target_date.year)
        file_id = cat.get(fname)

        if not file_id:
            # If not in catalog and date < 2021, try fetching Past catalog if not done yet
            if target_date.year < 2021:
                cat = self.load_drive_catalog(var_key, force_refresh=True, query_past_if_needed=True)
                file_id = cat.get(fname)
            if not file_id:
                return None

        local_nc = self.temp_raw_dir / f"{var_key}_{fname}"
        if local_nc.exists() and local_nc.stat().st_size > 1024:
            return local_nc

        # 1. Direct stream download using requests
        try:
            direct_url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            }
            resp = requests.get(direct_url, headers=headers, timeout=15)
            if resp.status_code == 200 and len(resp.content) > 1024:
                with open(local_nc, "wb") as f:
                    f.write(resp.content)
                return local_nc
        except Exception:
            pass

        # 2. Fallback with gdown
        url = f"https://drive.google.com/uc?id={file_id}"
        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(gdown.download, url=url, output=str(local_nc), quiet=True)
                fut.result(timeout=20)
                if local_nc.exists() and local_nc.stat().st_size > 1024:
                    return local_nc
        except Exception:
            pass

        return None

    def process_date(
        self,
        target_date: Union[str, date, datetime],
        variable: str = "Tmin",
    ) -> Optional[xr.Dataset]:
        """Download global MSWX NetCDF, crop to domain, return in-memory Dataset, and delete raw file."""
        var_key = resolve_var_key(variable)
        cfg = VARIABLE_CONFIG[var_key]
        d = self._parse_date(target_date)
        raw_nc = self.download_daily_netcdf(d, variable=var_key)

        if not raw_nc or not raw_nc.exists():
            return None

        try:
            with _NETCDF_LOCK:
                with xr.open_dataset(raw_nc) as ds:
                    var_name = None
                    for c in cfg["var_candidates"]:
                        if c in ds.data_vars:
                            var_name = c
                            break
                    if var_name is None:
                        var_name = list(ds.data_vars.keys())[0]

                    lat_name = "lat" if "lat" in ds.coords else "latitude"
                    lon_name = "lon" if "lon" in ds.coords else "longitude"

                    lats = ds[lat_name].values
                    lon_min, lon_max = self.extent[0], self.extent[2]
                    lat_min, lat_max = min(self.extent[1], self.extent[3]), max(self.extent[1], self.extent[3])

                    lat_slice = slice(lat_max, lat_min) if lats[0] > lats[-1] else slice(lat_min, lat_max)
                    subset_dict = {lon_name: slice(lon_min, lon_max), lat_name: lat_slice}
                    cropped_ds = ds[[var_name]].sel(**subset_dict).load()

                    std_var = cfg["std_name"]
                    if var_name != std_var:
                        cropped_ds = cropped_ds.rename({var_name: std_var})
                    if lat_name != "latitude":
                        cropped_ds = cropped_ds.rename({lat_name: "latitude"})
                    if lon_name != "longitude":
                        cropped_ds = cropped_ds.rename({lon_name: "longitude"})

                    cropped_ds[std_var].attrs["units"] = cfg["units"]
                    cropped_ds[std_var].attrs["long_name"] = cfg["long_name"]

            # Immediately delete raw global NetCDF
            if raw_nc.exists():
                raw_nc.unlink()

            return cropped_ds

        except Exception as e:
            if raw_nc.exists():
                raw_nc.unlink()
            return None

    def process_month(
        self,
        year: int,
        month: int,
        days_list: List[date],
        variable: str = "Tmin",
    ) -> Optional[Path]:
        """Process all days of a month concurrently and persist a single consolidated monthly NetCDF."""
        var_key = resolve_var_key(variable)
        cfg = VARIABLE_CONFIG[var_key]
        month_nc = self.output_dir / f"{cfg['file_prefix']}_{year}_{month:02d}.nc"
        temp_nc = self.output_dir / f"{cfg['file_prefix']}_{year}_{month:02d}.nc.tmp"

        # 1. Smart Check: If RelHum and present in S2S_Precip, ensure symlink
        if var_key == "RelHum" and not month_nc.exists():
            tavg_p = Path(__file__).resolve().parents[4]
            precip_p = tavg_p.parent / "S2S_Precip" if (tavg_p.parent / "S2S_Precip").exists() else tavg_p.parent / "S2S_System"
            s2s_sys_nc = precip_p / "Met_ML_Training" / "_DATASET_NEW" / "_DATA_MSWX" / month_nc.name
            if s2s_sys_nc.exists():
                try:
                    os.symlink(s2s_sys_nc, month_nc)
                    print(f"  [✓] Linked existing MSWX RelHum from S2S_Precip: {month_nc.name}")
                except Exception:
                    shutil.copy2(s2s_sys_nc, month_nc)

        # Check existing cached dates in monthly NetCDF
        cached_datasets: List[xr.Dataset] = []
        days_to_download: List[date] = []

        if month_nc.exists():
            try:
                with _NETCDF_LOCK:
                    with xr.open_dataset(month_nc) as existing_ds:
                        existing_loaded = existing_ds.load()

                cached_dates = set()
                if "time" in existing_loaded.coords:
                    cached_dates = {datetime.fromisoformat(str(t)[:10]).date() for t in existing_loaded.time.values}

                std_var = cfg["std_name"]
                for d in days_list:
                    if d in cached_dates:
                        dt64 = np.datetime64(d.strftime("%Y-%m-%d"))
                        try:
                            day_slice = existing_loaded.sel(time=[dt64])
                            v_name = std_var if std_var in day_slice else list(day_slice.data_vars.keys())[0]
                            if not np.isnan(day_slice[v_name].values).all():
                                cached_datasets.append(day_slice)
                                if self.history_mgr:
                                    self.history_mgr.record_date(
                                        "mswx",
                                        d,
                                        status="SUCCESS",
                                        sub_key=var_key,
                                        file_path=month_nc.name,
                                        details="Verified existing record in monthly NetCDF"
                                    )
                                print(f"  [~] CACHED ({var_key}): {d.strftime('%Y-%m-%d')} (Already in {month_nc.name})")
                                continue
                        except Exception:
                            pass
                    days_to_download.append(d)
            except Exception as e:
                print(f"  [*] Notice: Could not read existing {month_nc.name} ({e}), downloading all days.")
                days_to_download = list(days_list)
        else:
            days_to_download = list(days_list)

        # If all days are already cached, return immediately
        if not days_to_download and cached_datasets:
            print(f"  [✓] MSWX {var_key} {year}-{month:02d} already complete in {month_nc.name} ({len(days_list)} days). Skipping redundant download.")
            if self.history_mgr:
                self.history_mgr.save()
            return month_nc

        print(f"\n[+] Processing MSWX {var_key} {year}-{month:02d} ({len(days_to_download)} missing of {len(days_list)} days) with {self.max_workers} parallel workers...")

        daily_datasets: List[xr.Dataset] = list(cached_datasets)
        if days_to_download:
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_to_date = {executor.submit(self.process_date, d, var_key): d for d in days_to_download}
                for future in as_completed(future_to_date):
                    d = future_to_date[future]
                    try:
                        ds = future.result()
                        if ds is not None:
                            daily_datasets.append(ds)
                            if self.history_mgr:
                                self.history_mgr.record_date(
                                    "mswx",
                                    d,
                                    status="SUCCESS",
                                    sub_key=var_key,
                                    file_path=month_nc.name,
                                    details="Retrieved from Google Drive"
                                )
                            print(f"  [✓] Processed ({var_key}): {d.strftime('%Y-%m-%d')} ({self.date_to_filename(d)})")
                        else:
                            if self.history_mgr:
                                self.history_mgr.record_date(
                                    "mswx",
                                    d,
                                    status="MISSING",
                                    sub_key=var_key,
                                    file_path="",
                                    details="Not found in Google Drive archive"
                                )
                            print(f"  [!] Missing/Failed ({var_key}): {d.strftime('%Y-%m-%d')}")
                    except Exception as e:
                        if self.history_mgr:
                            self.history_mgr.record_date(
                                "mswx",
                                d,
                                status="FAILED",
                                sub_key=var_key,
                                file_path="",
                                details=str(e)
                            )
                        print(f"  [!] Error on {d.strftime('%Y-%m-%d')}: {e}")

        if not daily_datasets:
            print(f"[!] No MSWX {var_key} data acquired for {year}-{month:02d}")
            return None

        # Sort chronologically by time coordinate
        daily_datasets.sort(key=lambda d: d.time.values[0])

        # Concatenate along time dimension
        combined_ds = xr.concat(daily_datasets, dim="time")
        combined_ds = combined_ds.drop_duplicates(dim="time")
        combined_ds.attrs["title"] = f"MSWX V1.00 Monthly Consolidated {var_key} (Central Java Subgrid)"
        combined_ds.attrs["source"] = "GloH2O / Hylke Beck (Google Drive Archive)"
        combined_ds.attrs["history"] = f"Processed on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        combined_ds.attrs["spatial_extent"] = f"Lon: [{self.extent[0]}, {self.extent[2]}], Lat: [{self.extent[1]}, {self.extent[3]}]"

        try:
            with _NETCDF_LOCK:
                combined_ds.to_netcdf(temp_nc)
                combined_ds.close()
            if temp_nc.exists():
                os.replace(temp_nc, month_nc)
        except Exception as e:
            if temp_nc.exists():
                temp_nc.unlink()
            raise IOError(f"Failed to write NetCDF {month_nc}: {e}")

        if self.history_mgr:
            self.history_mgr.save()

        print(f"[✓] Saved consolidated monthly NetCDF: {month_nc.name} ({month_nc.stat().st_size / 1e3:.1f} KB, {len(combined_ds.time)} time steps)")
        return month_nc

    def process_date_range(
        self,
        start_date: Union[str, date, datetime],
        end_date: Union[str, date, datetime],
        variable: Optional[str] = None,
        variables: Optional[List[str]] = None,
    ) -> List[Path]:
        """Batch process MSWX daily rasters grouped by month with concurrent worker threads."""
        start_d = self._parse_date(start_date)
        end_d = self._parse_date(end_date)
        total_days = (end_d - start_d).days + 1
        all_dates = [start_d + timedelta(days=i) for i in range(total_days)]

        if variable:
            target_vars = [variable]
        elif variables:
            target_vars = variables
        else:
            # Default: retrieve all 6 MSWX variables
            target_vars = ["Temp", "RelHum", "Tmin", "Tmax", "Wind", "SWd"]

        all_results: List[Path] = []

        from collections import defaultdict
        month_groups: Dict[Tuple[int, int], List[date]] = defaultdict(list)
        for d in all_dates:
            month_groups[(d.year, d.month)].append(d)

        for target_var in target_vars:
            var_key = resolve_var_key(target_var)
            cfg = VARIABLE_CONFIG[var_key]
            print("=" * 75)
            print(f"🛰️  STARTING MSWX {var_key.upper()} GOOGLE DRIVE RETRIEVAL & PROCESSING")
            print(f"[*] Date Range     : {start_d}  --->  {end_d} ({total_days} total days)")
            print(f"[*] Destination    : {self.output_dir}")
            print(f"[*] Concurrency    : {self.max_workers} Worker Threads")
            print("=" * 75)

            # Smart history check: Check if all dates are already cached/completed for this variable
            if self.history_mgr:
                pending_dates, cached_dates = self.history_mgr.filter_pending_dates("mswx", all_dates, sub_key=var_key)
                all_months_exist = all(
                    (self.output_dir / f"{cfg['file_prefix']}_{yr}_{mo:02d}.nc").exists()
                    for yr, mo in month_groups.keys()
                )
                if not pending_dates and all_months_exist:
                    print(f"  [✓] Checkpoint: MSWX {var_key} all {total_days} requested dates in [{start_d} to {end_d}] already retrieved and verified.")
                    print(f"  [*] Skipping Google Drive query and download for {var_key}.")
                    for yr, mo in sorted(month_groups.keys()):
                        all_results.append(self.output_dir / f"{cfg['file_prefix']}_{yr}_{mo:02d}.nc")
                    continue

            # Load Google Drive Catalog for this variable only when needed
            self.load_drive_catalog(var_key, min_year=start_d.year)

            for (yr, mo), days in sorted(month_groups.items()):
                nc_file = self.process_month(yr, mo, days, variable=var_key)
                if nc_file:
                    all_results.append(nc_file)

        # Cleanup temporary raw directory
        try:
            if self.temp_raw_dir.exists():
                shutil.rmtree(self.temp_raw_dir, ignore_errors=True)
        except Exception:
            pass

        print("\n" + "=" * 75)
        print(f"✅ MSWX BATCH COMPLETED: {len(all_results)} monthly NetCDFs saved in {self.output_dir}")
        print("=" * 75)
        return all_results


# Backwards compatibility aliases
GetMSWX = MSWXRetrieval
GetMSWXTemp = MSWXRetrieval
GetMSWXRelHum = MSWXRetrieval


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="MSWX Google Drive Multi-Variable Retrieval & NetCDF Processor")
    parser.add_argument("--variable", type=str, default="all", choices=["Tmin", "Tmax", "Temp", "RelHum", "Wind", "SWd", "both", "all"], help="Variable to process")
    parser.add_argument("--date", type=str, default=None, help="Single target date (YYYY-MM-DD)")
    parser.add_argument("--start-date", type=str, default=None, help="Batch start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="Batch end date (YYYY-MM-DD)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel download workers (default: 1)")

    args = parser.parse_args()
    retriever = MSWXRetrieval(max_workers=args.workers)

    if args.variable.lower() == "all":
        target_vars = ["Temp", "RelHum", "Tmin", "Tmax", "Wind", "SWd"]
    elif args.variable.lower() == "both":
        target_vars = ["Temp", "RelHum"]
    else:
        target_vars = [resolve_var_key(args.variable)]

    if args.date:
        d = retriever._parse_date(args.date)
        for v in target_vars:
            retriever.load_drive_catalog(v, min_year=d.year)
            retriever.process_month(d.year, d.month, [d], variable=v)
    elif args.start_date and args.end_date:
        retriever.process_date_range(args.start_date, args.end_date, variables=target_vars)
    else:
        s_date = START_DATE or date(2025, 9, 30)
        e_date = END_DATE or date(2026, 7, 31)
        print(f"[*] No explicit dates specified. Using dynamic range: {s_date} to {e_date}")
        retriever.process_date_range(s_date, e_date, variables=target_vars)
