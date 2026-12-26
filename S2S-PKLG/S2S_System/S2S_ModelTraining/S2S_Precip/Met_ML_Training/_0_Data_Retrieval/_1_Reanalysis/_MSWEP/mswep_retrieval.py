"""MSWEP Satellite & Multi-Source Precipitation Retrieval & Processing Engine.

This module automates the retrieval, subsetting, and consolidation of MSWEP V2.80
gridded precipitation datasets directly from Google Drive:
1. Queries Google Drive folders (`Past` and `NRT` daily catalogs) for target `YYYYDOY.nc` files.
2. Concurrently downloads raw global NetCDF rasters to a temporary directory.
3. Slices variables to the Central Java / Pekalongan domain.
4. Consolidates daily slices into clean monthly NetCDF time-series in `_DATASET_NEW/_DATA_MSWEP/`.
5. Automatically purges raw global NetCDFs immediately.
"""

import os
import sys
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
        MSWEP_NEW_DIR,
        MSWEP_RAW_DIR,
        MSWEP_PROCESSED_DIR,
        MSWEP_GDRIVE_ROOT_ID,
        MSWEP_NRT_DAILY_FOLDER_ID,
        MSWEP_PAST_DAILY_FOLDER_ID,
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
        MSWEP_NEW_DIR,
        MSWEP_RAW_DIR,
        MSWEP_PROCESSED_DIR,
        MSWEP_GDRIVE_ROOT_ID,
        MSWEP_NRT_DAILY_FOLDER_ID,
        MSWEP_PAST_DAILY_FOLDER_ID,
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


class MSWEPRetrieval:
    """High-performance downloader and preprocessor for MSWEP Google Drive precipitation data."""

    def __init__(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        extent: Optional[Tuple[float, float, float, float]] = None,
        max_workers: int = 1,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
        num_workers: Optional[int] = None,
    ):
        """Initialize MSWEP Retrieval processor.

        Parameters:
            output_dir: Destination folder for processed NetCDFs (defaults to _DATASET_NEW/_DATA_MSWEP).
            extent: Spatial bounding box (lon_min, lat_min, lon_max, lat_max).
            max_workers: Number of concurrent worker threads.
            start_date: Optional default start date.
            end_date: Optional default end date.
            num_workers: Alias for max_workers.
        """
        self.output_dir = Path(output_dir or MSWEP_NEW_DIR)
        self.temp_raw_dir = self.output_dir / ".temp_raw"
        self.extent = extent or CENTRAL_JAVA_EXTENT
        self.max_workers = num_workers if num_workers is not None else max_workers
        self.start_date = self._parse_date(start_date) if start_date else START_DATE
        self.end_date = self._parse_date(end_date) if end_date else END_DATE

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.temp_raw_dir, exist_ok=True)
        os.makedirs(LOGS_DIR, exist_ok=True)

        # Drive file mapping cache: {filename: file_id}
        self.drive_catalog: Dict[str, str] = {}
        self._session = None

        # Retrieval History & Checkpoint Tracker
        try:
            self.history_mgr = RetrievalHistoryManager()
        except Exception:
            self.history_mgr = None

    def run(
        self,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
    ) -> List[Path]:
        """Convenience entry point matching orchestrator signature."""
        return self.process_date_range(start_date or self.start_date, end_date or self.end_date)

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
        """Convert a date to MSWEP standard filename format (YYYYDOY.nc)."""
        doy = d.timetuple().tm_yday
        return f"{d.year}{doy:03d}.nc"

    def _init_session(self):
        """Initialize requests session configured for Google Drive transfers."""
        if self._session is None:
            user_agent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            self._session, _ = _get_session(proxy=None, use_cookies=True, user_agent=user_agent)

    def load_drive_catalog(self, force_refresh: bool = False) -> Dict[str, str]:
        """Fetch and cache Google Drive file IDs for both NRT and Past daily folders."""
        if self.drive_catalog and not force_refresh:
            return self.drive_catalog

        self._init_session()
        print("[*] Inspecting MSWEP Google Drive catalogs (NRT & Past Daily)...")

        catalog: Dict[str, str] = {}

        # 1. Fetch NRT Daily items (Near Real-Time)
        try:
            _, items_nrt = _parse_embedded_folder_view(self._session, MSWEP_NRT_DAILY_FOLDER_ID)
            for file_id, name, _ in items_nrt:
                if name.endswith(".nc"):
                    catalog[name] = file_id
            print(f"  [✓] Cataloged {len(items_nrt)} files from NRT Daily folder.")
        except Exception as e:
            print(f"  [!] Warning: Failed to catalog NRT Daily folder: {e}")

        # 2. Fetch Past Daily items (Historical Archive)
        try:
            _, items_past = _parse_embedded_folder_view(self._session, MSWEP_PAST_DAILY_FOLDER_ID)
            for file_id, name, _ in items_past:
                if name.endswith(".nc") and name not in catalog:
                    catalog[name] = file_id
            print(f"  [✓] Cataloged {len(items_past)} files from Past Daily folder.")
        except Exception as e:
            print(f"  [!] Warning: Failed to catalog Past Daily folder: {e}")

        self.drive_catalog = catalog
        print(f"[✓] Total indexed MSWEP daily files: {len(self.drive_catalog)}")
        return self.drive_catalog

    def download_daily_netcdf(self, target_date: date) -> Optional[Path]:
        """Download remote MSWEP global NetCDF from Google Drive to local temp directory with timeout."""
        fname = self.date_to_filename(target_date)
        file_id = self.drive_catalog.get(fname)

        if not file_id:
            return None

        local_nc = self.temp_raw_dir / fname
        if local_nc.exists() and local_nc.stat().st_size > 1024:
            return local_nc

        # 1. Direct stream download using requests
        try:
            direct_url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            }
            resp = requests.get(direct_url, headers=headers, timeout=12)
            if resp.status_code == 200 and len(resp.content) > 1024:
                with open(local_nc, "wb") as f:
                    f.write(resp.content)
                return local_nc
        except Exception:
            pass

        # 2. Fallback with hard 15-second timeout
        url = f"https://drive.google.com/uc?id={file_id}"
        try:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(gdown.download, url=url, output=str(local_nc), quiet=True)
                fut.result(timeout=15)
                if local_nc.exists() and local_nc.stat().st_size > 1024:
                    return local_nc
        except Exception:
            pass

        return None


    def process_date(self, target_date: Union[str, date, datetime]) -> Optional[xr.Dataset]:
        """Download global MSWEP NetCDF, crop to Central Java domain, return in-memory Dataset, and delete raw file."""
        d = self._parse_date(target_date)
        raw_nc = self.download_daily_netcdf(d)

        if not raw_nc or not raw_nc.exists():
            return None

        try:
            with _NETCDF_LOCK:
                with xr.open_dataset(raw_nc) as ds:
                    # Identify precipitation variable
                    var_name = "precipitation" if "precipitation" in ds else list(ds.data_vars.keys())[0]

                    # Identify latitude/longitude coordinate names
                    lat_name = "lat" if "lat" in ds.coords else "latitude"
                    lon_name = "lon" if "lon" in ds.coords else "longitude"

                    lats = ds[lat_name].values
                    lon_min, lon_max = self.extent[0], self.extent[2]
                    lat_min, lat_max = min(self.extent[1], self.extent[3]), max(self.extent[1], self.extent[3])

                    lat_slice = slice(lat_max, lat_min) if lats[0] > lats[-1] else slice(lat_min, lat_max)
                    subset_dict = {lon_name: slice(lon_min, lon_max), lat_name: lat_slice}
                    cropped_ds = ds[[var_name]].sel(**subset_dict).load()

                    # Standardize variable & coordinate names
                    if var_name != "precip":
                        cropped_ds = cropped_ds.rename({var_name: "precip"})
                    if lat_name != "latitude":
                        cropped_ds = cropped_ds.rename({lat_name: "latitude"})
                    if lon_name != "longitude":
                        cropped_ds = cropped_ds.rename({lon_name: "longitude"})

                    cropped_ds["precip"].attrs["units"] = "mm/day"
                    cropped_ds["precip"].attrs["long_name"] = "Multi-Source Weighted-Ensemble Precipitation (MSWEP V2.80)"

            # Immediately delete raw global NetCDF
            if raw_nc.exists():
                raw_nc.unlink()

            return cropped_ds

        except Exception as e:
            if raw_nc.exists():
                raw_nc.unlink()
            return None

    def process_month(self, year: int, month: int, days_list: List[date]) -> Optional[Path]:
        """Process all days of a month concurrently and persist a single consolidated monthly NetCDF."""
        month_nc = self.output_dir / f"mswep_{year}_{month:02d}.nc"
        temp_nc = self.output_dir / f"mswep_{year}_{month:02d}.nc.tmp"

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

                for d in days_list:
                    if d in cached_dates:
                        dt64 = np.datetime64(d.strftime("%Y-%m-%d"))
                        try:
                            day_slice = existing_loaded.sel(time=[dt64])
                            precip_var = "precip" if "precip" in day_slice else list(day_slice.data_vars.keys())[0]
                            if not np.isnan(day_slice[precip_var].values).all():
                                cached_datasets.append(day_slice)
                                if self.history_mgr:
                                    self.history_mgr.record_date(
                                        "mswep",
                                        d,
                                        status="SUCCESS",
                                        file_path=month_nc.name,
                                        details="Verified existing record in monthly NetCDF"
                                    )
                                print(f"  [~] CACHED : {d.strftime('%Y-%m-%d')} (Already in {month_nc.name})")
                                continue
                        except Exception:
                            pass
                    days_to_download.append(d)
            except Exception as e:
                print(f"  [*] Notice: Could not read existing {month_nc.name} ({e}), retrieving all days.")
                days_to_download = list(days_list)
        else:
            days_to_download = list(days_list)

        # If all days are already cached, return immediately without downloading
        if not days_to_download and cached_datasets:
            print(f"[✓] MSWEP {year}-{month:02d}: All {len(days_list)} days already retrieved and verified in {month_nc.name}. Skipping download.")
            if self.history_mgr:
                self.history_mgr.save()
            return month_nc

        print(f"\n[+] Processing MSWEP {year}-{month:02d} ({len(days_to_download)} missing of {len(days_list)} days) with {self.max_workers} parallel workers...")

        daily_datasets: List[xr.Dataset] = list(cached_datasets)
        if days_to_download:
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_to_date = {executor.submit(self.process_date, d): d for d in days_to_download}
                for future in as_completed(future_to_date):
                    d = future_to_date[future]
                    try:
                        ds = future.result()
                        if ds is not None:
                            daily_datasets.append(ds)
                            if self.history_mgr:
                                self.history_mgr.record_date(
                                    "mswep",
                                    d,
                                    status="SUCCESS",
                                    file_path=month_nc.name,
                                    details="Retrieved from Google Drive"
                                )
                            print(f"  [✓] Processed: {d.strftime('%Y-%m-%d')} ({self.date_to_filename(d)})")
                        else:
                            if self.history_mgr:
                                self.history_mgr.record_date(
                                    "mswep",
                                    d,
                                    status="MISSING",
                                    file_path="",
                                    details="Not found in Google Drive archive"
                                )
                            print(f"  [!] Missing/Failed: {d.strftime('%Y-%m-%d')}")
                    except Exception as e:
                        if self.history_mgr:
                            self.history_mgr.record_date(
                                "mswep",
                                d,
                                status="FAILED",
                                file_path="",
                                details=str(e)
                            )
                        print(f"  [!] Error on {d.strftime('%Y-%m-%d')}: {e}")

        if not daily_datasets:
            print(f"[!] No MSWEP data acquired for {year}-{month:02d}")
            return None

        # Sort chronologically by time coordinate
        daily_datasets.sort(key=lambda d: d.time.values[0])

        # Concatenate along time dimension
        combined_ds = xr.concat(daily_datasets, dim="time")
        combined_ds = combined_ds.drop_duplicates(dim="time")
        combined_ds.attrs["title"] = "MSWEP V2.80 Monthly Consolidated Daily Precipitation (Central Java Subgrid)"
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
    ) -> List[Path]:
        """Batch process MSWEP daily rasters grouped by month with concurrent worker threads."""
        start_d = self._parse_date(start_date)
        end_d = self._parse_date(end_date)
        total_days = (end_d - start_d).days + 1
        all_dates = [start_d + timedelta(days=i) for i in range(total_days)]

        print("=" * 75)
        print("🛰️  STARTING HIGH-PERFORMANCE MSWEP GOOGLE DRIVE RETRIEVAL & PROCESSING")
        print(f"[*] Date Range     : {start_d}  --->  {end_d} ({total_days} total days)")
        print(f"[*] Destination    : {self.output_dir}")
        print(f"[*] Concurrency    : {self.max_workers} Worker Threads")
        print("=" * 75)

        # Smart history check: Check if all dates are already cached/completed
        from collections import defaultdict
        month_groups: Dict[Tuple[int, int], List[date]] = defaultdict(list)
        for d in all_dates:
            month_groups[(d.year, d.month)].append(d)

        if self.history_mgr:
            pending_dates, cached_dates = self.history_mgr.filter_pending_dates("mswep", all_dates)
            all_months_exist = all(
                (self.output_dir / f"mswep_{yr}_{mo:02d}.nc").exists()
                for yr, mo in month_groups.keys()
            )
            if not pending_dates and all_months_exist:
                print(f"  [✓] Checkpoint: All {total_days} requested dates in [{start_d} to {end_d}] already retrieved and verified in history & NetCDF archives.")
                print(f"  [*] Skipping Google Drive catalog query and network download completely.")
                results = [self.output_dir / f"mswep_{yr}_{mo:02d}.nc" for yr, mo in sorted(month_groups.keys())]
                print("=" * 75)
                print(f"✅ MSWEP BATCH COMPLETED: {len(results)}/{len(month_groups)} monthly NetCDFs verified in {self.output_dir}")
                print("=" * 75)
                return results

        # Load Google Drive Catalog only when downloads are actually needed
        self.load_drive_catalog()

        results: List[Path] = []
        for (yr, mo), days in sorted(month_groups.items()):
            nc_file = self.process_month(yr, mo, days)
            if nc_file:
                results.append(nc_file)

        # Cleanup temporary raw directory
        try:
            if self.temp_raw_dir.exists():
                shutil.rmtree(self.temp_raw_dir, ignore_errors=True)
        except Exception:
            pass

        print("\n" + "=" * 75)
        print(f"✅ MSWEP BATCH COMPLETED: {len(results)}/{len(month_groups)} monthly NetCDFs saved in {self.output_dir}")
        print("=" * 75)
        return results


# Backwards compatibility alias
GetMSWEP = MSWEPRetrieval


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="MSWEP Google Drive Retrieval & NetCDF Processor")
    parser.add_argument("--date", type=str, default=None, help="Single target date (YYYY-MM-DD)")
    parser.add_argument("--start-date", type=str, default=None, help="Batch start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="Batch end date (YYYY-MM-DD)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel download workers (default: 1)")

    args = parser.parse_args()
    retriever = MSWEPRetrieval(max_workers=args.workers)

    if args.date:
        d = retriever._parse_date(args.date)
        retriever.load_drive_catalog()
        retriever.process_month(d.year, d.month, [d])
    elif args.start_date and args.end_date:
        retriever.process_date_range(args.start_date, args.end_date)
    else:
        s_date = START_DATE or date(2025, 9, 30)
        e_date = END_DATE or date(2026, 7, 31)
        print(f"[*] No explicit dates specified. Using dynamic range: {s_date} to {e_date}")
        retriever.process_date_range(s_date, e_date)
