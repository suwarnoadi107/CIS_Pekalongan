"""ERA5 Reanalysis Daily Minimum Temperature (Tmin) Retrieval Engine.

This module retrieves ERA5 hourly 2m temperature datasets from DestinE EarthDataHub (Zarr format),
clips spatial coordinates to Java Island domain (matching MSWX JAVA_EXTENT),
aggregates 24-hour cycles into daily minimum temperature (Tmin in °C),
and consolidates data into monthly compressed NetCDF4 archives.
"""

import os
import sys
import time
import calendar
import subprocess
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, Union, List, Tuple, Dict, Any

import zarr
import numpy as np
import xarray as xr

try:
    from .config import (
        ERA5_NEW_DIR,
        LOGS_DIR,
        CACHE_DIR,
        CHUNKS_CACHE_DIR,
        EDH_BASE_URL,
        API_DATAHUB,
        JAVA_EXTENT,
        LAT_INDEX_START,
        LAT_INDEX_END,
        LON_INDEX_START,
        LON_INDEX_END,
        TIME_CHUNK_SIZE,
        LAT_CHUNK_SIZE,
        LON_CHUNK_SIZE,
        REFERENCE_EPOCH,
        START_DATE,
        END_DATE,
    )
except (ImportError, ValueError):
    current_dir = Path(__file__).resolve().parent
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    from config import (
        ERA5_NEW_DIR,
        LOGS_DIR,
        CACHE_DIR,
        CHUNKS_CACHE_DIR,
        EDH_BASE_URL,
        API_DATAHUB,
        JAVA_EXTENT,
        LAT_INDEX_START,
        LAT_INDEX_END,
        LON_INDEX_START,
        LON_INDEX_END,
        TIME_CHUNK_SIZE,
        LAT_CHUNK_SIZE,
        LON_CHUNK_SIZE,
        REFERENCE_EPOCH,
        START_DATE,
        END_DATE,
    )


class ERA5ZarrRetrieval:
    """Client class managing chunk caching, spatial clipping, and monthly NetCDF generation for ERA5."""

    def __init__(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        cache_dir: Optional[Union[str, Path]] = None,
        api_key: Optional[str] = None,
    ):
        """Initialize ERA5 retrieval client.

        Parameters:
            output_dir: Destination folder for monthly NetCDFs (defaults to _DATASET_NEW/_DATA_ERA5).
            cache_dir: Local Zarr cache directory.
            api_key: EarthDataHub API key.
        """
        self.output_dir = Path(output_dir or ERA5_NEW_DIR)
        self.cache_dir = Path(cache_dir or CACHE_DIR)
        self.api_key = api_key or API_DATAHUB
        self.base_url = EDH_BASE_URL

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)

        # Build coordinate arrays
        self.lat_coords = np.array([90.0 - i * 0.25 for i in range(LAT_INDEX_START, LAT_INDEX_END)], dtype=np.float32)
        self.lon_coords = np.array([i * 0.25 for i in range(LON_INDEX_START, LON_INDEX_END)], dtype=np.float32)

    def _curl_download(self, url: str, target_file: Path, max_retries: int = 3, timeout_sec: int = 90) -> bool:
        """Download remote URL to local path with curl and exponential backoff."""
        if target_file.exists() and target_file.stat().st_size > 0:
            return True

        target_file.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            "curl",
            "-s",
            "-f",
            "-L",
            "--max-time", str(timeout_sec),
            "--retry", "2",
            "-u", f"edh:{self.api_key}",
            url,
            "-o", str(target_file)
        ]

        for attempt in range(1, max_retries + 1):
            try:
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
                if res.returncode == 0 and target_file.exists() and target_file.stat().st_size > 0:
                    return True
                else:
                    if target_file.exists():
                        target_file.unlink()
                    if attempt < max_retries:
                        time.sleep(attempt * 2)
            except Exception:
                if target_file.exists():
                    try:
                        target_file.unlink()
                    except Exception:
                        pass
                if attempt < max_retries:
                    time.sleep(attempt * 2)

        return False

    def ensure_metadata(self, variable: str = "t2m") -> bool:
        """Ensure root and array zarr.json metadata files are cached locally."""
        root_json = self.cache_dir / "zarr.json"
        var_json = self.cache_dir / variable / "zarr.json"

        ok1 = self._curl_download(f"{self.base_url}/zarr.json", root_json)
        ok2 = self._curl_download(f"{self.base_url}/{variable}/zarr.json", var_json)
        return ok1 and ok2

    def ensure_chunks(self, variable: str, time_chunks: List[int]) -> bool:
        """Ensure all required Java spatial chunks (lat=6, lon=[6, 7]) for given time chunks are downloaded."""
        lat_chunks = [6]
        lon_chunks = [6, 7]

        all_ok = True
        for tc in time_chunks:
            for lc in lat_chunks:
                for xc in lon_chunks:
                    chunk_rel = f"c/{tc}/{lc}/{xc}"
                    chunk_file = self.cache_dir / variable / "c" / str(tc) / str(lc) / str(xc)
                    if not chunk_file.exists():
                        url = f"{self.base_url}/{variable}/{chunk_rel}"
                        print(f"[*] Downloading ERA5 {variable} chunk [{tc}, {lc}, {xc}] (~2.8 MB)...")
                        success = self._curl_download(url, chunk_file, timeout_sec=120)
                        if not success:
                            print(f"[!] Failed downloading chunk {chunk_rel}")
                            all_ok = False
                        else:
                            print(f"[✓] Chunk [{tc}, {lc}, {xc}] downloaded ({chunk_file.stat().st_size / 1e6:.2f} MB).")
        return all_ok

    def retrieve_month(
        self,
        year: int,
        month: int,
        variable: str = "t2m",
        force: bool = False
    ) -> Optional[Path]:
        """Retrieve 1 month of ERA5 data, aggregate hourly into daily Tmin, and save to NetCDF.

        Parameters:
            year: Target year.
            month: Target month (1 to 12).
            variable: Meteorological variable ('t2m' or 'mn2t').
            force: Whether to overwrite existing monthly NetCDF file.

        Returns:
            Path to the saved NetCDF file.
        """
        month_nc = self.output_dir / f"era5_tmin_{year}_{month:02d}.nc"
        if month_nc.exists() and month_nc.stat().st_size > 1000 and not force:
            print(f"[✓] Monthly ERA5 NetCDF already exists: {month_nc.name}")
            return month_nc

        num_days = calendar.monthrange(year, month)[1]
        d_start = datetime(year, month, 1, 0, 0, 0)
        d_end = datetime(year, month, num_days, 23, 0, 0)

        # Calculate exact hours since 1940-01-01
        h_start = int((d_start - REFERENCE_EPOCH).total_seconds() // 3600)
        h_end = int((d_end - REFERENCE_EPOCH).total_seconds() // 3600)

        c_start = h_start // TIME_CHUNK_SIZE
        c_end = h_end // TIME_CHUNK_SIZE
        time_chunks = list(range(c_start, c_end + 1))

        print(f"\n" + "=" * 75)
        print(f"🌍 RETRIEVING ERA5 TMIN: {year}-{month:02d} ({num_days} days, {num_days*24} hours)")
        print(f"[*] Time Range: Hour {h_start} to {h_end} (Chunks: {time_chunks})")
        print("=" * 75)

        # 1. Ensure metadata
        if not self.ensure_metadata(variable):
            raise RuntimeError(f"Failed to fetch metadata for ERA5 {variable}")

        # 2. Download missing chunks
        if not self.ensure_chunks(variable, time_chunks):
            raise RuntimeError(f"Failed to download required chunks for ERA5 {variable}")

        # 3. Read array slice via Zarr
        g = zarr.open_group(str(self.cache_dir), mode="r")
        arr = g[variable]

        # Extract Java domain
        print(f"[*] Slicing Zarr array: time [{h_start}:{h_end+1}], lat [{LAT_INDEX_START}:{LAT_INDEX_END}], lon [{LON_INDEX_START}:{LON_INDEX_END}]...")
        raw_hours = arr[h_start:h_end+1, LAT_INDEX_START:LAT_INDEX_END, LON_INDEX_START:LON_INDEX_END]

        expected_hours = num_days * 24
        if raw_hours.shape[0] < expected_hours:
            actual_days = raw_hours.shape[0] // 24
            print(f"[!] Warning: Retrieved {raw_hours.shape[0]} hours ({actual_days} full days) out of {expected_hours} hours.")
            raw_hours = raw_hours[: actual_days * 24]
            num_days = actual_days

        n_lat = len(self.lat_coords)
        n_lon = len(self.lon_coords)

        # 4. Reshape and calculate daily minimum
        # Shape: (num_days, 24, n_lat, n_lon)
        reshaped = raw_hours.reshape(num_days, 24, n_lat, n_lon)
        # Convert Kelvin to Celsius
        reshaped_c = reshaped - 273.15
        # Daily minimum
        daily_tmin = np.min(reshaped_c, axis=1).astype(np.float32)

        # 5. Build Xarray Dataset
        dates = [np.datetime64(f"{year}-{month:02d}-{d+1:02d}") for d in range(num_days)]

        ds = xr.Dataset(
            data_vars={
                "air_temperature": (
                    ["time", "latitude", "longitude"],
                    daily_tmin,
                    {
                        "units": "degC",
                        "long_name": "Daily Minimum 2m Air Temperature",
                        "standard_name": "air_temperature",
                        "valid_min": float(daily_tmin.min()),
                        "valid_max": float(daily_tmin.max()),
                    }
                ),
                "tmin": (
                    ["time", "latitude", "longitude"],
                    daily_tmin,
                    {
                        "units": "degC",
                        "long_name": "Daily Minimum 2m Air Temperature (Alias)",
                    }
                ),
            },
            coords={
                "time": ("time", dates),
                "latitude": ("latitude", self.lat_coords),
                "longitude": ("longitude", self.lon_coords),
            },
            attrs={
                "title": f"ERA5 Reanalysis Monthly Consolidated Tmin (Java Subgrid) - {year}-{month:02d}",
                "source": "ECMWF / DestinE EarthDataHub (era5-single-levels-atmosphere-v0.zarr)",
                "dataset": "ERA5 Reanalysis",
                "spatial_extent": f"Lon: [{JAVA_EXTENT[0]}, {JAVA_EXTENT[2]}], Lat: [{JAVA_EXTENT[1]}, {JAVA_EXTENT[3]}]",
                "history": f"Processed and aggregated by S2S_Tmin ERA5 Retrieval on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            }
        )

        # Merge if existing partial NetCDF exists
        if month_nc.exists():
            try:
                with xr.open_dataset(month_nc) as ds_old:
                    ds = xr.concat([ds_old, ds], dim="time").drop_duplicates(dim="time").sortby("time")
            except Exception:
                pass

        encoding = {
            v: {"zlib": True, "complevel": 4} for v in ds.data_vars
        }
        ds.to_netcdf(month_nc, encoding=encoding)
        file_size_kb = month_nc.stat().st_size / 1024.0
        print(f"[✓] Saved consolidated monthly ERA5 NetCDF: {month_nc.name} ({file_size_kb:.1f} KB, {len(ds.time)} days)")
        return month_nc

    def process_date_range(
        self,
        start_date: Union[str, date, datetime],
        end_date: Union[str, date, datetime],
        variable: str = "t2m",
        force: bool = False,
    ) -> List[Path]:
        """Batch process ERA5 daily rasters grouped by month."""
        if isinstance(start_date, str):
            s_dt = datetime.fromisoformat(start_date.strip()).date()
        elif isinstance(start_date, datetime):
            s_dt = start_date.date()
        else:
            s_dt = start_date

        if isinstance(end_date, str):
            e_dt = datetime.fromisoformat(end_date.strip()).date()
        elif isinstance(end_date, datetime):
            e_dt = end_date.date()
        else:
            e_dt = end_date

        results: List[Path] = []
        cur_year, cur_month = s_dt.year, s_dt.month
        end_year, end_month = e_dt.year, e_dt.month

        while (cur_year, cur_month) <= (end_year, end_month):
            try:
                nc_path = self.retrieve_month(cur_year, cur_month, variable=variable, force=force)
                if nc_path:
                    results.append(nc_path)
            except Exception as e:
                print(f"[!] Error processing {cur_year}-{cur_month:02d}: {e}")

            if cur_month == 12:
                cur_year += 1
                cur_month = 1
            else:
                cur_month += 1

        return results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="ERA5 Zarr Tmin Retrieval & Monthly Consolidation")
    parser.add_argument("--year", type=int, default=None, help="Target year (e.g. 2026)")
    parser.add_argument("--month", type=int, default=None, help="Target month (e.g. 7)")
    parser.add_argument("--start-date", type=str, default=None, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="End date (YYYY-MM-DD)")
    parser.add_argument("--force", action="store_true", help="Force re-retrieval and overwrite existing NetCDFs")

    args = parser.parse_args()
    client = ERA5ZarrRetrieval()

    if args.year and args.month:
        client.retrieve_month(args.year, args.month, force=args.force)
    else:
        s_date = args.start_date or START_DATE
        e_date = args.end_date or END_DATE
        client.process_date_range(s_date, e_date, force=args.force)


if __name__ == "__main__":
    main()
