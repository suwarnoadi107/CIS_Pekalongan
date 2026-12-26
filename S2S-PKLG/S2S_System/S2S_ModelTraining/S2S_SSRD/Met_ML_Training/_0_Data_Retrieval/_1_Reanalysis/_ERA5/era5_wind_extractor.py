"""
ERA5 10m Wind Vector (u10, v10) Extraction Engine.
---------------------------------------------------
Retrieves ERA5 hourly 10m u-component (u10) and v-component (v10) from DestinE
EarthDataHub Zarr, aggregates 24 hours into daily mean components (in m/s),
and extracts site-specific values for all active weather stations (19 stations).
"""

import os
import sys
import time
import subprocess
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import xarray as xr
import polars as pl
import zarr

CURRENT_DIR = Path(__file__).resolve().parent
REANALYSIS_DIR = CURRENT_DIR.parent
DATA_RETRIEVAL_DIR = REANALYSIS_DIR.parent
MET_ML_DIR = DATA_RETRIEVAL_DIR.parent
DATASET_NEW_DIR = MET_ML_DIR / "_DATASET_NEW"
ERA5_DIR = DATASET_NEW_DIR / "_DATA_ERA5"
CACHE_DIR = ERA5_DIR / ".cache"

def _load_edh_env() -> None:
    here = Path(__file__).resolve()
    candidates = [p / ".env" for p in here.parents[:9]]
    for anc in here.parents[:8]:
        edh_env = anc / "ERA5-ZARR" / ".env"
        if edh_env not in candidates:
            candidates.append(edh_env)
    for p in candidates:
        if p.exists() and p.is_file():
            try:
                for line in p.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k, v = k.strip(), v.strip().strip("'\"")
                        if k and k not in os.environ:
                            os.environ[k] = v
            except Exception:
                pass


_load_edh_env()
EDH_BASE_URL = os.getenv(
    "EDH_BASE_URL",
    "https://data.earthdatahub.destine.eu/era5/era5-single-levels-atmosphere-v0.zarr",
)
API_DATAHUB = os.getenv("API_DATAHUB", "")

LAT_START = 377
LAT_END = 398
LON_START = 413
LON_END = 467

REFERENCE_EPOCH = datetime(1940, 1, 1, 0, 0, 0)
TIME_CHUNK_SIZE = 1080


class ERA5WindExtractor:
    """Downloader and site/grid extractor for ERA5 10m u and v wind components."""

    def __init__(self, cache_dir: Optional[Path] = None, api_key: Optional[str] = None):
        self.cache_dir = Path(cache_dir or CACHE_DIR)
        self.api_key = api_key or API_DATAHUB
        self.base_url = EDH_BASE_URL
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "u10").mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "v10").mkdir(parents=True, exist_ok=True)

        self.lat_coords = np.array([90.0 - i * 0.25 for i in range(LAT_START, LAT_END)], dtype=np.float32)
        self.lon_coords = np.array([i * 0.25 for i in range(LON_START, LON_END)], dtype=np.float32)

    def _curl_download(self, url: str, target: Path, max_retries: int = 3, timeout_sec: int = 120) -> bool:
        if target.exists() and target.stat().st_size > 0:
            return True
        target.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "curl", "-s", "-f", "-L",
            "--max-time", str(timeout_sec),
            "-u", f"edh:{self.api_key}",
            url, "-o", str(target)
        ]
        for attempt in range(1, max_retries + 1):
            res = subprocess.run(cmd, check=False)
            if res.returncode == 0 and target.exists() and target.stat().st_size > 0:
                return True
            if target.exists():
                try: target.unlink()
                except Exception: pass
            time.sleep(attempt * 2)
        return False

    def ensure_metadata(self, variable: str) -> bool:
        root_json = self.cache_dir / "zarr.json"
        var_json = self.cache_dir / variable / "zarr.json"
        ok1 = self._curl_download(f"{self.base_url}/zarr.json", root_json)
        ok2 = self._curl_download(f"{self.base_url}/{variable}/zarr.json", var_json)
        return ok1 and ok2

    def download_chunks(self, variable: str, start_chunk: int = 677, end_chunk: int = 695, max_workers: int = 6) -> bool:
        tasks = []
        for tc in range(start_chunk, end_chunk + 1):
            for lc in [6]:
                for xc in [6, 7]:
                    chunk_rel = f"c/{tc}/{lc}/{xc}"
                    target_file = self.cache_dir / variable / "c" / str(tc) / str(lc) / str(xc)
                    url = f"{self.base_url}/{variable}/{chunk_rel}"
                    tasks.append((url, target_file, chunk_rel))

        missing_tasks = [t for t in tasks if not (t[1].exists() and t[1].stat().st_size > 0)]
        print(f"[*] Required ERA5 {variable} chunks: {len(tasks)} total, {len(missing_tasks)} missing...")

        if not missing_tasks:
            print(f"[✓] All ERA5 {variable} chunks cached locally.")
            return True

        def _worker(item):
            url, target, rel = item
            ok = self._curl_download(url, target)
            return ok

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            results = list(ex.map(_worker, missing_tasks))
        return all(results)

    def extract_variable_daily(
        self,
        variable: str,
        start_date: str = "2023-07-01",
        end_date: str = "2025-09-30"
    ) -> np.ndarray:
        """Extract daily mean for variable ('u10' or 'v10') across Java domain."""
        self.ensure_metadata(variable)
        d_start = datetime.strptime(start_date, "%Y-%m-%d")
        d_end = datetime.strptime(end_date, "%Y-%m-%d")

        h_start = int((d_start - REFERENCE_EPOCH).total_seconds() // 3600)
        h_end = int((d_end - REFERENCE_EPOCH).total_seconds() // 3600) + 23

        c_start = h_start // TIME_CHUNK_SIZE
        c_end = h_end // TIME_CHUNK_SIZE

        self.download_chunks(variable, start_chunk=c_start, end_chunk=c_end)

        g = zarr.open_group(str(self.cache_dir), mode="r")
        arr = g[variable]
        raw_hours = arr[h_start:h_end+1, LAT_START:LAT_END, LON_START:LON_END]

        actual_days = raw_hours.shape[0] // 24
        raw_hours = raw_hours[: actual_days * 24]
        n_lat = len(self.lat_coords)
        n_lon = len(self.lon_coords)

        # Reshape to (days, 24, lat, lon) and take daily mean
        reshaped = raw_hours.reshape(actual_days, 24, n_lat, n_lon)
        daily_mean = np.mean(reshaped, axis=1).astype(np.float32)
        return daily_mean

    def extract_and_save(
        self,
        stations_csv: Path,
        output_parquet: Path,
        start_date: str = "2023-07-01",
        end_date: str = "2025-09-30"
    ) -> pl.DataFrame:
        print(f"[*] Extracting daily mean ERA5 u10 and v10 from {start_date} to {end_date}...")
        u_daily = self.extract_variable_daily("u10", start_date, end_date)
        v_daily = self.extract_variable_daily("v10", start_date, end_date)

        d_start = datetime.strptime(start_date, "%Y-%m-%d")
        actual_days = u_daily.shape[0]
        dates = [d_start + timedelta(days=i) for i in range(actual_days)]
        dates_str = [d.strftime("%Y-%m-%d") for d in dates]

        # Build NetCDF dataset
        ds = xr.Dataset(
            data_vars={
                "u10": (["time", "latitude", "longitude"], u_daily, {"units": "m s-1", "long_name": "10m Zonal Wind"}),
                "v10": (["time", "latitude", "longitude"], v_daily, {"units": "m s-1", "long_name": "10m Meridional Wind"}),
            },
            coords={
                "time": [np.datetime64(d) for d in dates_str],
                "latitude": self.lat_coords,
                "longitude": self.lon_coords,
            },
            attrs={"title": "ERA5 Daily Mean 10m Wind Vectors (Central Java)", "units": "m s-1"}
        )
        out_nc = ERA5_DIR / "era5_wind_daily_central_java_2023_2025.nc"
        ds.to_netcdf(out_nc)
        print(f"[✓] Saved consolidated ERA5 Wind NetCDF: {out_nc.name}")

        # Extract station values
        st_df = pl.read_csv(stations_csv)
        id_col = next(c for c in ["ID", "station_id"] if c in st_df.columns)
        lat_col = next(c for c in ["lat", "latitude"] if c in st_df.columns)
        lon_col = next(c for c in ["lon", "longitude"] if c in st_df.columns)

        unique_sts = st_df.select([
            pl.col(id_col).cast(pl.Utf8).alias("ID"),
            pl.col(lat_col).cast(pl.Float64).alias("lat"),
            pl.col(lon_col).cast(pl.Float64).alias("lon"),
        ]).unique(subset=["ID"])

        records = []
        u_var = ds["u10"]
        v_var = ds["v10"]

        for row in unique_sts.iter_rows(named=True):
            st_id = row["ID"]
            st_lat = row["lat"]
            st_lon = row["lon"]

            u_series = u_var.sel(latitude=st_lat, longitude=st_lon, method="nearest").values
            v_series = v_var.sel(latitude=st_lat, longitude=st_lon, method="nearest").values

            for d_str, u_val, v_val in zip(dates_str, u_series, v_series):
                records.append({
                    "ID": st_id,
                    "Date": d_str,
                    "ERA5 u (m/s)": round(float(u_val), 4),
                    "ERA5 v (m/s)": round(float(v_val), 4),
                })

        df_out = pl.DataFrame(records).sort(["ID", "Date"])
        output_parquet.parent.mkdir(parents=True, exist_ok=True)
        df_out.write_parquet(output_parquet)
        print(f"[✓] Saved ERA5 Wind station records to {output_parquet.name} ({len(df_out)} rows)")
        return df_out


if __name__ == "__main__":
    extractor = ERA5WindExtractor()
    _training_root = Path(__file__).resolve().parents[5]
    stations_path = _training_root / "S2S_Precip/Met_ML_Training/_DATASET_V0/_DATASET_RAW_PEKAL.csv"
    out_pq = _training_root / "S2S_SSRD/Met_ML_Training/_DATASET_NEW/_ML_DATA/era5_uv_stations.parquet"
    extractor.extract_and_save(stations_path, out_pq)
