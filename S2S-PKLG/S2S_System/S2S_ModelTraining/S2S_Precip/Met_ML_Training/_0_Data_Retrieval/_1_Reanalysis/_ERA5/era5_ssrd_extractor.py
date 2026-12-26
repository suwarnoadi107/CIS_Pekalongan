"""
ERA5 Surface Solar Radiation Downwards (SSRD) Extraction Engine.
-----------------------------------------------------------------
Retrieves ERA5 hourly ssrd from DestinE EarthDataHub Zarr, converts daily
accumulated Joules/m^2 to daily mean downward flux in W/m^2:
    daily_mean_W_m2 = sum_24h(ssrd_joules) / 86400.0

Extracts site-specific values for active weather stations (19 stations)
and generates monthly NetCDF archives for the Pekalongan / Central Java domain.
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
SSRD_ROOT = MET_ML_DIR.parent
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

# Slicing bounds for Central Java / Java Island
LAT_START = 377
LAT_END = 398
LON_START = 413
LON_END = 467

REFERENCE_EPOCH = datetime(1940, 1, 1, 0, 0, 0)
TIME_CHUNK_SIZE = 1080


class ERA5SSRDExtractor:
    """Downloader and site/grid extractor for ERA5 SSRD."""

    def __init__(self, cache_dir: Optional[Path] = None, api_key: Optional[str] = None):
        self.cache_dir = Path(cache_dir or CACHE_DIR)
        self.api_key = api_key or API_DATAHUB
        self.base_url = EDH_BASE_URL
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "ssrd").mkdir(parents=True, exist_ok=True)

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

    def ensure_metadata(self) -> bool:
        root_json = self.cache_dir / "zarr.json"
        var_json = self.cache_dir / "ssrd" / "zarr.json"
        ok1 = self._curl_download(f"{self.base_url}/zarr.json", root_json)
        ok2 = self._curl_download(f"{self.base_url}/ssrd/zarr.json", var_json)
        return ok1 and ok2

    def download_chunks(self, start_chunk: int = 677, end_chunk: int = 695, max_workers: int = 6) -> bool:
        """Download all required spatial chunks for Central Java (lat=6, lon=[6, 7])."""
        tasks = []
        for tc in range(start_chunk, end_chunk + 1):
            for lc in [6]:
                for xc in [6, 7]:
                    chunk_rel = f"c/{tc}/{lc}/{xc}"
                    target_file = self.cache_dir / "ssrd" / "c" / str(tc) / str(lc) / str(xc)
                    url = f"{self.base_url}/ssrd/{chunk_rel}"
                    tasks.append((url, target_file, chunk_rel))

        missing_tasks = [t for t in tasks if not (t[1].exists() and t[1].stat().st_size > 0)]
        print(f"[*] Required ERA5 SSRD chunks: {len(tasks)} total, {len(missing_tasks)} missing...")

        if not missing_tasks:
            print("[✓] All ERA5 SSRD chunks cached locally.")
            return True

        def _worker(item):
            url, target, rel = item
            ok = self._curl_download(url, target)
            if ok:
                print(f"  [✓] Downloaded chunk {rel} ({target.stat().st_size / 1e6:.2f} MB)")
            else:
                print(f"  [!] FAILED downloading chunk {rel}")
            return ok

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            results = list(ex.map(_worker, missing_tasks))
        return all(results)

    def extract_all_days(
        self,
        start_date: str = "2023-07-01",
        end_date: str = "2025-09-30"
    ) -> xr.Dataset:
        """Read all hours, sum into daily Joules/m2, and divide by 86400 to get daily mean W/m2."""
        self.ensure_metadata()
        d_start = datetime.strptime(start_date, "%Y-%m-%d")
        d_end = datetime.strptime(end_date, "%Y-%m-%d")
        total_days = (d_end - d_start).days + 1

        h_start = int((d_start - REFERENCE_EPOCH).total_seconds() // 3600)
        h_end = int((d_end - REFERENCE_EPOCH).total_seconds() // 3600) + 23

        c_start = h_start // TIME_CHUNK_SIZE
        c_end = h_end // TIME_CHUNK_SIZE

        print(f"[*] Date range: {start_date} to {end_date} ({total_days} days, {total_days*24} hours)")
        print(f"[*] Chunks: {c_start} to {c_end}")
        self.download_chunks(start_chunk=c_start, end_chunk=c_end)

        print("[*] Opening local Zarr group...")
        g = zarr.open_group(str(self.cache_dir), mode="r")
        arr = g["ssrd"]

        print(f"[*] Slicing array [{h_start}:{h_end+1}, {LAT_START}:{LAT_END}, {LON_START}:{LON_END}]...")
        raw_hours = arr[h_start:h_end+1, LAT_START:LAT_END, LON_START:LON_END]

        actual_days = raw_hours.shape[0] // 24
        raw_hours = raw_hours[: actual_days * 24]
        n_lat = len(self.lat_coords)
        n_lon = len(self.lon_coords)

        # Reshape to (days, 24, lat, lon)
        reshaped = raw_hours.reshape(actual_days, 24, n_lat, n_lon)
        # Sum Joules/m2 over 24 hours, divide by 86400 s -> Daily mean downward irradiance in W/m2
        daily_sum_j = np.sum(reshaped, axis=1)
        daily_mean_w_m2 = (daily_sum_j / 86400.0).astype(np.float32)

        dates = [d_start + timedelta(days=i) for i in range(actual_days)]
        dates_np = [np.datetime64(d.strftime("%Y-%m-%d")) for d in dates]

        ds = xr.Dataset(
            data_vars={
                "ssrd": (
                    ["time", "latitude", "longitude"],
                    daily_mean_w_m2,
                    {
                        "units": "W m-2",
                        "long_name": "Daily Mean Surface Solar Radiation Downwards",
                        "standard_name": "surface_solar_radiation_downwards",
                    }
                )
            },
            coords={
                "time": dates_np,
                "latitude": self.lat_coords,
                "longitude": self.lon_coords,
            },
            attrs={
                "title": "ERA5 Reanalysis Daily Mean Downward Solar Radiation (Central Java)",
                "source": "DestinE EarthDataHub / ECMWF ERA5",
                "units": "W m-2",
            }
        )

        out_nc = ERA5_DIR / "era5_ssrd_daily_central_java_2023_2025.nc"
        ds.to_netcdf(out_nc)
        print(f"[✓] Saved consolidated ERA5 SSRD NetCDF: {out_nc.name} ({out_nc.stat().st_size / 1e6:.2f} MB)")
        return ds

    def extract_station_dataframe(
        self,
        ds: xr.Dataset,
        stations_csv: Path,
        output_parquet: Optional[Path] = None
    ) -> pl.DataFrame:
        """Extract daily mean W/m2 at station coordinates using nearest neighbor."""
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
        times = ds.time.values
        var = ds["ssrd"]

        for row in unique_sts.iter_rows(named=True):
            st_id = row["ID"]
            st_lat = row["lat"]
            st_lon = row["lon"]

            series = var.sel(latitude=st_lat, longitude=st_lon, method="nearest").values
            for t_val, val in zip(times, series):
                d_str = str(np.datetime_as_string(t_val, unit="D"))
                v_float = float(val) if not np.isnan(val) else None
                records.append({
                    "ID": st_id,
                    "Date": d_str,
                    "ERA5 SRDS": v_float
                })

        df_out = pl.DataFrame(records)
        if output_parquet:
            output_parquet.parent.mkdir(parents=True, exist_ok=True)
            df_out.write_parquet(output_parquet)
            print(f"[✓] Saved ERA5 station records to {output_parquet.name} ({len(df_out)} rows)")
        return df_out


if __name__ == "__main__":
    extractor = ERA5SSRDExtractor()
    ds = extractor.extract_all_days("2023-07-01", "2025-09-30")
    _training_root = Path(__file__).resolve().parents[5]
    stations_path = _training_root / "S2S_Precip/Met_ML_Training/_DATASET_V0/_DATASET_RAW_PEKAL.csv"
    out_pq = _training_root / "S2S_SSRD/Met_ML_Training/_DATASET_NEW/_ML_DATA/era5_srds_stations.parquet"
    extractor.extract_station_dataframe(ds, stations_path, out_pq)
