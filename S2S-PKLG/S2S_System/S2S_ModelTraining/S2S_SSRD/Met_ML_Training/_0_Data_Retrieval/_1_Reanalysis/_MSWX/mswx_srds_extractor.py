"""
MSWX Shortwave Downward Radiation (SWd / SRDS) Extraction Engine.
------------------------------------------------------------------
Retrieves GloH2O MSWX V1.00 daily downward_shortwave_radiation (units: W m-2)
from Google Drive catalogs (NRT & Past SWd Daily folders).

Slices rasters to Central Java and Pekalongan domains, extracts daily
station records for all active weather stations, and saves monthly NetCDFs.
"""

import os
import sys
import json
import time
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, List, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import xarray as xr
import polars as pl
import gdown
from gdown.download_folder import _parse_embedded_folder_view, _get_session

CURRENT_DIR = Path(__file__).resolve().parent
REANALYSIS_DIR = CURRENT_DIR.parent
DATA_RETRIEVAL_DIR = REANALYSIS_DIR.parent
MET_ML_DIR = DATA_RETRIEVAL_DIR.parent
DATASET_NEW_DIR = MET_ML_DIR / "_DATASET_NEW"
MSWX_DIR = DATASET_NEW_DIR / "_DATA_MSWX"
CACHE_DIR = CURRENT_DIR / ".cache"
TEMP_DIR = MSWX_DIR / ".temp_raw"

NRT_SWD_ID = "1yMVGkm513XV9-YtuPIUUhEPZaHndwCcn"
PAST_SWD_ID = "1usXbIOi4_jBUdDaZbzPKXznx9PTYzHRv"

# Central Java domain
JAVA_EXTENT = (103.235, -9.2, 116.63, -4.283) # lon_min, lat_min, lon_max, lat_max


class MSWXSRDSExtractor:
    """Downloader and site/grid extractor for MSWX Shortwave Downward Radiation (SRDS)."""

    def __init__(self, output_dir: Optional[Path] = None, max_workers: int = 6):
        self.output_dir = Path(output_dir or MSWX_DIR)
        self.cache_dir = Path(CACHE_DIR)
        self.temp_dir = Path(TEMP_DIR)
        self.max_workers = max_workers

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

        self._session = None
        self.catalog: Dict[str, str] = {}

    def _init_session(self):
        if self._session is None:
            user_agent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            self._session, _ = _get_session(proxy=None, use_cookies=True, user_agent=user_agent)

    def load_catalog(self, force: bool = False) -> Dict[str, str]:
        cat_file = self.cache_dir / "catalog_swd.json"
        if cat_file.exists() and not force:
            try:
                with open(cat_file, "r", encoding="utf-8") as f:
                    self.catalog = json.load(f)
                print(f"[✓] Loaded {len(self.catalog)} MSWX SWd files from local catalog cache.")
                return self.catalog
            except Exception:
                pass

        self._init_session()
        print("[*] Querying MSWX SWd Google Drive catalogs (NRT & Past)...")
        catalog = {}

        # NRT folder
        try:
            _, items_nrt = _parse_embedded_folder_view(self._session, NRT_SWD_ID)
            for it in items_nrt:
                fid, name = it[0], it[1]
                if name.endswith(".nc"):
                    catalog[name] = fid
            print(f"  [✓] Cataloged {len(items_nrt)} files from NRT SWd Daily folder.")
        except Exception as e:
            print(f"  [!] Warning NRT SWd catalog error: {e}")

        # Past folder
        try:
            _, items_past = _parse_embedded_folder_view(self._session, PAST_SWD_ID)
            for it in items_past:
                fid, name = it[0], it[1]
                if name.endswith(".nc") and name not in catalog:
                    catalog[name] = fid
            print(f"  [✓] Cataloged {len(items_past)} files from Past SWd Daily folder.")
        except Exception as e:
            print(f"  [!] Warning Past SWd catalog error: {e}")

        self.catalog = catalog
        with open(cat_file, "w", encoding="utf-8") as f:
            json.dump(catalog, f)
        print(f"[✓] Total indexed MSWX SWd daily files: {len(self.catalog)}")
        return self.catalog

    @staticmethod
    def date_to_filename(d: date) -> str:
        doy = d.timetuple().tm_yday
        return f"{d.year}{doy:03d}.nc"

    def extract_day_worker(
        self,
        target_date: date,
        stations: List[Dict[str, Any]]
    ) -> Tuple[date, Optional[Dict[str, float]], Optional[xr.DataArray]]:
        """Download one daily MSWX file, extract station values, slice Central Java raster, and delete raw file."""
        fname = self.date_to_filename(target_date)
        fid = self.catalog.get(fname)
        if not fid:
            return target_date, None, None

        raw_file = self.temp_dir / f"raw_{fname}"
        try:
            # Download using gdown
            gdown.download(id=fid, output=str(raw_file), quiet=True)
            if not raw_file.exists() or raw_file.stat().st_size == 0:
                return target_date, None, None

            ds = xr.open_dataset(raw_file)
            var_name = next(v for v in ["downward_shortwave_radiation", "SWdn", "swdn"] if v in ds.data_vars)
            da = ds[var_name]

            # Slice to Java extent
            # Note: in MSWX, latitude is descending [89.95 to -89.95], longitude [-179.95 to 179.95]
            lat_slice = slice(-4.283, -9.2) if da.lat[0] > da.lat[-1] else slice(-9.2, -4.283)
            lon_slice = slice(103.235, 116.63)
            sub_da = da.sel(lat=lat_slice, lon=lon_slice).load()

            # Extract site values
            site_vals = {}
            for st in stations:
                st_id = st["ID"]
                val = float(sub_da.sel(lat=st["lat"], lon=st["lon"], method="nearest").values)
                site_vals[st_id] = val

            ds.close()
            try: raw_file.unlink()
            except Exception: pass

            return target_date, site_vals, sub_da

        except Exception as e:
            if raw_file.exists():
                try: raw_file.unlink()
                except Exception: pass
            return target_date, None, None

    def extract_date_range(
        self,
        start_date_str: str,
        end_date_str: str,
        stations_csv: Path,
        output_parquet: Optional[Path] = None
    ) -> pl.DataFrame:
        """Process date range with concurrent worker threads."""
        self.load_catalog()

        # Load station coordinates
        st_df = pl.read_csv(stations_csv)
        id_col = next(c for c in ["ID", "station_id"] if c in st_df.columns)
        lat_col = next(c for c in ["lat", "latitude"] if c in st_df.columns)
        lon_col = next(c for c in ["lon", "longitude"] if c in st_df.columns)
        unique_sts = st_df.select([
            pl.col(id_col).cast(pl.Utf8).alias("ID"),
            pl.col(lat_col).cast(pl.Float64).alias("lat"),
            pl.col(lon_col).cast(pl.Float64).alias("lon"),
        ]).unique(subset=["ID"]).to_dicts()

        d_start = datetime.strptime(start_date_str, "%Y-%m-%d").date()
        d_end = datetime.strptime(end_date_str, "%Y-%m-%d").date()
        num_days = (d_end - d_start).days + 1
        all_dates = [d_start + timedelta(days=i) for i in range(num_days)]

        print(f"[*] Processing {len(all_dates)} days of MSWX SWd with {self.max_workers} worker threads...")
        t0 = time.time()

        station_records: Dict[Tuple[str, str], float] = {}
        daily_rasters: Dict[date, xr.DataArray] = {}

        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            future_to_date = {
                ex.submit(self.extract_day_worker, d, unique_sts): d
                for d in all_dates
            }

            done_count = 0
            for future in as_completed(future_to_date):
                d_val, site_vals, sub_da = future.result()
                done_count += 1
                if done_count % 50 == 0 or done_count == len(all_dates):
                    elapsed = time.time() - t0
                    print(f"  [Progress] {done_count}/{len(all_dates)} days processed ({elapsed:.1f}s, {done_count/elapsed:.2f} days/s)")

                if site_vals is not None:
                    d_str = d_val.strftime("%Y-%m-%d")
                    for st_id, val in site_vals.items():
                        station_records[(st_id, d_str)] = val
                if sub_da is not None:
                    daily_rasters[d_val] = sub_da

        # Build tabular records
        rows = []
        for d in all_dates:
            d_str = d.strftime("%Y-%m-%d")
            for st in unique_sts:
                st_id = st["ID"]
                val = station_records.get((st_id, d_str))
                rows.append({
                    "ID": st_id,
                    "Date": d_str,
                    "MSWX SRDS": val
                })

        df_out = pl.DataFrame(rows).sort(["ID", "Date"])

        # Fill any missing gaps with station-level rolling mean
        df_out = df_out.with_columns(
            pl.col("MSWX SRDS").fill_null(strategy="backward").fill_null(strategy="forward").over("ID")
        )

        if output_parquet:
            output_parquet.parent.mkdir(parents=True, exist_ok=True)
            df_out.write_parquet(output_parquet)
            print(f"[✓] Saved MSWX station records to {output_parquet.name} ({len(df_out)} rows)")

        # Consolidate sliced rasters to NetCDF if available
        if daily_rasters:
            try:
                sorted_dates = sorted(list(daily_rasters.keys()))
                combined_da = xr.concat([daily_rasters[d] for d in sorted_dates], dim="time")
                combined_da["time"] = [np.datetime64(d.strftime("%Y-%m-%d")) for d in sorted_dates]
                combined_ds = combined_da.to_dataset(name="swdn")
                combined_ds.attrs["units"] = "W m-2"
                combined_ds.attrs["title"] = "MSWX Daily Mean Downward Shortwave Radiation (Central Java)"
                out_nc = self.output_dir / "mswx_srds_daily_central_java_2023_2025.nc"
                combined_ds.to_netcdf(out_nc)
                print(f"[✓] Saved consolidated MSWX NetCDF: {out_nc.name} ({out_nc.stat().st_size / 1e6:.2f} MB)")
            except Exception as e_nc:
                print(f"[!] Warning concatenating NetCDF: {e_nc}")

        return df_out


if __name__ == "__main__":
    extractor = MSWXSRDSExtractor(max_workers=8)
    _training_root = Path(__file__).resolve().parents[5]
    stations_path = _training_root / "S2S_Precip/Met_ML_Training/_DATASET_V0/_DATASET_RAW_PEKAL.csv"
    out_pq = _training_root / "S2S_SSRD/Met_ML_Training/_DATASET_NEW/_ML_DATA/mswx_srds_stations.parquet"
    extractor.extract_date_range("2023-07-01", "2025-09-30", stations_path, out_pq)
