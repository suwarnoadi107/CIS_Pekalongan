"""Site-Level Extraction for MSWEP Precipitation Data.

This module extracts MSWEP V2.80 daily precipitation values (in mm) at each active
weather station location specified in `active_weather_stations.csv` (or `_DATA_TOPO.csv`),
and writes the standardized tabular dataset to `_DATASET_NEW/_ML_DATA/mswep_raw.csv`.
"""

import os
import sys
from datetime import datetime, date
from pathlib import Path
from typing import Optional, Union, List, Dict, Any

import xarray as xr
import polars as pl
import numpy as np

try:
    from .config import (
        MSWEP_NEW_DIR,
        DATASET_NEW_DIR,
        START_DATE,
        END_DATE,
        LOGS_DIR,
    )
    from .mswep_retrieval import MSWEPRetrieval
except (ImportError, ValueError):
    current_dir = Path(__file__).resolve().parent
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    from config import (
        MSWEP_NEW_DIR,
        DATASET_NEW_DIR,
        START_DATE,
        END_DATE,
        LOGS_DIR,
    )
    from mswep_retrieval import MSWEPRetrieval


class MSWEPSiteExtraction:
    """Extracts site-specific MSWEP precipitation time-series for active weather stations."""

    def __init__(
        self,
        stations_csv: Optional[Union[str, Path]] = None,
        mswep_dir: Optional[Union[str, Path]] = None,
        output_csv: Optional[Union[str, Path]] = None,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
    ):
        """Initialize MSWEP Site Extraction.

        Parameters:
            stations_csv: Path to active_weather_stations.csv.
            mswep_dir: Root directory containing processed MSWEP NetCDFs.
            output_csv: Target output CSV path (defaults to _DATASET_NEW/_ML_DATA/mswep_raw.csv).
            start_date: Start date for extraction.
            end_date: End date for extraction.
        """
        # Resolve station file
        if stations_csv:
            self.stations_csv = Path(stations_csv)
        else:
            default_path = (
                Path(__file__).resolve().parent.parent.parent
                / "_0_AWS"
                / "_AWS_IDENTIFIER"
                / "active_weather_stations.csv"
            )
            self.stations_csv = default_path

        self.mswep_dir = Path(mswep_dir or MSWEP_NEW_DIR)
        ml_data_dir = Path(DATASET_NEW_DIR) / "_ML_DATA"
        os.makedirs(ml_data_dir, exist_ok=True)
        self.output_csv = Path(output_csv or (ml_data_dir / "mswep_raw.csv"))

        self.start_date = self._parse_date(start_date) or START_DATE
        self.end_date = self._parse_date(end_date) or END_DATE

    @staticmethod
    def _parse_date(d: Any) -> Optional[date]:
        if d is None:
            return None
        if isinstance(d, datetime):
            return d.date()
        if isinstance(d, date):
            return d
        try:
            return datetime.strptime(str(d).strip()[:10], "%Y-%m-%d").date()
        except Exception:
            return None

    def load_stations(self) -> pl.DataFrame:
        """Load and normalize weather station coordinates."""
        if not self.stations_csv.exists():
            raise FileNotFoundError(f"Stations catalog not found at: {self.stations_csv}")

        df = pl.read_csv(self.stations_csv)

        # Map column names
        id_col = "station_id" if "station_id" in df.columns else ("ID" if "ID" in df.columns else df.columns[0])
        lat_col = "latitude" if "latitude" in df.columns else ("lat" if "lat" in df.columns else "Latitude")
        lon_col = "longitude" if "longitude" in df.columns else ("lon" if "lon" in df.columns else "Longitude")

        # Cast to float
        stations_df = df.select([
            pl.col(id_col).cast(pl.Utf8).alias("ID"),
            pl.col(lat_col).cast(pl.Float64).alias("lat"),
            pl.col(lon_col).cast(pl.Float64).alias("lon"),
        ]).filter(pl.col("lat").is_not_null() & pl.col("lon").is_not_null()).unique(subset=["ID"])

        print(f"[✓] Loaded {len(stations_df)} station locations from {self.stations_csv.name}")
        return stations_df

    def load_mswep_dataset(self) -> Optional[xr.Dataset]:
        """Load and concatenate all available MSWEP NetCDFs in date range."""
        nc_files = sorted(list(self.mswep_dir.glob("**/*.nc")))
        if not nc_files:
            print(f"[!] No MSWEP NetCDF files found in {self.mswep_dir}. Triggering retrieval...")
            retriever = MSWEPRetrieval(output_dir=self.mswep_dir)
            nc_files = retriever.process_date_range(self.start_date, self.end_date)

        if not nc_files:
            print("[!] Failed to acquire MSWEP NetCDF datasets.")
            return None

        print(f"[*] Loading {len(nc_files)} MSWEP NetCDF file(s)...")
        try:
            ds = xr.open_mfdataset(nc_files, combine="by_coords")
        except Exception:
            # Fallback: open individually and concatenate
            datasets = [xr.open_dataset(f) for f in nc_files]
            ds = xr.concat(datasets, dim="time")

        # Standardize coord names
        if "latitude" not in ds.coords and "lat" in ds.coords:
            ds = ds.rename({"lat": "latitude"})
        if "longitude" not in ds.coords and "lon" in ds.coords:
            ds = ds.rename({"lon": "longitude"})

        # Sort and deduplicate along time coordinate
        if "time" in ds.coords:
            try:
                ds = ds.sortby("time")
                _, index = np.unique(ds["time"].values, return_index=True)
                ds = ds.isel(time=index)
            except Exception:
                pass

        # Slice to date range if available
        if self.start_date and self.end_date and "time" in ds.coords:
            try:
                s_dt = np.datetime64(self.start_date.strftime("%Y-%m-%d"))
                e_dt = np.datetime64(self.end_date.strftime("%Y-%m-%d")) + np.timedelta64(1, "D")
                mask = (ds["time"] >= s_dt) & (ds["time"] <= e_dt)
                if mask.any():
                    ds = ds.where(mask, drop=True)
            except Exception:
                pass

        return ds


    def extract_site_values(self) -> pl.DataFrame:
        """Extract daily precipitation time series at each station point."""
        stations_df = self.load_stations()
        ds = self.load_mswep_dataset()

        if ds is None:
            print("[!] Warning: MSWEP dataset unavailable for the specified range. Returning empty schema.")
            empty_df = pl.DataFrame(
                schema={
                    "ID": pl.Utf8,
                    "date": pl.Utf8,
                    "lat": pl.Float64,
                    "lon": pl.Float64,
                    "mswep_precip_mm": pl.Float64,
                    "mswep_precip_3d_acc_mm": pl.Float64,
                }
            )
            empty_df.write_csv(self.output_csv)
            return empty_df

        var_name = "precip" if "precip" in ds else ("precipitation" if "precipitation" in ds else list(ds.data_vars.keys())[0])
        records: List[Dict[str, Any]] = []

        print(f"[*] Extracting site-level MSWEP values across {len(stations_df)} stations...")
        for row in stations_df.iter_rows(named=True):
            st_id = row["ID"]
            lat = row["lat"]
            lon = row["lon"]

            try:
                point_da = ds[var_name].sel(latitude=lat, longitude=lon, method="nearest")
                times = [str(t)[:10] for t in point_da.time.values]
                values = point_da.values.flatten()

                for t_str, val in zip(times, values):
                    records.append({
                        "ID": st_id,
                        "date": t_str,
                        "lat": lat,
                        "lon": lon,
                        "mswep_precip_mm": float(val) if not np.isnan(val) else None,
                    })
            except Exception as e:
                print(f"[!] Error extracting for station {st_id}: {e}")

        result_df = pl.DataFrame(records)
        result_df = result_df.sort(["ID", "date"])

        # Calculate 3-day accumulated precipitation per station
        try:
            result_df = result_df.with_columns(
                pl.col("mswep_precip_mm")
                .rolling_sum(window_size=3, min_samples=1)
                .over("ID")
                .alias("mswep_precip_3d_acc_mm")
            )
        except Exception:
            result_df = result_df.with_columns(
                pl.col("mswep_precip_mm")
                .rolling_sum(window_size=3, min_periods=1)
                .over("ID")
                .alias("mswep_precip_3d_acc_mm")
            )

        # Merge with existing CSV if present to retain historical dates
        if self.output_csv.exists() and self.output_csv.stat().st_size > 100:
            try:
                old_df = pl.read_csv(self.output_csv, infer_schema_length=10000)
                result_df = pl.concat([old_df, result_df], how="diagonal_relaxed").unique(subset=["ID", "date"], keep="last").sort(["ID", "date"])
            except Exception:
                pass

        # Save to _DATASET_NEW/_ML_DATA/mswep_raw.csv
        result_df.write_csv(self.output_csv)
        print(f"[✓] Successfully saved MSWEP site extraction: {self.output_csv} ({len(result_df)} records)")
        return result_df



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="MSWEP Site-Level Data Extraction Engine")
    parser.add_argument("--start-date", type=str, default=None, help="Extraction start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="Extraction end date (YYYY-MM-DD)")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path")

    args = parser.parse_args()
    extractor = MSWEPSiteExtraction(
        start_date=args.start_date,
        end_date=args.end_date,
        output_csv=args.output,
    )
    extractor.extract_site_values()
