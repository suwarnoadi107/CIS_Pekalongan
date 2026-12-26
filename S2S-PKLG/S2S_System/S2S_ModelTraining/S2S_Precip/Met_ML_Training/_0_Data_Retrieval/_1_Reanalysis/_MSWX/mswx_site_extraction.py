"""Site-Level Extraction for MSWX Temperature (Tavg) & Relative Humidity Data.

This module extracts MSWX V1.00 daily Mean Temperature (in °C) and Relative Humidity (in %)
at each active weather station location specified in `active_weather_stations.csv`,
and writes the standardized tabular dataset to `_DATASET_NEW/_ML_DATA/mswx_raw.csv`.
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
        MSWX_NEW_DIR,
        DATASET_NEW_DIR,
        START_DATE,
        END_DATE,
        LOGS_DIR,
    )
    from .mswx_retrieval import MSWXRetrieval
except (ImportError, ValueError):
    current_dir = Path(__file__).resolve().parent
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    from config import (
        MSWX_NEW_DIR,
        DATASET_NEW_DIR,
        START_DATE,
        END_DATE,
        LOGS_DIR,
    )
    from mswx_retrieval import MSWXRetrieval


class MSWXSiteExtraction:
    """Extracts site-specific MSWX Temperature (Tavg) and Relative Humidity time-series for active weather stations."""

    def __init__(
        self,
        stations_csv: Optional[Union[str, Path]] = None,
        mswx_dir: Optional[Union[str, Path]] = None,
        output_csv: Optional[Union[str, Path]] = None,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
    ):
        """Initialize MSWX Site Extraction.

        Parameters:
            stations_csv: Path to active_weather_stations.csv.
            mswx_dir: Root directory containing processed MSWX NetCDFs.
            output_csv: Target output CSV path (defaults to _DATASET_NEW/_ML_DATA/mswx_raw.csv).
            start_date: Start date for extraction.
            end_date: End date for extraction.
        """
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

        self.mswx_dir = Path(mswx_dir or MSWX_NEW_DIR)
        ml_data_dir = Path(DATASET_NEW_DIR) / "_ML_DATA"
        os.makedirs(ml_data_dir, exist_ok=True)
        self.output_csv = Path(output_csv or (ml_data_dir / "mswx_raw.csv"))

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

    def _load_nc_variable_dataset(self, pattern: str, variable_name: str) -> Optional[xr.Dataset]:
        """Load NetCDF datasets matching pattern, triggering retrieval if needed."""
        nc_files = sorted(list(self.mswx_dir.glob(f"**/*{pattern}*.nc")))

        # If specific pattern not found, also check for generic .nc files
        if not nc_files:
            all_nc = sorted(list(self.mswx_dir.glob("**/*.nc")))
            for f in all_nc:
                try:
                    with xr.open_dataset(f) as temp_ds:
                        if any(c in temp_ds.data_vars for c in [variable_name, "air_temperature", "relative_humidity"]):
                            nc_files.append(f)
                except Exception:
                    pass

        if not nc_files:
            print(f"[*] No MSWX NetCDF files matching *{pattern}*.nc in {self.mswx_dir}. Triggering {variable_name} retrieval...")
            retriever = MSWXRetrieval(output_dir=self.mswx_dir)
            nc_files = retriever.process_date_range(self.start_date, self.end_date, variable=variable_name)

        if not nc_files:
            print(f"[!] Warning: No MSWX NetCDFs available for {variable_name}.")
            return None

        print(f"[*] Loading {len(nc_files)} MSWX NetCDF file(s) for {variable_name}...")
        try:
            ds = xr.open_mfdataset(nc_files, combine="by_coords")
        except Exception:
            datasets = [xr.open_dataset(f) for f in nc_files]
            ds = xr.concat(datasets, dim="time", join="override")

        if "latitude" not in ds.coords and "lat" in ds.coords:
            ds = ds.rename({"lat": "latitude"})
        if "longitude" not in ds.coords and "lon" in ds.coords:
            ds = ds.rename({"lon": "longitude"})

        if "time" in ds.coords:
            try:
                ds = ds.sortby("time")
                _, index = np.unique(ds["time"].values, return_index=True)
                ds = ds.isel(time=index)
            except Exception:
                pass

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

    def _extract_points(self, ds: xr.Dataset, candidates: List[str], stations_df: pl.DataFrame, target_col: str) -> Optional[pl.DataFrame]:
        """Extract point time-series for candidates from dataset."""
        var_name = None
        for c in candidates:
            if c in ds.data_vars:
                var_name = c
                break
        if var_name is None and len(ds.data_vars) > 0:
            var_name = list(ds.data_vars.keys())[0]

        if not var_name or var_name not in ds:
            return None

        lat_k = "latitude" if "latitude" in ds.coords else "lat"
        lon_k = "longitude" if "longitude" in ds.coords else "lon"

        records = []
        for row in stations_df.iter_rows(named=True):
            st_id = row["ID"]
            lat = row["lat"]
            lon = row["lon"]
            try:
                point_da = ds[var_name].sel({lat_k: lat, lon_k: lon}, method="nearest")
                times = [str(t)[:10] for t in point_da.time.values]
                values = point_da.values.flatten()
                for t_str, val in zip(times, values):
                    records.append({
                        "ID": st_id,
                        "date": t_str,
                        "lat": lat,
                        "lon": lon,
                        target_col: float(val) if not np.isnan(val) else None,
                    })
            except Exception as e:
                print(f"[!] Error extracting {target_col} for {st_id}: {e}")

        if not records:
            return None
        return pl.DataFrame(records).sort(["ID", "date"])

    def extract_site_values(self) -> pl.DataFrame:
        """Extract daily MSWX variables (Tmin, Tmax, Tavg, RelHum, SSRD/SWd, Wind) time series."""
        stations_df = self.load_stations()
        extracted_dfs: Dict[str, pl.DataFrame] = {}

        var_specs = [
            ("tmin", "Tmin", ["air_temperature", "tmin", "temp", "tair"], "mswx_tmin", "Minimum Temperature (Tmin in °C)"),
            ("tmax", "Tmax", ["air_temperature", "tmax", "temp", "tair"], "mswx_tmax", "Maximum Temperature (Tmax in °C)"),
            ("tavg", "Temp", ["air_temperature", "temp", "tavg", "tair"], "mswx_tavg", "Mean Temperature (Tavg in °C)"),
            ("relhum", "RelHum", ["relative_humidity", "RelHum", "rel_hum", "rh"], "mswx_relhum_pct", "Relative Humidity (%)"),
            ("ssrd", "SWd", ["downward_shortwave_flux", "SWdown", "swd", "ssrd", "rsds"], "mswx_ssrd", "Shortwave Solar Radiation (W/m²)"),
            ("wind", "Wind", ["wind_speed", "Wind", "ws", "sfcWind"], "mswx_wind", "10m Wind Speed (m/s)"),
        ]

        for file_prefix, var_key, candidates, target_col, label in var_specs:
            print(f"[*] Extracting site-level MSWX {label} across {len(stations_df)} stations...")
            ds = self._load_nc_variable_dataset(file_prefix, var_key)
            if ds is not None:
                df_var = self._extract_points(ds, candidates, stations_df, target_col)
                if df_var is not None:
                    extracted_dfs[target_col] = df_var
                    print(f"  [✓] Extracted {len(df_var)} {target_col} records.")

        # Combine all extracted variables
        if extracted_dfs:
            # Base table
            base_col = list(extracted_dfs.keys())[0]
            result_df = extracted_dfs[base_col]
            for col_name, df_var in extracted_dfs.items():
                if col_name == base_col:
                    continue
                result_df = result_df.join(
                    df_var.select(["ID", "date", "lat", "lon", col_name]),
                    on=["ID", "date"],
                    how="full",
                    coalesce=True,
                )
                if "lat_right" in result_df.columns:
                    result_df = result_df.with_columns([
                        pl.coalesce(["lat", "lat_right"]).alias("lat"),
                        pl.coalesce(["lon", "lon_right"]).alias("lon"),
                    ]).drop(["lat_right", "lon_right"])
        else:
            print("[!] Warning: No MSWX datasets loaded. Outputting empty schema.")
            result_df = pl.DataFrame(
                schema={
                    "ID": pl.Utf8,
                    "date": pl.Utf8,
                    "lat": pl.Float64,
                    "lon": pl.Float64,
                    "mswx_tmin": pl.Float64,
                    "mswx_tmax": pl.Float64,
                    "mswx_tavg": pl.Float64,
                    "mswx_relhum_pct": pl.Float64,
                    "mswx_ssrd": pl.Float64,
                    "mswx_wind": pl.Float64,
                }
            )

        # Ensure lat and lon are always non-null by falling back to stations_df lookup
        result_df = result_df.join(
            stations_df.select([pl.col("ID"), pl.col("lat").alias("st_lat"), pl.col("lon").alias("st_lon")]),
            on="ID",
            how="left",
        ).with_columns([
            pl.coalesce(["lat", "st_lat"]).alias("lat"),
            pl.coalesce(["lon", "st_lon"]).alias("lon"),
        ]).drop(["st_lat", "st_lon"])

        # Standardize columns presence
        all_cols = ["mswx_tmin", "mswx_tmax", "mswx_tavg", "mswx_relhum_pct", "mswx_ssrd", "mswx_wind"]
        for col in all_cols:
            if col not in result_df.columns:
                result_df = result_df.with_columns(pl.lit(None, dtype=pl.Float64).alias(col))

        select_cols = ["ID", "date", "lat", "lon"] + all_cols
        result_df = result_df.select(select_cols).sort(["ID", "date"])

        # Merge with existing dataset if present to retain historical dates
        if self.output_csv.exists() and self.output_csv.stat().st_size > 100:
            try:
                old_df = pl.read_csv(self.output_csv, infer_schema_length=10000)
                result_df = pl.concat([old_df, result_df], how="diagonal_relaxed").unique(subset=["ID", "date"], keep="last").sort(["ID", "date"])
            except Exception:
                pass

        # Save to CSV and Parquet
        result_df.write_csv(self.output_csv)
        try:
            result_df.write_parquet(self.output_csv.with_suffix(".parquet"), compression="zstd")
        except Exception:
            pass

        print(f"[✓] Successfully saved MSWX site extraction: {self.output_csv} ({len(result_df)} records)")
        return result_df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="MSWX Temperature & Relative Humidity Site-Level Extraction Engine")
    parser.add_argument("--start-date", type=str, default=None, help="Extraction start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="Extraction end date (YYYY-MM-DD)")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path")

    args = parser.parse_args()
    extractor = MSWXSiteExtraction(
        start_date=args.start_date,
        end_date=args.end_date,
        output_csv=args.output,
    )
    extractor.extract_site_values()
