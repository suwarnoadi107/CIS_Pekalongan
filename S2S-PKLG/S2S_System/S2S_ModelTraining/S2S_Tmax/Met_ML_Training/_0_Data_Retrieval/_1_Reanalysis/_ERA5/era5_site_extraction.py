"""Site-Level Extraction for ERA5 Minimum Temperature (Tmin) Data.

This module extracts ERA5 daily Minimum Temperature (in °C) at each active weather station location
specified in `active_weather_stations.csv`, and writes the standardized tabular dataset to
`_DATASET_NEW/_ML_DATA/era5_raw.parquet` (and `.csv`).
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
        ERA5_NEW_DIR,
        DATASET_NEW_DIR,
        START_DATE,
        END_DATE,
        LOGS_DIR,
    )
    from .era5_retrieval import ERA5ZarrRetrieval
except (ImportError, ValueError):
    current_dir = Path(__file__).resolve().parent
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    from config import (
        ERA5_NEW_DIR,
        DATASET_NEW_DIR,
        START_DATE,
        END_DATE,
        LOGS_DIR,
    )
    from era5_retrieval import ERA5ZarrRetrieval


class ERA5SiteExtraction:
    """Extracts site-specific ERA5 Minimum Temperature time-series for active weather stations."""

    def __init__(
        self,
        stations_csv: Optional[Union[str, Path]] = None,
        era5_dir: Optional[Union[str, Path]] = None,
        output_csv: Optional[Union[str, Path]] = None,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
    ):
        """Initialize ERA5 Site Extraction."""
        if stations_csv:
            self.stations_csv = Path(stations_csv)
        else:
            candidates = [
                Path(__file__).resolve().parents[2] / "_0_AWS" / "_AWS_IDENTIFIER" / "active_weather_stations.csv",
                Path(__file__).resolve().parents[3] / "_0_Data_Retrieval" / "_0_AWS" / "_AWS_IDENTIFIER" / "active_weather_stations.csv",
                Path(__file__).resolve().parents[4] / "S2S_Precip" / "Met_ML_Training" / "_0_Data_Retrieval" / "_0_AWS" / "_AWS_IDENTIFIER" / "active_weather_stations.csv",
            ]
            self.stations_csv = next((c for c in candidates if c.exists()), candidates[0])

        self.era5_dir = Path(era5_dir or ERA5_NEW_DIR)
        self.output_csv = Path(output_csv or (DATASET_NEW_DIR / "_ML_DATA" / "era5_raw.parquet"))
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)

        self.start_date = start_date or START_DATE
        self.end_date = end_date or END_DATE

    def load_stations(self) -> pl.DataFrame:
        """Load and validate active weather stations catalog."""
        if not self.stations_csv.exists():
            raise FileNotFoundError(f"Stations metadata CSV not found: {self.stations_csv}")

        df = pl.read_csv(self.stations_csv)
        id_col = next((c for c in ["station_id", "ID", "Station_ID", "id"] if c in df.columns), df.columns[0])
        lat_col = next((c for c in ["lat", "latitude", "Latitude", "Lat"] if c in df.columns), None)
        lon_col = next((c for c in ["lon", "longitude", "Longitude", "Lon"] if c in df.columns), None)

        if not lat_col or not lon_col:
            raise ValueError(f"Station coordinates not found in {self.stations_csv}. Columns: {df.columns}")

        clean_df = df.select([
            pl.col(id_col).cast(pl.Utf8).alias("ID"),
            pl.col(lat_col).cast(pl.Float64).alias("lat"),
            pl.col(lon_col).cast(pl.Float64).alias("lon"),
        ]).unique(subset=["ID"])

        print(f"[✓] Loaded {len(clean_df)} active weather stations from {self.stations_csv.name}")
        return clean_df

    def _load_all_nc_files(self) -> Optional[xr.Dataset]:
        """Load and concatenate all available monthly ERA5 NetCDFs."""
        nc_files = sorted(list(self.era5_dir.glob("era5_tmax_*.nc")))
        if not nc_files:
            nc_files = sorted(list(self.era5_dir.glob("era5_tmin_*.nc")))
        if not nc_files:
            print(f"[!] No ERA5 NetCDF files found in {self.era5_dir}")
            return None

        datasets = []
        for p in nc_files:
            try:
                if p.stat().st_size < 1000:
                    print(f"[!] Warning: Skipping invalid/empty ERA5 file ({p.stat().st_size} bytes): {p.name}")
                    continue
                ds = xr.open_dataset(p)
                # Standardize coordinate names
                if "lat" in ds.coords and "latitude" not in ds.coords:
                    ds = ds.rename({"lat": "latitude"})
                if "lon" in ds.coords and "longitude" not in ds.coords:
                    ds = ds.rename({"lon": "longitude"})
                if "time" not in ds.coords or len(ds.coords) == 0:
                    print(f"[!] Warning: Skipping ERA5 file missing 'time' coordinate: {p.name}")
                    continue
                datasets.append(ds)
            except Exception as e:
                print(f"[!] Warning: Could not open {p.name}: {e}")

        if not datasets:
            return None

        combined = xr.concat(datasets, dim="time")
        combined = combined.drop_duplicates(dim="time").sortby("time")
        return combined

    def extract_site_values(self) -> Optional[pl.DataFrame]:
        """Extract daily ERA5 Maximum Temperature (era5_tmax) across all active stations."""
        stations_df = self.load_stations()
        ds = self._load_all_nc_files()

        if ds is None:
            print("[!] Cannot extract ERA5 site values: Dataset is empty.")
            return None

        # Determine target variable
        target_var = "air_temperature" if "air_temperature" in ds.data_vars else ("tmax" if "tmax" in ds.data_vars else ("tmin" if "tmin" in ds.data_vars else list(ds.data_vars.keys())[0]))

        print(f"[*] Extracting ERA5 Maximum Temperature ({target_var} -> era5_tmax) for {len(stations_df)} stations...")
        records = []
        time_values = ds.time.values

        for row in stations_df.iter_rows(named=True):
            st_id = row["ID"]
            st_lat = float(row["lat"])
            st_lon = float(row["lon"])

            try:
                pt_series = ds[target_var].sel(latitude=st_lat, longitude=st_lon, method="nearest").values
                for t_val, v in zip(time_values, pt_series):
                    date_str = str(np.datetime_as_string(t_val, unit="D"))
                    val_float = float(v) if not np.isnan(v) else None
                    records.append({
                        "ID": st_id,
                        "date": date_str,
                        "lat": st_lat,
                        "lon": st_lon,
                        "era5_tmax": val_float
                    })
            except Exception as e:
                print(f"[!] Error extracting station {st_id}: {e}")

        if not records:
            return None

        df_result = pl.DataFrame(records).sort(["ID", "date"])

        # Save parquet and csv
        if self.output_csv.suffix == ".parquet":
            df_result.write_parquet(self.output_csv)
            df_result.write_csv(self.output_csv.with_suffix(".csv"))
        else:
            df_result.write_csv(self.output_csv)
            df_result.write_parquet(self.output_csv.with_suffix(".parquet"))

        print(f"[✓] Successfully saved ERA5 site extraction table: {self.output_csv.name} ({len(df_result)} records)")
        return df_result


def main():
    import argparse
    parser = argparse.ArgumentParser(description="ERA5 Site-Level Feature Extraction")
    parser.add_argument("--output", type=str, default=None, help="Output file path (.parquet or .csv)")
    args = parser.parse_args()

    extractor = ERA5SiteExtraction(output_csv=args.output)
    extractor.extract_site_values()


if __name__ == "__main__":
    main()
