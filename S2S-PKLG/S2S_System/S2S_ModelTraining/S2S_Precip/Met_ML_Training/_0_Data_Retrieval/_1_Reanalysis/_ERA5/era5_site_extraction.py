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

    def _load_nc_files_for_pattern(self, pattern: str) -> Optional[xr.Dataset]:
        """Load and concatenate NetCDF files matching pattern from ERA5 directories."""
        cand_dirs = [
            self.era5_dir,
            self.era5_dir.parent / "_DATA_ERA5",
            Path(__file__).resolve().parents[4] / "S2S_DataTraining" / "Reanalysis" / "ERA5",
            Path(__file__).resolve().parents[5] / "S2S_DataTraining" / "Reanalysis" / "ERA5",
        ]
        nc_files = []
        for d in cand_dirs:
            if d.exists():
                nc_files.extend(sorted(list(d.glob(pattern))))

        # Deduplicate paths
        seen = set()
        unique_files = []
        for f in nc_files:
            if f.name not in seen:
                seen.add(f.name)
                unique_files.append(f)

        if not unique_files:
            return None

        datasets = []
        for p in unique_files:
            try:
                ds = xr.open_dataset(p)
                if "lat" in ds.coords and "latitude" not in ds.coords:
                    ds = ds.rename({"lat": "latitude"})
                if "lon" in ds.coords and "longitude" not in ds.coords:
                    ds = ds.rename({"lon": "longitude"})
                datasets.append(ds)
            except Exception as e:
                print(f"[!] Warning: Could not open {p.name}: {e}")

        if not datasets:
            return None

        try:
            combined = xr.concat(datasets, dim="time")
            combined = combined.drop_duplicates(dim="time").sortby("time")
            return combined
        except Exception:
            return datasets[0]

    def _extract_var_from_dataset(
        self,
        ds: xr.Dataset,
        candidates: List[str],
        stations_df: pl.DataFrame,
        target_col: str,
    ) -> Optional[pl.DataFrame]:
        var_name = next((c for c in candidates if c in ds.data_vars), None)
        if var_name is None and len(ds.data_vars) > 0:
            var_name = list(ds.data_vars.keys())[0]

        if not var_name or var_name not in ds:
            return None

        time_values = ds.time.values
        records = []
        for row in stations_df.iter_rows(named=True):
            st_id = row["ID"]
            st_lat = float(row["lat"])
            st_lon = float(row["lon"])
            try:
                pt_series = ds[var_name].sel(latitude=st_lat, longitude=st_lon, method="nearest").values.flatten()
                for t_val, v in zip(time_values, pt_series):
                    date_str = str(np.datetime_as_string(t_val, unit="D"))
                    val_float = float(v) if not np.isnan(v) else None
                    records.append({
                        "ID": st_id,
                        "date": date_str,
                        "lat": st_lat,
                        "lon": st_lon,
                        target_col: val_float,
                    })
            except Exception as e:
                pass

        if not records:
            return None
        return pl.DataFrame(records).sort(["ID", "date"])

    def extract_site_values(self) -> Optional[pl.DataFrame]:
        """Extract daily ERA5 variables (Tmin, Tmax, Tavg, D2M, SSRD, u10, v10) across all active stations."""
        stations_df = self.load_stations()
        extracted: Dict[str, pl.DataFrame] = {}

        specs = [
            ("era5_tmax_*.nc", ["air_temperature", "tmax", "temp"], "era5_tmax", "Maximum Temperature"),
            ("era5_tmin_*.nc", ["air_temperature", "tmin", "temp"], "era5_tmin", "Minimum Temperature"),
            ("era5_tavg_*.nc", ["air_temperature", "tavg", "temp"], "era5_tavg", "Mean Temperature"),
            ("era5_d2m_*.nc", ["d2m", "dew_point", "dewpoint"], "era5_d2m", "Dew Point Temperature"),
            ("*ssrd*.nc", ["ssrd", "srds", "surface_solar_radiation_downwards"], "era5_ssrd", "SSRD Solar Radiation"),
            ("*wind*.nc", ["u10", "u", "u_wind"], "era5_u10", "U10 Wind Component"),
            ("*wind*.nc", ["v10", "v", "v_wind"], "era5_v10", "V10 Wind Component"),
        ]

        for pattern, cand_vars, target_col, label in specs:
            ds = self._load_nc_files_for_pattern(pattern)
            if ds is not None:
                df_var = self._extract_var_from_dataset(ds, cand_vars, stations_df, target_col)
                if df_var is not None:
                    extracted[target_col] = df_var
                    print(f"  [✓] Extracted {len(df_var)} {target_col} ({label}) records.")

        # Check existing parquet caches for SSRD and Wind if NetCDFs were missing
        aux_candidates = [
            Path(__file__).resolve().parents[4] / "S2S_SSRD" / "Met_ML_Training" / "_DATASET_NEW" / "_ML_DATA",
            Path(__file__).resolve().parents[4] / "S2S_Wind" / "Met_ML_Training" / "_DATASET_NEW" / "_ML_DATA",
        ]
        for aux_dir in aux_candidates:
            srds_pq = aux_dir / "era5_srds_stations.parquet"
            if "era5_ssrd" not in extracted and srds_pq.exists():
                try:
                    df_s = pl.read_parquet(srds_pq)
                    s_col = next((c for c in ["ERA5 SRDS", "ssrd", "era5_ssrd"] if c in df_s.columns), None)
                    if s_col:
                        extracted["era5_ssrd"] = df_s.select([
                            pl.col("ID").cast(pl.Utf8),
                            pl.col("date").cast(pl.Utf8).str.slice(0, 10),
                            pl.col(s_col).cast(pl.Float64).alias("era5_ssrd"),
                        ])
                        print(f"  [✓] Ingested {len(extracted['era5_ssrd'])} era5_ssrd records from {srds_pq.name}.")
                except Exception:
                    pass

            uv_pq = aux_dir / "era5_uv_stations.parquet"
            if ("era5_u10" not in extracted or "era5_v10" not in extracted) and uv_pq.exists():
                try:
                    df_uv = pl.read_parquet(uv_pq)
                    u_col = next((c for c in ["ERA5 u (m/s)", "u10", "u"] if c in df_uv.columns), None)
                    v_col = next((c for c in ["ERA5 v (m/s)", "v10", "v"] if c in df_uv.columns), None)
                    if u_col and v_col:
                        extracted["era5_uv"] = df_uv.select([
                            pl.col("ID").cast(pl.Utf8),
                            pl.col("date").cast(pl.Utf8).str.slice(0, 10),
                            pl.col(u_col).cast(pl.Float64).alias("era5_u10"),
                            pl.col(v_col).cast(pl.Float64).alias("era5_v10"),
                        ])
                        print(f"  [✓] Ingested {len(extracted['era5_uv'])} era5_u10/v10 records from {uv_pq.name}.")
                except Exception:
                    pass

        target_cols = ["era5_tmin", "era5_tmax", "era5_tavg", "era5_d2m", "era5_ssrd", "era5_u10", "era5_v10"]
        if not extracted:
            print("[!] Warning: No ERA5 NetCDF/Parquet datasets found. Outputting empty schema.")
            df_result = pl.DataFrame(
                schema={
                    "ID": pl.Utf8,
                    "date": pl.Utf8,
                    "lat": pl.Float64,
                    "lon": pl.Float64,
                    **{c: pl.Float64 for c in target_cols}
                }
            )
        else:
            first_k = list(extracted.keys())[0]
            df_result = extracted[first_k]
            for k, df_v in extracted.items():
                if k == first_k:
                    continue
                join_cols = [c for c in df_v.columns if c not in ["ID", "date", "lat", "lon"]]
                df_result = df_result.join(
                    df_v.select(["ID", "date"] + join_cols),
                    on=["ID", "date"],
                    how="full",
                    coalesce=True,
                )

        # Standardize coordinates and column presence
        df_result = df_result.join(
            stations_df.select([pl.col("ID"), pl.col("lat").alias("st_lat"), pl.col("lon").alias("st_lon")]),
            on="ID",
            how="left",
        )
        coord_exprs = []
        if "lat" in df_result.columns:
            coord_exprs.append(pl.coalesce(["lat", "st_lat"]).alias("lat"))
        else:
            coord_exprs.append(pl.col("st_lat").alias("lat"))
        if "lon" in df_result.columns:
            coord_exprs.append(pl.coalesce(["lon", "st_lon"]).alias("lon"))
        else:
            coord_exprs.append(pl.col("st_lon").alias("lon"))

        df_result = df_result.with_columns(coord_exprs).drop([c for c in ["st_lat", "st_lon"] if c in df_result.columns])

        for c in target_cols:
            if c not in df_result.columns:
                df_result = df_result.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))

        select_cols = ["ID", "date", "lat", "lon"] + target_cols
        df_result = df_result.select(select_cols).sort(["ID", "date"])

        # Merge with existing parquet/csv if present to retain historical dates
        out_pq = self.output_csv.with_suffix(".parquet")
        if out_pq.exists() and out_pq.stat().st_size > 100:
            try:
                old_df = pl.read_parquet(out_pq)
                df_result = pl.concat([old_df, df_result], how="diagonal_relaxed").unique(subset=["ID", "date"], keep="last").sort(["ID", "date"])
            except Exception:
                pass

        # Save to Parquet and CSV
        df_result.write_parquet(out_pq, compression="zstd")
        df_result.write_csv(self.output_csv.with_suffix(".csv"))

        print(f"[✓] Successfully saved ERA5 site extraction table: {out_pq.name} ({len(df_result)} records)")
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
