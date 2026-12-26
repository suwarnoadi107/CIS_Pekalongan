"""Pekalongan Master Dataset Updater Engine.

This module concatenates and harmonizes `pekal_raw.csv` with `update_obs_reanal_topo_raw.csv`
into an ever-expanding, standardized 24-column master dataset for Meteorological ML model training.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional, Union, List

import polars as pl

try:
    from .config import (
        PEKAL_RH_RAW_PATH,
        PEKAL_RAW_PATH,
        UPDATE_OBS_REANAL_TOPO_RAW_PATH,
        V0_PEKAL_RAW_PATH,
        STANDARD_COLUMNS,
        DATA_ML_DIR,
    )
except (ImportError, ValueError):
    current_dir = Path(__file__).resolve().parent
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    from config import (
        PEKAL_RH_RAW_PATH,
        PEKAL_RAW_PATH,
        UPDATE_OBS_REANAL_TOPO_RAW_PATH,
        V0_PEKAL_RAW_PATH,
        STANDARD_COLUMNS,
        DATA_ML_DIR,
    )


class PekalDataUpdater:
    """Consolidates and updates pekal_rh_raw.csv with newly retrieved observation & reanalysis datasets."""

    def __init__(
        self,
        pekal_raw_path: Optional[Union[str, Path]] = None,
        update_obs_path: Optional[Union[str, Path]] = None,
        v0_raw_path: Optional[Union[str, Path]] = None,
    ):
        """Initialize Pekalongan Dataset Updater.

        Parameters:
            pekal_raw_path: Destination master pekal_rh_raw.csv path.
            update_obs_path: Newly retrieved and processed update_obs_reanal_topo_raw.csv path.
            v0_raw_path: Baseline V0 dataset path for initial creation if pekal_rh_raw.csv is missing.
        """
        if pekal_raw_path:
            self.pekal_raw_path = Path(pekal_raw_path)
        else:
            cand1 = PEKAL_RH_RAW_PATH.with_suffix(".parquet")
            cand2 = PEKAL_RH_RAW_PATH
            cand3 = DATA_ML_DIR / "pekal_raw.csv"
            self.pekal_raw_path = cand1 if cand1.exists() else (cand2 if cand2.exists() else (cand3 if cand3.exists() else cand1))

        self.update_obs_path = Path(update_obs_path or UPDATE_OBS_REANAL_TOPO_RAW_PATH)
        if not self.update_obs_path.exists() and self.update_obs_path.with_suffix(".parquet").exists():
            self.update_obs_path = self.update_obs_path.with_suffix(".parquet")

        self.v0_raw_path = Path(v0_raw_path or V0_PEKAL_RAW_PATH)
        if not self.v0_raw_path.exists() and self.v0_raw_path.with_suffix(".parquet").exists():
            self.v0_raw_path = self.v0_raw_path.with_suffix(".parquet")

        os.makedirs(self.pekal_raw_path.parent, exist_ok=True)


    def load_or_create_pekal_raw(self) -> pl.DataFrame:
        """Load pekal_rh_raw (parquet or csv) or initialize it from _DATASET_RAW_PEKAL."""
        target_p = self.pekal_raw_path
        if not target_p.exists():
            if target_p.with_suffix(".parquet").exists():
                target_p = target_p.with_suffix(".parquet")
            elif target_p.with_suffix(".csv").exists():
                target_p = target_p.with_suffix(".csv")

        if target_p.exists():
            print(f"[*] Loading existing pekal_raw from: {target_p.name}")
            df = pl.read_parquet(target_p) if target_p.suffix == ".parquet" else pl.read_csv(target_p)
            return self._standardize_schema(df)

        if self.v0_raw_path.exists():
            print(f"[*] Initializing pekal_raw from baseline V0 dataset: {self.v0_raw_path.name}")
            df_v0 = pl.read_parquet(self.v0_raw_path) if self.v0_raw_path.suffix == ".parquet" else pl.read_csv(self.v0_raw_path)

            mapping = {
                "lon": pl.col("lon").cast(pl.Float64) if "lon" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "lat": pl.col("lat").cast(pl.Float64) if "lat" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "date": pl.col("Date").cast(pl.Utf8).str.slice(0, 10) if "Date" in df_v0.columns else pl.col("date").cast(pl.Utf8),
                "hillshade": pl.col("hillshade").cast(pl.Float64) if "hillshade" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "ID": pl.col("ID").cast(pl.Utf8) if "ID" in df_v0.columns else pl.lit(None, dtype=pl.Utf8),
                "Longitude": pl.col("Longitude").cast(pl.Utf8) if "Longitude" in df_v0.columns else pl.lit(None, dtype=pl.Utf8),
                "Latitude": pl.col("Latitude").cast(pl.Utf8) if "Latitude" in df_v0.columns else pl.lit(None, dtype=pl.Utf8),
                "Elevasi (m)": pl.col("Elevasi (m)").cast(pl.Int64) if "Elevasi (m)" in df_v0.columns else pl.lit(None, dtype=pl.Int64),
                "elev": pl.col("elev").cast(pl.Float64) if "elev" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "relief_10km": pl.col("relief_10km").cast(pl.Float64) if "relief_10km" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "dist_coast_m": pl.col("dist_coast_m").cast(pl.Float64) if "dist_coast_m" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "dist_coast_km": pl.col("dist_coast_km").cast(pl.Float64) if "dist_coast_km" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "chirps_precip_mm": pl.col("CHIRPS-V3").cast(pl.Float64) if "CHIRPS-V3" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "chirps_precip_3d_acc_mm": pl.col("CHIRPSV3_sum3").cast(pl.Float64) if "CHIRPSV3_sum3" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "mswep_precip_mm": pl.col("MSWEP").cast(pl.Float64) if "MSWEP" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "mswep_precip_3d_acc_mm": pl.col("MSWEP_sum3").cast(pl.Float64) if "MSWEP_sum3" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "mswx_relhum_pct": pl.col("MSWX RH").cast(pl.Float64) if "MSWX RH" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "temp_c": pl.col("AWS Tavg").cast(pl.Float64) if "AWS Tavg" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "temp_c_max": pl.col("AWS Tmax").cast(pl.Float64) if "AWS Tmax" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "temp_c_min": pl.col("AWS Tmin").cast(pl.Float64) if "AWS Tmin" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "dew_point_temp_c": pl.col("AWS Dew Point").cast(pl.Float64) if "AWS Dew Point" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "rh_percent": pl.col("AWS RH").cast(pl.Float64) if "AWS RH" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "precip_rate_mm": pl.lit(None, dtype=pl.Float64),
                "precip_acc_mm": pl.col("AWS").cast(pl.Float64) if "AWS" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "wind_dir_deg": pl.lit(None, dtype=pl.Float64),
                "wind_speed_ms": pl.col("MSWX WS (m/s)").cast(pl.Float64) if "MSWX WS (m/s)" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "mswx_tmin": pl.col("MSWX Tmin").cast(pl.Float64) if "MSWX Tmin" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "mswx_tmax": pl.col("MSWX Tmax").cast(pl.Float64) if "MSWX Tmax" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "mswx_tavg": pl.col("MSWX Tavg").cast(pl.Float64) if "MSWX Tavg" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "mswx_ssrd": pl.col("MSWX SRDS").cast(pl.Float64) if "MSWX SRDS" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "mswx_wind": pl.col("MSWX WS (m/s)").cast(pl.Float64) if "MSWX WS (m/s)" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "era5_tmin": pl.col("ERA5 Tmin").cast(pl.Float64) if "ERA5 Tmin" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "era5_tmax": pl.col("ERA5 Tmax").cast(pl.Float64) if "ERA5 Tmax" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "era5_tavg": pl.col("MSWX Tavg").cast(pl.Float64) if "MSWX Tavg" in df_v0.columns else pl.lit(None, dtype=pl.Float64),
                "era5_d2m": pl.lit(None, dtype=pl.Float64),
                "era5_ssrd": pl.lit(None, dtype=pl.Float64),
                "era5_u10": pl.lit(None, dtype=pl.Float64),
                "era5_v10": pl.lit(None, dtype=pl.Float64),
            }

            for c in STANDARD_COLUMNS:
                if c not in mapping:
                    mapping[c] = pl.lit(None, dtype=pl.Float64)

            exprs = [mapping[col].alias(col) for col in STANDARD_COLUMNS]
            df_init = df_v0.select(exprs).unique(subset=["ID", "date"]).sort(["ID", "date"])
            df_init.write_csv(self.pekal_raw_path)
            return df_init

        raise FileNotFoundError(f"Neither {self.pekal_raw_path} nor {self.v0_raw_path} could be found.")

    def _standardize_schema(self, df: pl.DataFrame) -> pl.DataFrame:
        """Ensure dataframe matches standard 24-column types, ordering, and 4-decimal coordinates."""
        exprs = []
        for col in STANDARD_COLUMNS:
            if col not in df.columns:
                exprs.append(pl.lit(None).alias(col))
            else:
                if col in ["ID", "Longitude", "Latitude", "date"]:
                    exprs.append(pl.col(col).cast(pl.Utf8).alias(col))
                elif col == "Elevasi (m)":
                    exprs.append(pl.col(col).cast(pl.Int64).alias(col))
                elif col in ["lon", "lat"]:
                    exprs.append(pl.col(col).cast(pl.Float64).round(4).alias(col))
                else:
                    exprs.append(pl.col(col).cast(pl.Float64).alias(col))
        return df.select(exprs)

    def update_pekal_raw(self) -> pl.DataFrame:
        """Concatenate pekal_raw.csv with update_obs_reanal_topo_raw.csv and persist the result."""
        print("=" * 80)
        print("🔄 RUNNING PEKALONGAN MASTER DATASET CONCATENATION & UPDATE")
        print(f"[*] Base Dataset   : {self.pekal_raw_path}")
        print(f"[*] Update Source  : {self.update_obs_path}")
        print("=" * 80)

        # 1. Load Base Dataset
        pekal_df = self.load_or_create_pekal_raw()
        initial_count = len(pekal_df)
        print(f"[✓] Base pekal_raw.csv records : {initial_count} rows")

        # 2. Load Update Dataset
        if not self.update_obs_path.exists():
            print(f"[!] Warning: Update file {self.update_obs_path} not found. Skipping concat.")
            return pekal_df

        raw_update = pl.read_parquet(self.update_obs_path) if self.update_obs_path.suffix == ".parquet" else pl.read_csv(self.update_obs_path)
        update_df = self._standardize_schema(raw_update)
        print(f"[✓] Update dataset records      : {len(update_df)} rows")

        # 3. Concatenate and Deduplicate (Prioritizing newest and non-null records)
        print("[*] Concatenating datasets across all stations and dates...")
        combined_df = pl.concat([pekal_df, update_df], how="diagonal_relaxed")

        # Sort so non-null observations / latest updates come first, then deduplicate on ['ID', 'date']
        sort_cols = ["ID", "date"]
        sort_desc = [False, False]
        for candidate in ["precip_acc_mm", "temp_c", "wind_speed_ms", "ssrd", "temp_c_min", "temp_c_max"]:
            if candidate in combined_df.columns:
                sort_cols.append(candidate)
                sort_desc.append(True)

        combined_df = (
            combined_df
            .sort(sort_cols, descending=sort_desc, nulls_last=True)
            .unique(subset=["ID", "date"], keep="first")
            .sort(["ID", "date"])
        )

        final_count = len(combined_df)
        net_new = final_count - initial_count

        # 4. Save updated master dataset in Parquet format
        out_pq = self.pekal_raw_path.with_suffix(".parquet")
        combined_df.write_parquet(out_pq, compression="zstd")

        print("\n" + "=" * 80)
        print("🎉 PEKALONGAN MASTER DATASET UPDATE COMPLETED SUCCESSFULLY!")
        print(f"[*] Master File Path : {out_pq}")
        print(f"[*] File Size        : {out_pq.stat().st_size / 1e6:.2f} MB")
        print(f"[*] Initial Rows     : {initial_count}")
        print(f"[*] Net New Rows     : +{net_new}")
        print(f"[*] Total Rows Now   : {final_count}")
        print(f"[*] Total Columns    : {len(combined_df.columns)}")
        print("=" * 80)

        return combined_df


def main():
    """CLI entry point for Pekalongan Data Updater."""
    parser = argparse.ArgumentParser(description="Update pekal_raw.csv with update_obs_reanal_topo_raw.csv")
    parser.add_argument("--pekal-raw", type=str, default=None, help="Path to pekal_raw.csv")
    parser.add_argument("--update-obs", type=str, default=None, help="Path to update_obs_reanal_topo_raw.csv")

    args = parser.parse_args()
    updater = PekalDataUpdater(
        pekal_raw_path=args.pekal_raw,
        update_obs_path=args.update_obs,
    )
    updater.update_pekal_raw()


if __name__ == "__main__":
    main()
