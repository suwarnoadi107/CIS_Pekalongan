"""Raw ML Data Merger: Consolidates AWS Observations with Reanalysis & Topography.

This module:
1. Scans all individual station CSV files in `_DATASET_NEW/_DATA_AWS/DAILY/*.csv`.
2. Extracts station `ID` from filename, standardizes columns (`date`, `temp_c`, `temp_c_max`, `temp_c_min`, `dew_point_temp_c`, `rh_percent`, `precip_rate_mm`, `precip_acc_mm`).
3. Merges all AWS station records with `_DATASET_NEW/_ML_DATA/reanalysis_merge.csv` along `['ID', 'date']`.
4. Saves the consolidated master ML dataset as `_DATASET_NEW/_ML_DATA/raw_ml_data.csv`.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional, Union, List

import polars as pl

# Resolve directory paths
CURRENT_DIR = Path(__file__).resolve().parent
DATA_RETRIEVAL_DIR = CURRENT_DIR.parent
MET_ML_DIR = DATA_RETRIEVAL_DIR.parent

DATASET_NEW_DIR = MET_ML_DIR / "_DATASET_NEW"
DATA_AWS_DAILY_DIR = DATASET_NEW_DIR / "_DATA_AWS" / "DAILY"
ML_DATA_DIR = DATASET_NEW_DIR / "_ML_DATA"
REANALYSIS_TOPO_RAW_CSV = ML_DATA_DIR / "reanalysis_topo_raw.csv"
UPDATE_OBS_REANAL_TOPO_RAW_CSV = ML_DATA_DIR / "update_obs_reanal_topo_raw.csv"


class RawMLDataMerger:
    """Merges ground-truth AWS daily measurements with gridded reanalysis and topography features."""

    def __init__(
        self,
        aws_daily_dir: Optional[Union[str, Path]] = None,
        reanalysis_csv: Optional[Union[str, Path]] = None,
        output_csv: Optional[Union[str, Path]] = None,
    ):
        """Initialize Raw ML Data Merger.

        Parameters:
            aws_daily_dir: Directory containing daily station CSV files.
            reanalysis_csv: Path to reanalysis_topo_raw.csv.
            output_csv: Target output CSV (defaults to _DATASET_NEW/_ML_DATA/update_obs_reanal_topo_raw.csv).
        """
        self.aws_daily_dir = Path(aws_daily_dir or DATA_AWS_DAILY_DIR)
        
        if reanalysis_csv:
            self.reanalysis_csv = Path(reanalysis_csv)
        else:
            cand1 = REANALYSIS_TOPO_RAW_CSV.with_suffix(".parquet")
            cand2 = REANALYSIS_TOPO_RAW_CSV
            cand3 = ML_DATA_DIR / "reanalysis_merge.parquet"
            cand4 = ML_DATA_DIR / "reanalysis_merge.csv"
            self.reanalysis_csv = cand1 if cand1.exists() else (cand2 if cand2.exists() else (cand3 if cand3.exists() else cand4))

        self.output_csv = Path(output_csv or UPDATE_OBS_REANAL_TOPO_RAW_CSV)
        os.makedirs(self.output_csv.parent, exist_ok=True)


    def load_all_aws_daily(self) -> pl.DataFrame:
        """Scan and combine all station CSVs in DAILY directory into a single table with station coordinates."""
        csv_files = sorted(list(self.aws_daily_dir.glob("*.csv")))
        if not csv_files:
            print(f"[!] Warning: No AWS daily CSV files found in {self.aws_daily_dir}")
            return pl.DataFrame(
                schema={
                    "ID": pl.Utf8,
                    "date": pl.Utf8,
                    "lat": pl.Float64,
                    "lon": pl.Float64,
                    "temp_c": pl.Float64,
                    "temp_c_max": pl.Float64,
                    "temp_c_min": pl.Float64,
                    "dew_point_temp_c": pl.Float64,
                    "rh_percent": pl.Float64,
                    "precip_rate_mm": pl.Float64,
                    "precip_acc_mm": pl.Float64,
                    "wind_dir_deg": pl.Float64,
                    "wind_speed_ms": pl.Float64,
                }
            )

        # Load station coordinates lookup if available
        stations_csv = DATA_RETRIEVAL_DIR / "_0_AWS" / "_AWS_IDENTIFIER" / "active_weather_stations.csv"
        coord_map = {}
        if stations_csv.exists():
            try:
                st_df = pl.read_csv(stations_csv)
                id_col = "station_id" if "station_id" in st_df.columns else "ID"
                lat_col = "latitude" if "latitude" in st_df.columns else "lat"
                lon_col = "longitude" if "longitude" in st_df.columns else "lon"
                for row in st_df.iter_rows(named=True):
                    coord_map[str(row[id_col])] = (float(row[lat_col]), float(row[lon_col]))
            except Exception:
                pass

        print(f"[*] Found {len(csv_files)} AWS daily CSV file(s) in {self.aws_daily_dir.name}...")
        station_dfs: List[pl.DataFrame] = []

        for f in csv_files:
            st_id = f.stem  # e.g. IPEKAL5
            try:
                df = pl.read_csv(f)
                if df.is_empty():
                    continue

                # Standardize date column
                date_col = "date" if "date" in df.columns else ("Date" if "Date" in df.columns else df.columns[0])

                st_lat, st_lon = coord_map.get(st_id, (None, None))

                # Build standardized expression list
                exprs = [
                    pl.lit(st_id).cast(pl.Utf8).alias("ID"),
                    pl.col(date_col).cast(pl.Utf8).str.slice(0, 10).alias("date"),
                    pl.lit(st_lat).cast(pl.Float64).alias("lat"),
                    pl.lit(st_lon).cast(pl.Float64).alias("lon"),
                ]

                # Map standard meteorological observation variables
                col_map = {
                    "temp_c": "temp_c",
                    "temp_c_max": "temp_c_max",
                    "temp_c_min": "temp_c_min",
                    "dew_point_temp_c": "dew_point_temp_c",
                    "rh_percent": "rh_percent",
                    "precip_rate_mm": "precip_rate_mm",
                    "precip_acc_mm": "precip_acc_mm",
                    "wind_dir_deg": "wind_dir_deg",
                    "wind_speed_ms": "wind_speed_ms",
                }

                for src_col, target_col in col_map.items():
                    if src_col in df.columns:
                        exprs.append(pl.col(src_col).cast(pl.Float64).alias(target_col))
                    else:
                        exprs.append(pl.lit(None, dtype=pl.Float64).alias(target_col))

                std_df = df.select(exprs)
                station_dfs.append(std_df)
                print(f"  [✓] Loaded AWS {st_id}: {len(std_df)} daily record(s)")

            except Exception as e:
                print(f"  [!] Error reading {f.name}: {e}")


        if not station_dfs:
            raise RuntimeError("No valid AWS daily records could be loaded.")

        combined_aws = pl.concat(station_dfs).unique(subset=["ID", "date"]).sort(["ID", "date"])
        print(f"[✓] Total combined AWS records: {len(combined_aws)} rows across {len(station_dfs)} station(s)")
        return combined_aws

    def merge_with_reanalysis(self) -> pl.DataFrame:
        """Merge all AWS daily records with reanalysis_merge.csv and save raw_ml_data.csv."""
        print("=" * 80)
        print("🔗 STARTING AWS & REANALYSIS & TOPOGRAPHY MERGE (RAW ML DATA)")
        print(f"[*] AWS Daily Source : {self.aws_daily_dir}")
        print(f"[*] Reanalysis Source: {self.reanalysis_csv}")
        print(f"[*] Destination      : {self.output_csv}")
        print("=" * 80)

        # 1. Load AWS Data
        aws_df = self.load_all_aws_daily()

        # 2. Load Reanalysis & Topography Data
        p = self.reanalysis_csv
        if not p.exists():
            if p.with_suffix(".parquet").exists():
                p = p.with_suffix(".parquet")
            elif p.with_suffix(".csv").exists():
                p = p.with_suffix(".csv")

        if not p.exists():
            print(f"[!] Warning: Reanalysis file not found at {p}. Proceeding with AWS data only.")
            reanalysis_df = pl.DataFrame()
        else:
            print(f"[*] Reading reanalysis master dataset: {p.name}...")
            reanalysis_df = pl.read_parquet(p) if p.suffix == ".parquet" else pl.read_csv(p)

        # Ensure ID and date are strings
        aws_df = aws_df.with_columns([
            pl.col("ID").cast(pl.Utf8),
            pl.col("date").cast(pl.Utf8),
        ])
        if not reanalysis_df.is_empty():
            reanalysis_df = reanalysis_df.with_columns([
                pl.col("ID").cast(pl.Utf8),
                pl.col("date").cast(pl.Utf8),
            ])

        print(f"[*] Joining AWS observations ({len(aws_df)} rows) with Reanalysis/Topo ({len(reanalysis_df)} rows)...")

        # Full outer join on ['ID', 'date'] so neither AWS nor Reanalysis observations are lost
        raw_ml_df = reanalysis_df.join(
            aws_df,
            on=["ID", "date"],
            how="full",
            coalesce=True,
        )

        if "lat_right" in raw_ml_df.columns:
            raw_ml_df = raw_ml_df.with_columns([
                pl.coalesce(["lat", "lat_right"]).alias("lat"),
                pl.coalesce(["lon", "lon_right"]).alias("lon"),
            ]).drop(["lat_right", "lon_right"])

        # Ensure consistent 4-decimal precision for coordinates
        raw_ml_df = raw_ml_df.with_columns([
            pl.col("lat").round(4),
            pl.col("lon").round(4),
        ])

        # Deduplicate and sort
        raw_ml_df = raw_ml_df.unique(subset=["ID", "date"]).sort(["ID", "date"])

        # Apply Advanced Precipitation Quality Control (Precip-QC: Spatial & Reanalysis Cross-Check)
        try:
            aws_retrieval_dir = DATA_RETRIEVAL_DIR / "_0_AWS" / "_AWS_RETRIEVAL"
            if str(aws_retrieval_dir) not in sys.path:
                sys.path.insert(0, str(aws_retrieval_dir))
            from precip_qc import PrecipitationQualityControl

            precip_qc = PrecipitationQualityControl()
            audit_report_path = ML_DATA_DIR / "precip_qc_audit_report.json"
            raw_ml_df = precip_qc.run_full_precip_qc(
                raw_ml_df,
                station_col="ID",
                date_col="date",
                precip_col="precip_acc_mm",
                lat_col="lat",
                lon_col="lon",
                export_report_path=audit_report_path
            )
        except Exception as ex_qc:
            print(f"[*] Note: Precip-QC skipped or error: {ex_qc}")

        # Write to Parquet
        out_pq = self.output_csv.with_suffix(".parquet")
        raw_ml_df.write_parquet(out_pq, compression="zstd")
        print("\n" + "=" * 80)
        print(f"🎉 RAW ML DATA MERGE COMPLETED: {out_pq}")
        print(f"[*] Total Rows    : {len(raw_ml_df):,}")
        print(f"[*] Total Columns : {len(raw_ml_df.columns)}")
        print(f"[*] Parquet Size  : {out_pq.stat().st_size / 1e6:.2f} MB")
        print("=" * 80)
        return raw_ml_df


def main():
    """CLI entry point for Raw ML Data Merger."""
    parser = argparse.ArgumentParser(description="Merge AWS Daily Data with Reanalysis & Topography")
    parser.add_argument("--aws-dir", type=str, default=None, help="Directory of AWS daily CSVs")
    parser.add_argument("--reanalysis-csv", type=str, default=None, help="Path to reanalysis_merge.csv")
    parser.add_argument("--output", type=str, default=None, help="Path to output raw_ml_data.csv")

    args = parser.parse_args()
    merger = RawMLDataMerger(
        aws_daily_dir=args.aws_dir,
        reanalysis_csv=args.reanalysis_csv,
        output_csv=args.output,
    )
    merger.merge_with_reanalysis()


if __name__ == "__main__":
    main()
