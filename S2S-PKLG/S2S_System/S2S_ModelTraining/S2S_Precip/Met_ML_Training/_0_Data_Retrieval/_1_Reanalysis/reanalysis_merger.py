"""Master Reanalysis & Topography Merger for Machine Learning Pipeline.

This module coordinates site-level extractions from:
1. CHIRPS Precipitation (`chirps_raw.csv` in mm)
2. MSWEP Precipitation (`mswep_raw.csv` in mm)
3. MSWX Relative Humidity (`mswx_raw.csv` in %)
4. Topography Metrics (`_DATA_TOPO.csv`)

And merges them along `['ID', 'date']` into `_DATASET_NEW/_ML_DATA/reanalysis_merge.csv`.
"""

import os
import sys
import argparse
import logging
from datetime import datetime, date
from pathlib import Path
from typing import Optional, Union, List, Dict, Any

import polars as pl

try:
    from ._CHIRPS.chirps_site_extraction import CHIRPSSiteExtraction
    from ._MSWEP.mswep_site_extraction import MSWEPSiteExtraction
    from ._MSWX.mswx_site_extraction import MSWXSiteExtraction
except (ImportError, ValueError):
    current_dir = Path(__file__).resolve().parent
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    from _CHIRPS.chirps_site_extraction import CHIRPSSiteExtraction
    from _MSWEP.mswep_site_extraction import MSWEPSiteExtraction
    from _MSWX.mswx_site_extraction import MSWXSiteExtraction


class ReanalysisMerger:
    """Master orchestrator for reanalysis site-level feature extraction and topography merging."""

    def __init__(
        self,
        ml_data_dir: Optional[Union[str, Path]] = None,
        topo_csv: Optional[Union[str, Path]] = None,
        output_csv: Optional[Union[str, Path]] = None,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
    ):
        """Initialize Reanalysis Merger.

        Parameters:
            ml_data_dir: Directory where raw site extracts and merged files are stored.
            topo_csv: Path to master _DATA_TOPO.csv.
            output_csv: Output CSV destination (defaults to _DATASET_NEW/_ML_DATA/reanalysis_merge.csv).
            start_date: Optional start date override.
            end_date: Optional end date override.
        """
        reanalysis_dir = Path(__file__).resolve().parent
        data_retrieval_dir = reanalysis_dir.parent
        met_ml_dir = data_retrieval_dir.parent

        self.ml_data_dir = Path(ml_data_dir or (met_ml_dir / "_DATASET_NEW" / "_ML_DATA"))
        os.makedirs(self.ml_data_dir, exist_ok=True)

        if topo_csv:
            self.topo_csv = Path(topo_csv)
        else:
            cand1 = met_ml_dir / "_DATASET_NEW" / "_DATA_TOPO" / "_DATA_TOPO.csv"
            cand2 = met_ml_dir / "_DATASET_V0" / "_DATA_TOPO.csv"
            self.topo_csv = cand1 if cand1.exists() else cand2

        self.output_csv = Path(output_csv or (self.ml_data_dir / "reanalysis_topo_raw.csv"))
        self.start_date = start_date
        self.end_date = end_date


        self.chirps_csv = self.ml_data_dir / "chirps_raw.csv"
        self.mswep_csv = self.ml_data_dir / "mswep_raw.csv"
        self.mswx_csv = self.ml_data_dir / "mswx_raw.csv"
        self.era5_csv = self.ml_data_dir / "era5_raw.parquet"

    def _needs_extraction(self, file_path: Path, force_refresh: bool) -> bool:
        """Check if site extraction file needs to run based on presence and full [start_date, end_date] range coverage."""
        if force_refresh or not file_path.exists() or file_path.stat().st_size < 100:
            return True
        try:
            df = pl.read_parquet(file_path) if file_path.suffix == ".parquet" else pl.read_csv(file_path, infer_schema_length=5000)
            dcol = next((c for c in ["date", "Date", "time"] if c in df.columns), None)
            if not dcol or len(df) == 0:
                return True
            s_req = str(self.start_date)[:10] if self.start_date else None
            e_req = str(self.end_date)[:10] if self.end_date else None
            if s_req and e_req:
                df_sub = df.filter(
                    (pl.col(dcol).cast(pl.Utf8).str.slice(0, 10) >= s_req) &
                    (pl.col(dcol).cast(pl.Utf8).str.slice(0, 10) <= e_req)
                )
                if len(df_sub) == 0:
                    return True
                min_sub = str(df_sub[dcol].min())[:10]
                max_sub = str(df_sub[dcol].max())[:10]
                if min_sub > s_req or max_sub < e_req:
                    return True
            return False
        except Exception:
            return True

    def run_extractions(self, force_refresh: bool = False) -> Dict[str, pl.DataFrame]:
        """Execute site extraction for CHIRPS, MSWEP, MSWX, and ERA5 if files do not exist or force_refresh=True."""
        dfs: Dict[str, pl.DataFrame] = {}

        # 1. CHIRPS
        if self._needs_extraction(self.chirps_csv, force_refresh):
            print("\n" + "=" * 70)
            print("🌧️  [1/4] EXTRACTING CHIRPS SITE DATA (mm)...")
            print("=" * 70)
            extractor = CHIRPSSiteExtraction(
                output_csv=self.chirps_csv,
                start_date=self.start_date,
                end_date=self.end_date,
            )
            dfs["chirps"] = extractor.extract_site_values()
        else:
            print(f"[✓] Found existing CHIRPS raw site dataset covering up to {self.end_date}: {self.chirps_csv.name}")
            dfs["chirps"] = pl.read_csv(self.chirps_csv, schema_overrides={"ID": pl.Utf8}, infer_schema_length=10000)

        # 2. MSWEP
        if self._needs_extraction(self.mswep_csv, force_refresh):
            print("\n" + "=" * 70)
            print("🌦️  [2/4] EXTRACTING MSWEP SITE DATA (mm)...")
            print("=" * 70)
            extractor = MSWEPSiteExtraction(
                output_csv=self.mswep_csv,
                start_date=self.start_date,
                end_date=self.end_date,
            )
            dfs["mswep"] = extractor.extract_site_values()
        else:
            print(f"[✓] Found existing MSWEP raw site dataset covering up to {self.end_date}: {self.mswep_csv.name}")
            dfs["mswep"] = pl.read_csv(self.mswep_csv, schema_overrides={"ID": pl.Utf8}, infer_schema_length=10000)

        # 3. MSWX
        if self._needs_extraction(self.mswx_csv, force_refresh):
            print("\n" + "=" * 70)
            print("💧 [3/4] EXTRACTING MSWX (Tmin, Tmax, Tavg, RH, SSRD, Wind) SITE DATA...")
            print("=" * 70)
            extractor = MSWXSiteExtraction(
                output_csv=self.mswx_csv,
                start_date=self.start_date,
                end_date=self.end_date,
            )
            dfs["mswx"] = extractor.extract_site_values()
        else:
            print(f"[✓] Found existing MSWX raw site dataset covering up to {self.end_date}: {self.mswx_csv.name}")
            dfs["mswx"] = pl.read_csv(self.mswx_csv, schema_overrides={"ID": pl.Utf8}, infer_schema_length=10000)

        # 4. ERA5
        try:
            from ._ERA5.era5_site_extraction import ERA5SiteExtraction
            if self._needs_extraction(self.era5_csv, force_refresh):
                print("\n" + "=" * 70)
                print("🌐 [4/4] EXTRACTING ERA5 (Tmin, Tmax, Tavg, D2M, SSRD, Wind) SITE DATA...")
                print("=" * 70)
                extractor = ERA5SiteExtraction(
                    output_csv=self.era5_csv,
                    start_date=self.start_date,
                    end_date=self.end_date,
                )
                df_era5 = extractor.extract_site_values()
                if df_era5 is not None:
                    dfs["era5"] = df_era5
            elif self.era5_csv.exists():
                print(f"[✓] Found existing ERA5 raw site dataset covering up to {self.end_date}: {self.era5_csv.name}")
                dfs["era5"] = pl.read_parquet(self.era5_csv) if self.era5_csv.suffix == ".parquet" else pl.read_csv(self.era5_csv, schema_overrides={"ID": pl.Utf8}, infer_schema_length=10000)
        except Exception as ex_era5:
            print(f"[*] Note: ERA5 site extraction skipped or encountered: {ex_era5}")

        return dfs

    def merge_all(self, force_refresh_extractions: bool = False) -> pl.DataFrame:
        """Merge CHIRPS, MSWEP, MSWX, ERA5, and Topography into reanalysis_merge.csv."""
        print("=" * 75)
        print("🔗 STARTING REANALYSIS & TOPOGRAPHY MASTER MERGE")
        print(f"[*] ML Data Directory : {self.ml_data_dir}")
        print(f"[*] Target Output CSV : {self.output_csv}")
        print("=" * 75)

        # Extract/load reanalysis datasets
        dfs = self.run_extractions(force_refresh=force_refresh_extractions)
        
        # Helper to safely select and cast ID, date, lat, lon and all feature columns
        def _prep_df(df_in: pl.DataFrame) -> pl.DataFrame:
            exprs = [
                pl.col("ID").cast(pl.Utf8),
                pl.col("date").cast(pl.Utf8),
            ]
            if "lat" in df_in.columns:
                exprs.append(pl.col("lat").round(4).cast(pl.Float64))
            if "lon" in df_in.columns:
                exprs.append(pl.col("lon").round(4).cast(pl.Float64))
            for c in df_in.columns:
                if c not in ["ID", "date", "lat", "lon"]:
                    exprs.append(pl.col(c).cast(pl.Float64))
            return df_in.select(exprs)

        df_chirps = _prep_df(dfs["chirps"])
        df_mswep = _prep_df(dfs["mswep"])
        df_mswx = _prep_df(dfs["mswx"])

        print("\n[*] Joining CHIRPS, MSWEP, MSWX, and ERA5 on ['ID', 'date', 'lat', 'lon']...")
        join_keys = ["ID", "date", "lat", "lon"]
        reanalysis_df = df_chirps.join(df_mswep, on=join_keys, how="full", coalesce=True)
        reanalysis_df = reanalysis_df.join(df_mswx, on=join_keys, how="full", coalesce=True)

        if "era5" in dfs and dfs["era5"] is not None and not dfs["era5"].is_empty():
            df_era5 = _prep_df(dfs["era5"])
            reanalysis_df = reanalysis_df.join(df_era5, on=join_keys, how="full", coalesce=True)


        print(f"[✓] Reanalysis joined rows: {len(reanalysis_df)}")

        # Merge with Topography dataset
        if self.topo_csv and self.topo_csv.exists():
            print(f"\n[*] Merging with Topography master dataset: {self.topo_csv.name}...")
            topo_df = pl.read_parquet(self.topo_csv) if self.topo_csv.suffix == ".parquet" else pl.read_csv(self.topo_csv, schema_overrides={"ID": pl.Utf8}, infer_schema_length=10000)

            # Ensure ID and date are strings
            topo_df = topo_df.with_columns([
                pl.col("ID").cast(pl.Utf8),
                pl.col("date").cast(pl.Utf8),
            ])
            reanalysis_df = reanalysis_df.with_columns([
                pl.col("ID").cast(pl.Utf8),
                pl.col("date").cast(pl.Utf8),
            ])

            # Coalesce lat/lon if both exist
            merged_df = topo_df.join(
                reanalysis_df,
                on=["ID", "date"],
                how="full",
                coalesce=True,
            )
            if "lat_right" in merged_df.columns:
                merged_df = merged_df.with_columns([
                    pl.coalesce(["lat", "lat_right"]).alias("lat"),
                    pl.coalesce(["lon", "lon_right"]).alias("lon"),
                ]).drop(["lat_right", "lon_right"])
        else:
            print("[!] Warning: Topography master dataset not found. Saving reanalysis features only.")
            merged_df = reanalysis_df

        # Sort and deduplicate
        merged_df = (
            merged_df
            .unique(subset=["ID", "date"], keep="first")
            .sort(["ID", "date"])
        )

        # Save to Parquet and CSV
        out_pq = self.output_csv.with_suffix(".parquet")
        os.makedirs(out_pq.parent, exist_ok=True)
        merged_df.write_parquet(out_pq, compression="zstd")

        print("\n" + "=" * 75)
        print("🎉 REANALYSIS & TOPOGRAPHY MERGE COMPLETE!")
        print(f"[*] Output Parquet : {out_pq}")
        print(f"[*] Total Rows     : {len(merged_df):,}")
        print(f"[*] Total Columns  : {len(merged_df.columns)}")
        print(f"[*] Parquet Size   : {out_pq.stat().st_size / 1e6:.2f} MB")
        print("=" * 75)

        return merged_df


def main():
    """CLI entry point for Reanalysis Merger."""
    parser = argparse.ArgumentParser(description="Master Reanalysis & Topography Feature Merger")
    parser.add_argument("--force-refresh", action="store_true", help="Force re-extraction of site CSVs")
    parser.add_argument("--start-date", type=str, default=None, help="Start date override (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="End date override (YYYY-MM-DD)")
    parser.add_argument("--output", type=str, default=None, help="Output destination for reanalysis_merge.csv")

    args = parser.parse_args()
    merger = ReanalysisMerger(
        start_date=args.start_date,
        end_date=args.end_date,
        output_csv=args.output,
    )
    merger.merge_all(force_refresh_extractions=args.force_refresh)


if __name__ == "__main__":
    main()
