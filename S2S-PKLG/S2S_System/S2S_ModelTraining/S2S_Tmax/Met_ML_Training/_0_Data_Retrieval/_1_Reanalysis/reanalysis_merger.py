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
    from ._MSWX.mswx_site_extraction import MSWXSiteExtraction
    from ._ERA5.era5_site_extraction import ERA5SiteExtraction
except (ImportError, ValueError):
    current_dir = Path(__file__).resolve().parent
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    from _MSWX.mswx_site_extraction import MSWXSiteExtraction
    from _ERA5.era5_site_extraction import ERA5SiteExtraction


class ReanalysisMerger:
    """Master orchestrator for reanalysis site-level feature extraction and topography merging for S2S Tavg."""

    def __init__(
        self,
        ml_data_dir: Optional[Union[str, Path]] = None,
        topo_csv: Optional[Union[str, Path]] = None,
        output_csv: Optional[Union[str, Path]] = None,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
    ):
        """Initialize Reanalysis Merger."""
        reanalysis_dir = Path(__file__).resolve().parent
        data_retrieval_dir = reanalysis_dir.parent
        met_ml_dir = data_retrieval_dir.parent

        self.ml_data_dir = Path(ml_data_dir or (met_ml_dir / "_DATASET_NEW" / "_ML_DATA"))
        os.makedirs(self.ml_data_dir, exist_ok=True)

        if topo_csv:
            self.topo_csv = Path(topo_csv)
        else:
            candidates = [
                met_ml_dir / "_DATASET_NEW" / "_DATA_TOPO" / "_DATA_TOPO.parquet",
                met_ml_dir / "_DATASET_NEW" / "_DATA_TOPO" / "_DATA_TOPO.csv",
                met_ml_dir / "_DATASET_V0" / "_DATA_TOPO.parquet",
                met_ml_dir / "_DATASET_V0" / "_DATA_TOPO.csv",
                met_ml_dir.parent.parent / "S2S_Precip" / "Met_ML_Training" / "_DATASET_NEW" / "_DATA_TOPO" / "_DATA_TOPO.parquet",
                met_ml_dir.parent.parent / "S2S_System" / "Met_ML_Training" / "_DATASET_NEW" / "_DATA_TOPO" / "_DATA_TOPO.parquet",
            ]
            self.topo_csv = next((c for c in candidates if c.exists()), candidates[0])

        self.output_csv = Path(output_csv or (self.ml_data_dir / "reanalysis_topo_raw.csv"))
        self.start_date = start_date
        self.end_date = end_date

        cand_mswx_pq = self.ml_data_dir / "mswx_raw.parquet"
        cand_mswx_csv = self.ml_data_dir / "mswx_raw.csv"
        self.mswx_csv = cand_mswx_pq if cand_mswx_pq.exists() else cand_mswx_csv

        cand_era5_pq = self.ml_data_dir / "era5_raw.parquet"
        cand_era5_csv = self.ml_data_dir / "era5_raw.csv"
        self.era5_csv = cand_era5_pq if cand_era5_pq.exists() else cand_era5_csv

    def run_extractions(self, force_refresh: bool = False) -> Dict[str, pl.DataFrame]:
        """Execute site extraction for MSWX and ERA5 if files do not exist or force_refresh=True."""
        dfs: Dict[str, pl.DataFrame] = {}

        # 1. MSWX Site Extraction (Optional - skipped if no NetCDFs present)
        need_extract_mswx = not self.mswx_csv.exists() or force_refresh
        if not need_extract_mswx:
            try:
                df_existing = pl.read_parquet(self.mswx_csv) if self.mswx_csv.suffix == ".parquet" else pl.read_csv(self.mswx_csv)
                date_c = next((c for c in ["date", "Date", "time"] if c in df_existing.columns), None)
                s_req = str(self.start_date)[:10] if self.start_date else None
                e_req = str(self.end_date)[:10] if self.end_date else None
                if not date_c or len(df_existing) == 0:
                    need_extract_mswx = True
                elif s_req and e_req:
                    df_sub = df_existing.filter(
                        (pl.col(date_c).cast(pl.Utf8).str.slice(0, 10) >= s_req) &
                        (pl.col(date_c).cast(pl.Utf8).str.slice(0, 10) <= e_req)
                    )
                    if len(df_sub) == 0:
                        need_extract_mswx = True
                    else:
                        min_sub = str(df_sub[date_c].min())[:10]
                        max_sub = str(df_sub[date_c].max())[:10]
                        if min_sub > s_req or max_sub < e_req:
                            need_extract_mswx = True
                        else:
                            dfs["mswx"] = df_existing
                            print(f"[✓] Found existing MSWX raw site dataset covering range {self.start_date} to {self.end_date}: {self.mswx_csv.name}")
            except Exception:
                pass

        if need_extract_mswx:
            # Check if any MSWX NetCDFs exist locally before attempting extraction
            mswx_nc_files = list(Path(self.ml_data_dir.parent / "_DATA_MSWX").glob("*.nc"))
            if mswx_nc_files:
                try:
                    print("\n" + "=" * 70)
                    print("💧 EXTRACTING MSWX SITE DATA...")
                    print("=" * 70)
                    extractor = MSWXSiteExtraction(
                        output_csv=self.mswx_csv,
                        start_date=self.start_date,
                        end_date=self.end_date,
                    )
                    dfs["mswx"] = extractor.extract_site_values()
                except Exception as e:
                    print(f"[!] Warning: MSWX extraction skipped ({e})")
            else:
                print("[*] No local MSWX NetCDF files present; using ERA5 as primary reanalysis.")

        # 2. ERA5 Site Extraction (Primary)
        need_extract_era5 = not self.era5_csv.exists() or force_refresh
        if not need_extract_era5:
            try:
                df_era5_exist = pl.read_parquet(self.era5_csv) if self.era5_csv.suffix == ".parquet" else pl.read_csv(self.era5_csv)
                date_c = next((c for c in ["date", "Date", "time"] if c in df_era5_exist.columns), None)
                s_req = str(self.start_date)[:10] if self.start_date else None
                e_req = str(self.end_date)[:10] if self.end_date else None
                if not date_c or len(df_era5_exist) == 0:
                    need_extract_era5 = True
                elif s_req and e_req:
                    df_sub = df_era5_exist.filter(
                        (pl.col(date_c).cast(pl.Utf8).str.slice(0, 10) >= s_req) &
                        (pl.col(date_c).cast(pl.Utf8).str.slice(0, 10) <= e_req)
                    )
                    if len(df_sub) == 0:
                        need_extract_era5 = True
                    else:
                        min_sub = str(df_sub[date_c].min())[:10]
                        max_sub = str(df_sub[date_c].max())[:10]
                        if min_sub > s_req or max_sub < e_req:
                            need_extract_era5 = True
                        else:
                            dfs["era5"] = df_era5_exist
                            print(f"[✓] Found existing ERA5 raw site dataset covering range {self.start_date} to {self.end_date}: {self.era5_csv.name} ({len(df_era5_exist)} rows)")
            except Exception:
                need_extract_era5 = True

        if need_extract_era5:
            print("\n" + "=" * 70)
            print("🌍 EXTRACTING ERA5 SITE DATA (TMIN)...")
            print("=" * 70)
            extractor_era5 = ERA5SiteExtraction(
                output_csv=self.era5_csv,
                start_date=self.start_date,
                end_date=self.end_date,
            )
            dfs["era5"] = extractor_era5.extract_site_values()

        return dfs

    def merge_all(self, force_refresh_extractions: bool = False) -> pl.DataFrame:
        """Merge MSWX, ERA5, and Topography into reanalysis_topo_raw.parquet."""
        print("=" * 75)
        print("🔗 STARTING REANALYSIS & TOPOGRAPHY MASTER MERGE (S2S TMIN)")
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

        reanalysis_df = None
        if "mswx" in dfs and dfs["mswx"] is not None and len(dfs["mswx"]) > 0:
            reanalysis_df = _prep_df(dfs["mswx"])
            print(f"[✓] MSWX site records: {len(reanalysis_df)}")

        if "era5" in dfs and dfs["era5"] is not None and len(dfs["era5"]) > 0:
            era5_clean = _prep_df(dfs["era5"])
            if reanalysis_df is not None:
                reanalysis_df = reanalysis_df.join(
                    era5_clean.select([c for c in ["ID", "date", "lat", "lon", "era5_tmin"] if c in era5_clean.columns]),
                    on=["ID", "date"],
                    how="full",
                    coalesce=True
                )
                if "lat_right" in reanalysis_df.columns:
                    reanalysis_df = reanalysis_df.with_columns([
                        pl.coalesce(["lat", "lat_right"]).alias("lat"),
                        pl.coalesce(["lon", "lon_right"]).alias("lon"),
                    ]).drop(["lat_right", "lon_right"])
                print(f"[✓] Joined ERA5 site records: {len(reanalysis_df)} combined rows (ERA5 + MSWX)")
            else:
                reanalysis_df = era5_clean
                print(f"[✓] Using ERA5 as primary reanalysis records: {len(reanalysis_df)} rows")

        if reanalysis_df is None:
            raise ValueError("No reanalysis records available to merge!")

        # Merge with Topography dataset
        if self.topo_csv and self.topo_csv.exists():
            print(f"\n[*] Merging with Topography master dataset: {self.topo_csv.name}...")
            topo_df = pl.read_parquet(self.topo_csv) if self.topo_csv.suffix == ".parquet" else pl.read_csv(self.topo_csv)

            # Ensure ID and date are strings
            topo_df = topo_df.with_columns([
                pl.col("ID").cast(pl.Utf8),
                pl.col("date").cast(pl.Utf8),
            ])
            reanalysis_df = reanalysis_df.with_columns([
                pl.col("ID").cast(pl.Utf8),
                pl.col("date").cast(pl.Utf8),
            ])

            # Join topography
            merged_df = topo_df.join(
                reanalysis_df,
                on=["ID", "date"],
                how="inner",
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

        # Optional date filtering if start_date/end_date are provided
        if self.start_date:
            merged_df = merged_df.filter(pl.col("date") >= str(self.start_date))
        if self.end_date:
            merged_df = merged_df.filter(pl.col("date") <= str(self.end_date))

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
        print(f"[*] Date Range     : {merged_df['date'].min()} to {merged_df['date'].max()}")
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
