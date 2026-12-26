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
except (ImportError, ValueError):
    current_dir = Path(__file__).resolve().parent
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    from _MSWX.mswx_site_extraction import MSWXSiteExtraction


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
        """Execute site extraction for MSWX if CSV file does not exist or force_refresh=True."""
        dfs: Dict[str, pl.DataFrame] = {}

        # MSWX Site Extraction
        if self._needs_extraction(self.mswx_csv, force_refresh):
            print("\n" + "=" * 70)
            print("💧 EXTRACTING MSWX SITE DATA...")
            print("=" * 70)
            extractor = MSWXSiteExtraction(
                output_csv=self.mswx_csv,
                start_date=self.start_date,
                end_date=self.end_date,
            )
            dfs["mswx"] = extractor.extract_site_values()
        else:
            print(f"[✓] Found existing MSWX raw site dataset covering up to {self.end_date}: {self.mswx_csv.name}")
            dfs["mswx"] = pl.read_csv(self.mswx_csv)

        return dfs

    def merge_all(self, force_refresh_extractions: bool = False) -> pl.DataFrame:
        """Merge MSWX and Topography into reanalysis_merge.csv."""
        print("=" * 75)
        print("🔗 STARTING REANALYSIS & TOPOGRAPHY MASTER MERGE (S2S TAVG)")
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

        reanalysis_df = _prep_df(dfs["mswx"])
        print(f"[✓] MSWX site records: {len(reanalysis_df)}")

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
