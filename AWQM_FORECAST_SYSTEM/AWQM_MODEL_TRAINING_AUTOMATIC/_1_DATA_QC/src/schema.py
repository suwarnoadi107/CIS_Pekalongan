"""
Schema Standardizer & Time-Grid Manager for AWS/AWQ Datasets.
"""

import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config.rules import COLUMN_RENAMES, COLUMNS_TO_DROP


class SchemaStandardizer:
    """Standardizes dataset column names, data types, timestamp indexing, and deduplication."""

    @staticmethod
    def standardize(df: pd.DataFrame, filename: str = "") -> pd.DataFrame:
        """
        Clean schema, standardize column headers, format daily timestamp index,
        replace invalid placeholder sentinels (-9999), remove duplicate timestamps,
        and ensure time-sorted order.
        """
        df = df.copy()

        # 1. Rename columns to fix typos and standardize headers
        df = df.rename(columns=COLUMN_RENAMES)

        # 2. Drop redundant / index columns if present
        unnamed_cols = [c for c in df.columns if str(c).startswith("Unnamed") or str(c).strip() == ""]
        to_drop = [c for c in COLUMNS_TO_DROP if c in df.columns] + unnamed_cols
        if to_drop:
            df = df.drop(columns=list(set(to_drop)), errors="ignore")

        # 3. Ensure 'Time' column exists and parse as daily datetime
        if "Time" not in df.columns:
            raise KeyError(f"File {filename} does not contain required 'Time' column.")

        # Replace sentinels like -9999 with NaN
        df = df.replace([-9999, -9999.0, "-9999", "-9999.0"], np.nan)

        df["Time"] = pd.to_datetime(df["Time"], errors="coerce").dt.floor("D")

        # Drop rows with invalid datetime
        df = df.dropna(subset=["Time"])

        # Sort by Time
        df = df.sort_values("Time")

        # 4. Handle duplicates in time: keep last, log count
        dup_count = df.duplicated(subset=["Time"]).sum()
        if dup_count > 0:
            df = df.drop_duplicates(subset=["Time"], keep="last")

        # 5. Convert numeric columns to float64
        numeric_cols = [c for c in df.columns if c != "Time"]
        for c in numeric_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        return df.reset_index(drop=True)

    @staticmethod
    def enforce_daily_grid(df: pd.DataFrame) -> pd.DataFrame:
        """
        Ensures a complete 1-day interval frequency time series.
        Missing daily timestamp slots are reindexed as NaN rows.
        """
        df = df.copy()
        if df.empty or "Time" not in df.columns:
            return df

        df["Time"] = pd.to_datetime(df["Time"]).dt.floor("D")
        min_time = df["Time"].min()
        max_time = df["Time"].max()

        full_grid = pd.date_range(start=min_time, end=max_time, freq="1D", name="Time")
        df = df.set_index("Time").reindex(full_grid).reset_index()

        # Format Time as YYYY-MM-DD
        df["Time"] = df["Time"].dt.strftime("%Y-%m-%d")
        return df

    # Backward compatibility alias
    enforce_hourly_grid = enforce_daily_grid
