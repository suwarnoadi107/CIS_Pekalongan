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
        Clean schema, standardize column headers, format timestamp index,
        remove duplicate timestamps, and ensure time-sorted order.
        """
        df = df.copy()

        # 1. Rename columns to fix typos
        df = df.rename(columns=COLUMN_RENAMES)

        # 2. Drop redundant / index columns if present
        to_drop = [c for c in COLUMNS_TO_DROP if c in df.columns]
        if to_drop:
            df = df.drop(columns=to_drop)

        # 3. Ensure 'Time' column exists and parse as datetime
        if "Time" not in df.columns:
            raise KeyError(f"File {filename} does not contain required 'Time' column.")

        df["Time"] = pd.to_datetime(df["Time"], errors="coerce")

        # Drop rows with invalid datetime
        df = df.dropna(subset=["Time"])

        # Sort by Time
        df = df.sort_values("Time")

        # 4. Handle duplicates in time: keep first, log count
        dup_count = df.duplicated(subset=["Time"]).sum()
        if dup_count > 0:
            df = df.drop_duplicates(subset=["Time"], keep="first")

        # 5. Convert numeric columns to float64
        numeric_cols = [c for c in df.columns if c != "Time"]
        for c in numeric_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        return df.reset_index(drop=True)

    @staticmethod
    def enforce_hourly_grid(df: pd.DataFrame) -> pd.DataFrame:
        """
        Ensures a complete 1-hour interval frequency time series.
        Missing timestamp slots are reindexed as NaN rows.
        """
        df = df.copy()
        if df.empty or "Time" not in df.columns:
            return df

        min_time = df["Time"].min()
        max_time = df["Time"].max()

        full_grid = pd.date_range(start=min_time, end=max_time, freq="1h", name="Time")
        df = df.set_index("Time").reindex(full_grid).reset_index()

        return df
