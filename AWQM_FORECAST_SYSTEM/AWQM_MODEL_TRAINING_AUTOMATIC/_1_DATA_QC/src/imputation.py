"""
Intelligent Missing Data (NA) Imputation Module.
Uses time-based interpolation for short gaps, bounded forward/backward filling,
and generates imputation reports.
"""

import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config.rules import MAX_INTERPOLATION_GAP


class SmartImputer:
    """Imputes missing values using time-aware interpolation with gap limits."""

    def __init__(self, max_gap: int = MAX_INTERPOLATION_GAP):
        self.max_gap = max_gap

    def impute(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """
        Executes time-based linear interpolation for gaps <= max_gap,
        followed by bounded forward/backward fill for remaining small gaps.
        """
        df = df.copy()
        impute_report = {}
        numeric_cols = [c for c in df.columns if c != "Time"]

        # Ensure index is DatetimeIndex for time-aware interpolation
        has_time = "Time" in df.columns
        if has_time:
            time_series = pd.to_datetime(df["Time"])
            df["Time"] = time_series
            df = df.set_index("Time")

        for col in numeric_cols:
            initial_nans = df[col].isna().sum()
            if initial_nans == 0:
                continue

            # 1. Time-based linear interpolation with gap limit (max consecutive missing days)
            df[col] = df[col].interpolate(method="time", limit=self.max_gap, limit_direction="both")

            # 2. Bounded forward fill & backward fill (limit 1 day for edge boundaries)
            df[col] = df[col].ffill(limit=1).bfill(limit=1)

            final_nans = df[col].isna().sum()
            imputed_count = initial_nans - final_nans
            impute_report[col] = {
                "initial_nans": int(initial_nans),
                "imputed": int(imputed_count),
                "remaining_nans": int(final_nans),
            }

        if has_time:
            df = df.reset_index()
            df["Time"] = df["Time"].dt.strftime("%Y-%m-%d")
        return df, impute_report
