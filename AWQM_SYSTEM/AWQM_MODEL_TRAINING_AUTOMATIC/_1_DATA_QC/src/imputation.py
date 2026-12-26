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

        # Ensure index is Time for time-aware interpolation
        if "Time" in df.columns:
            df = df.set_index("Time")

        for col in numeric_cols:
            initial_nans = df[col].isna().sum()
            if initial_nans == 0:
                continue

            # 1. Time-based linear interpolation with gap limit
            df[col] = df[col].interpolate(method="time", limit=self.max_gap, limit_direction="both")

            # 2. Bounded forward fill & backward fill (limit 2 hours for edge cases)
            df[col] = df[col].ffill(limit=2).bfill(limit=2)

            final_nans = df[col].isna().sum()
            imputed_count = initial_nans - final_nans
            impute_report[col] = {
                "initial_nans": int(initial_nans),
                "imputed": int(imputed_count),
                "remaining_nans": int(final_nans),
            }

        df = df.reset_index()
        return df, impute_report
