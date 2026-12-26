"""
Time-Series Statistical Anomaly Detection Module.
Provides Hampel Filter (Rolling Median + MAD) and Step Jump / Rate-of-Change Detection.
"""

import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config.rules import RATE_OF_CHANGE_THRESHOLDS, HAMPEL_WINDOW_SIZE, HAMPEL_N_SIGMA


class TimeSeriesAnomalyDetector:
    """Detects statistical spikes, step jumps, and contextual outliers in time-series data."""

    def __init__(
        self,
        hampel_window: int = HAMPEL_WINDOW_SIZE,
        hampel_n_sigma: float = HAMPEL_N_SIGMA,
    ):
        self.hampel_window = hampel_window
        self.hampel_n_sigma = hampel_n_sigma

    def detect_step_jumps(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """
        Detects unrealistic step jumps between consecutive hours.
        Replaces anomalous jump values with NaN.
        """
        df = df.copy()
        jump_report = {}

        for col, max_jump in RATE_OF_CHANGE_THRESHOLDS.items():
            if col in df.columns:
                diff = df[col].diff().abs()
                jump_mask = diff > max_jump
                jump_count = int(jump_mask.sum())

                if jump_count > 0:
                    jump_report[col] = jump_count
                    df.loc[jump_mask, col] = np.nan

        return df, jump_report

    def detect_hampel_outliers(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """
        Applies Hampel Filter (Rolling Median & MAD) to detect statistical spikes.
        Replaces detected spikes with NaN.
        """
        df = df.copy()
        hampel_report = {}
        numeric_cols = [c for c in df.columns if c != "Time"]

        k = 1.4826  # Scale factor for Gaussian distribution

        for col in numeric_cols:
            series = df[col]
            if series.dropna().empty:
                continue

            rolling_median = series.rolling(window=self.hampel_window, center=True, min_periods=3).median()
            rolling_mad = k * (series - rolling_median).abs().rolling(window=self.hampel_window, center=True, min_periods=3).median()

            # Threshold = n_sigma * MAD
            threshold = self.hampel_n_sigma * rolling_mad
            diff = (series - rolling_median).abs()

            outlier_mask = (diff > threshold) & (rolling_mad > 0) & series.notna()
            outlier_count = int(outlier_mask.sum())

            if outlier_count > 0:
                hampel_report[col] = outlier_count
                df.loc[outlier_mask, col] = np.nan

        return df, hampel_report
