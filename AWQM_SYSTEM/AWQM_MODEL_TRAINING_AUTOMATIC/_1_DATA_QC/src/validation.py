"""
Physical & Domain Rule Validation Module for AWS and AWQ data.
Handles out-of-bounds removal, logical cross-variable checks, night-solar zeroing, and stuck sensor detection.
"""

import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config.rules import (
    AWS_PHYSICAL_BOUNDS,
    AWQ_PHYSICAL_BOUNDS,
    ZERO_ALLOWED_FLATLINE,
    FLATLINE_WINDOW_HOURS,
)


class DataValidator:
    """Validates environmental sensor data against physical boundaries and domain-specific rules."""

    def __init__(self, dataset_type: str = "AWS"):
        """
        :param dataset_type: 'AWS' or 'AWQ'
        """
        self.dataset_type = dataset_type.upper()
        self.bounds = AWS_PHYSICAL_BOUNDS if self.dataset_type == "AWS" else AWQ_PHYSICAL_BOUNDS

    def validate_bounds(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """
        Replaces values outside physical limits with NaN.
        Returns cleaned DataFrame and anomaly counts dictionary.
        """
        df = df.copy()
        anomaly_report = {}

        for col, (min_val, max_val) in self.bounds.items():
            if col in df.columns:
                out_of_bounds_mask = (df[col] < min_val) | (df[col] > max_val)
                invalid_count = int(out_of_bounds_mask.sum())
                if invalid_count > 0:
                    anomaly_report[col] = invalid_count
                    df.loc[out_of_bounds_mask, col] = np.nan

        return df, anomaly_report

    def validate_logical_rules(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """
        Applies domain-specific logical relationship rules across multiple variables.
        """
        df = df.copy()
        rule_anomalies = {}

        if self.dataset_type == "AWS":
            # Rule 1: Night-time Solar Radiation Zeroing
            if "Radiasi Matahari (W/m2)" in df.columns and "Time" in df.columns:
                night_mask = (df["Time"].dt.hour < 6) | (df["Time"].dt.hour >= 18)
                rad = df["Radiasi Matahari (W/m2)"]

                # Small night noise <= 50 W/m2 -> zero out
                small_noise_mask = night_mask & (rad > 0) & (rad <= 50)
                df.loc[small_noise_mask, "Radiasi Matahari (W/m2)"] = 0.0

                # Unrealistic high night solar radiation > 50 W/m2 -> set to NaN
                high_night_mask = night_mask & (rad > 50)
                high_count = int(high_night_mask.sum())
                if high_count > 0:
                    rule_anomalies["Night Solar Radiation > 50 W/m2"] = high_count
                    df.loc[high_night_mask, "Radiasi Matahari (W/m2)"] = np.nan

            # Rule 2: Dew Point Temperature <= Air Temperature + 0.5
            if "Suhu Titik Embun (C)" in df.columns and "Suhu Udara (C)" in df.columns:
                invalid_dew = df["Suhu Titik Embun (C)"] > (df["Suhu Udara (C)"] + 0.5)
                dew_count = int(invalid_dew.sum())
                if dew_count > 0:
                    rule_anomalies["Dew Point > Air Temp"] = dew_count
                    df.loc[invalid_dew, "Suhu Titik Embun (C)"] = np.nan

            # Rule 3: Temp Min <= Temp Avg <= Temp Max
            if (
                "Suhu Udara Minimum (C)" in df.columns
                and "Suhu Udara Maksimum (C)" in df.columns
            ):
                invalid_temp_range = df["Suhu Udara Minimum (C)"] > df["Suhu Udara Maksimum (C)"]
                range_count = int(invalid_temp_range.sum())
                if range_count > 0:
                    rule_anomalies["Min Air Temp > Max Air Temp"] = range_count
                    df.loc[invalid_temp_range, ["Suhu Udara Minimum (C)", "Suhu Udara Maksimum (C)"]] = np.nan

        elif self.dataset_type == "AWQ":
            # Rule 1: BOD5 <= COD
            if "BOD5 (mg/L)" in df.columns and "COD (mg/L)" in df.columns:
                invalid_bod_cod = df["BOD5 (mg/L)"] > df["COD (mg/L)"]
                bod_count = int(invalid_bod_cod.sum())
                if bod_count > 0:
                    rule_anomalies["BOD5 > COD"] = bod_count
                    df.loc[invalid_bod_cod, "BOD5 (mg/L)"] = np.nan

        return df, rule_anomalies

    def detect_flatlines(
        self, df: pd.DataFrame, window_hours: int = FLATLINE_WINDOW_HOURS
    ) -> tuple[pd.DataFrame, dict]:
        """
        Detects stuck sensors (constant identical non-zero values for N consecutive hours).
        """
        df = df.copy()
        flatline_report = {}
        numeric_cols = [c for c in df.columns if c != "Time"]

        for col in numeric_cols:
            if col in ZERO_ALLOWED_FLATLINE:
                # Skip zero-allowed columns (e.g. rain, zero wind)
                continue

            # Calculate rolling standard deviation over window_hours
            rolling_std = df[col].rolling(window=window_hours, min_periods=window_hours).std()
            stuck_mask = (rolling_std == 0.0) & df[col].notna()

            # Expand stuck mask to cover full window
            expanded_stuck = stuck_mask.copy()
            for i in range(1, window_hours):
                expanded_stuck = expanded_stuck | stuck_mask.shift(-i, fill_value=False)

            stuck_count = int(expanded_stuck.sum())
            if stuck_count > 0:
                flatline_report[col] = stuck_count
                df.loc[expanded_stuck, col] = np.nan

        return df, flatline_report
