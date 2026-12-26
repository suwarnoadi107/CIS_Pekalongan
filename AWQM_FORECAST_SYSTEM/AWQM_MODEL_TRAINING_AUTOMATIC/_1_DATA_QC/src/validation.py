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
    FLATLINE_WINDOW_DAYS,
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
            # Rule 1: Non-negative Solar Radiation
            for rad_col in ["Radiasi Matahari (MJ/m2/day)", "Radiasi Matahari (W/m2)"]:
                if rad_col in df.columns:
                    neg_mask = df[rad_col] < 0
                    neg_count = int(neg_mask.sum())
                    if neg_count > 0:
                        rule_anomalies[f"Negative Solar Radiation ({rad_col})"] = neg_count
                        df.loc[neg_mask, rad_col] = 0.0

            # Rule 2: Dew Point Temperature <= Air Temperature + 0.5
            if "Suhu Titik Embun (C)" in df.columns and "Suhu Udara (C)" in df.columns:
                invalid_dew = df["Suhu Titik Embun (C)"] > (df["Suhu Udara (C)"] + 0.5)
                dew_count = int(invalid_dew.sum())
                if dew_count > 0:
                    rule_anomalies["Dew Point > Air Temp"] = dew_count
                    df.loc[invalid_dew, "Suhu Titik Embun (C)"] = np.nan

            # Rule 3: Temp Min <= Temp Max
            if (
                "Suhu Udara Minimum (C)" in df.columns
                and "Suhu Udara Maksimum (C)" in df.columns
            ):
                invalid_temp_range = df["Suhu Udara Minimum (C)"] > df["Suhu Udara Maksimum (C)"]
                range_count = int(invalid_temp_range.sum())
                if range_count > 0:
                    rule_anomalies["Min Air Temp > Max Air Temp"] = range_count
                    df.loc[invalid_temp_range, ["Suhu Udara Minimum (C)", "Suhu Udara Maksimum (C)"]] = np.nan

            # Rule 4: Humidity Min <= Humidity Max
            if (
                "Kelembapan Minimum (%)" in df.columns
                and "Kelembapan Maksimum (%)" in df.columns
            ):
                invalid_hum_range = df["Kelembapan Minimum (%)"] > df["Kelembapan Maksimum (%)"]
                hum_count = int(invalid_hum_range.sum())
                if hum_count > 0:
                    rule_anomalies["Min Humidity > Max Humidity"] = hum_count
                    df.loc[invalid_hum_range, ["Kelembapan Minimum (%)", "Kelembapan Maksimum (%)"]] = np.nan

            # Rule 5: Wind Min <= Wind Max
            if (
                "Kecepatan Angin Minimum (m/s)" in df.columns
                and "Kecepatan Angin Maksimum (m/s)" in df.columns
            ):
                invalid_wind_range = df["Kecepatan Angin Minimum (m/s)"] > df["Kecepatan Angin Maksimum (m/s)"]
                wind_count = int(invalid_wind_range.sum())
                if wind_count > 0:
                    rule_anomalies["Min Wind Speed > Max Wind Speed"] = wind_count
                    df.loc[invalid_wind_range, ["Kecepatan Angin Minimum (m/s)", "Kecepatan Angin Maksimum (m/s)"]] = np.nan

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
        self, df: pd.DataFrame, window_days: int = FLATLINE_WINDOW_DAYS
    ) -> tuple[pd.DataFrame, dict]:
        """
        Detects stuck sensors (constant identical non-zero values for N consecutive days).
        """
        df = df.copy()
        flatline_report = {}
        numeric_cols = [c for c in df.columns if c != "Time"]

        for col in numeric_cols:
            if col in ZERO_ALLOWED_FLATLINE:
                # Skip zero-allowed columns (e.g. rain, zero wind)
                continue

            # Calculate rolling standard deviation over window_days
            rolling_std = df[col].rolling(window=window_days, min_periods=window_days).std()
            stuck_mask = (rolling_std == 0.0) & df[col].notna()

            # Expand stuck mask to cover full window
            expanded_stuck = stuck_mask.copy()
            for i in range(1, window_days):
                expanded_stuck = expanded_stuck | stuck_mask.shift(-i, fill_value=False)

            stuck_count = int(expanded_stuck.sum())
            if stuck_count > 0:
                flatline_report[col] = stuck_count
                df.loc[expanded_stuck, col] = np.nan

        return df, flatline_report
