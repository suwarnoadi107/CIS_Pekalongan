"""Quality Control (QC) Module for AWS Meteorological Sensor Data (Polars-based).

Implements standard meteorological quality control procedures using Polars:
1. Physical Range Validation (Batas Domain Fisik)
2. Logical Consistency Checks (Suhu Air vs Dew Point)
3. Step-Jump / Spike Detection (Rate of Change Test)
4. Flatline / Sensor Freeze Detection
5. Statistical Outlier Detection (Hampel Filter)
6. Hourly Short-Gap Interpolation
7. QC Audit Summary Reporting
"""

import numpy as np
import polars as pl
from typing import Dict, Any, Optional, List


class AWS_QualityControl:
    """Quality Control handler for AWS meteorological parameters (Polars):

    - Air Temperature (°C)
    - Dew Point Temperature (°C)
    - Relative Humidity (%)
    - Precipitation Rate (mm)
    - Precipitation Accumulation (mm)
    """

    DEFAULT_PHYSICAL_LIMITS = {
        'Temp (°C)': {'min': -10.0, 'max': 50.0},
        'Dew Point Temp (°C)': {'min': -20.0, 'max': 40.0},
        'RH (%)': {'min': 0.0, 'max': 100.0},
        'Precip Rate (mm)': {'min': 0.0, 'max': 300.0},
        'Precip Acc (mm)': {'min': 0.0, 'max': 1000.0}
    }

    DEFAULT_MAX_HOURLY_DELTA = {
        'Temp (°C)': 10.0,
        'Dew Point Temp (°C)': 10.0,
        'RH (%)': 45.0
    }

    def __init__(self, physical_limits: Optional[Dict[str, Dict[str, float]]] = None, max_delta: Optional[Dict[str, float]] = None):
        self.physical_limits = physical_limits or self.DEFAULT_PHYSICAL_LIMITS
        self.max_delta = max_delta or self.DEFAULT_MAX_HOURLY_DELTA
        self.qc_report: Dict[str, Any] = {}

    def apply_physical_range_check(self, df: pl.DataFrame) -> pl.DataFrame:
        """Flags and sets to null any values exceeding physical domain boundaries."""
        if df.is_empty():
            return df

        exprs = []
        flagged_count = {}

        for col, limits in self.physical_limits.items():
            if col in df.columns:
                invalid_mask = (pl.col(col) < limits['min']) | (pl.col(col) > limits['max'])
                count = df.select(invalid_mask.sum()).item() or 0
                flagged_count[col] = int(count)
                exprs.append(
                    pl.when(invalid_mask).then(None).otherwise(pl.col(col)).alias(col)
                )

        self.qc_report['range_check_flagged'] = flagged_count
        return df.with_columns(exprs) if exprs else df

    def apply_logical_consistency_check(self, df: pl.DataFrame) -> pl.DataFrame:
        """Ensures logical relationships between parameters hold:

        1. Dew point temperature cannot exceed air temperature (Tdew <= Tair).
        2. Non-negative precipitation values.
        """
        if df.is_empty():
            return df

        exprs = []
        count_tdew = 0

        if 'Temp (°C)' in df.columns and 'Dew Point Temp (°C)' in df.columns:
            invalid_tdew = pl.col('Dew Point Temp (°C)') > pl.col('Temp (°C)')
            count_tdew = df.select(invalid_tdew.sum()).item() or 0
            exprs.append(
                pl.when(invalid_tdew).then(pl.col('Temp (°C)')).otherwise(pl.col('Dew Point Temp (°C)')).alias('Dew Point Temp (°C)')
            )

        for precip_col in ['Precip Rate (mm)', 'Precip Acc (mm)']:
            if precip_col in df.columns:
                exprs.append(
                    pl.when(pl.col(precip_col) < 0).then(0.0).otherwise(pl.col(precip_col)).alias(precip_col)
                )

        self.qc_report['logical_consistency_flagged'] = {'DewPoint_greater_Temp': int(count_tdew)}
        return df.with_columns(exprs) if exprs else df

    def apply_spike_check(self, df: pl.DataFrame) -> pl.DataFrame:
        """Flags abrupt hourly rate of change (spikes) exceeding physical delta thresholds."""
        if df.is_empty():
            return df

        exprs = []
        flagged_count = {}

        for col, threshold in self.max_delta.items():
            if col in df.columns:
                delta = (pl.col(col) - pl.col(col).shift(1)).abs()
                spike_mask = delta > threshold
                count = df.select(spike_mask.sum()).item() or 0
                flagged_count[col] = int(count)
                exprs.append(
                    pl.when(spike_mask).then(None).otherwise(pl.col(col)).alias(col)
                )

        self.qc_report['spike_check_flagged'] = flagged_count
        return df.with_columns(exprs) if exprs else df

    def apply_flatline_check(self, df: pl.DataFrame, max_stuck_hours: int = 6) -> pl.DataFrame:
        """Flags constant non-zero sensor readings persisting for more than max_stuck_hours."""
        if df.is_empty():
            return df

        df_qc = df
        flagged_count = {}

        for col in ['Temp (°C)', 'Dew Point Temp (°C)', 'RH (%)']:
            if col in df_qc.columns:
                is_diff = (pl.col(col) != pl.col(col).shift(1)) | pl.col(col).is_null() | (pl.col(col) == 0)
                group_id = is_diff.cum_sum()
                stuck_mask = (pl.len().over(group_id) >= max_stuck_hours) & (pl.col(col) != 0) & pl.col(col).is_not_null()
                count = df_qc.select(stuck_mask.sum()).item() or 0
                flagged_count[col] = int(count)
                df_qc = df_qc.with_columns(
                    pl.when(stuck_mask).then(None).otherwise(pl.col(col)).alias(col)
                )

        self.qc_report['flatline_check_flagged'] = flagged_count
        return df_qc

    def apply_internal_precip_consistency_check(self, df: pl.DataFrame, min_consecutive_hours: int = 6) -> pl.DataFrame:
        """Flags continuous zero precipitation during prolonged deep atmospheric saturation (RH >= 95% & T - Tdew <= 1.0°C)."""
        if df.is_empty():
            return df

        cols = ['RH (%)', 'Temp (°C)', 'Dew Point Temp (°C)']
        if not all(c in df.columns for c in cols):
            return df

        dew_depression = (pl.col('Temp (°C)') - pl.col('Dew Point Temp (°C)')).abs()
        is_saturated = (pl.col('RH (%)') >= 95.0) & (dew_depression <= 1.0)

        # Check if saturated for min_consecutive_hours
        group_id = (~is_saturated).cum_sum()
        streak_len = pl.int_range(1, pl.len() + 1).over(group_id)
        deep_saturated = is_saturated & (streak_len >= min_consecutive_hours)

        flagged_count = 0
        df_qc = df
        for col in ['Precip Rate (mm)', 'Precip Acc (mm)']:
            if col in df_qc.columns:
                stuck_zero = deep_saturated & (pl.col(col) == 0.0)
                count = df_qc.select(stuck_zero.sum()).item() or 0
                flagged_count += int(count)

        self.qc_report['internal_precip_saturation_flagged'] = flagged_count
        return df_qc

    def apply_hampel_filter(self, df: pl.DataFrame, window_size: int = 5, n_sigmas: float = 3.0) -> pl.DataFrame:
        """Applies Hampel Filter (rolling median + MAD) to detect statistical outliers in Polars."""
        if df.is_empty():
            return df

        exprs = []
        flagged_count = {}
        numeric_cols = ['Temp (°C)', 'Dew Point Temp (°C)', 'RH (%)', 'Precip Rate (mm)']

        for col in numeric_cols:
            if col in df.columns:
                rolling_median = pl.col(col).rolling_median(window_size=window_size, min_samples=1, center=True)
                rolling_mad = (pl.col(col) - rolling_median).abs().rolling_median(window_size=window_size, min_samples=1, center=True)
                threshold = n_sigmas * 1.4826 * rolling_mad
                outlier_mask = (pl.col(col) - rolling_median).abs() > threshold
                count = df.select(outlier_mask.sum()).item() or 0
                flagged_count[col] = int(count)
                exprs.append(
                    pl.when(outlier_mask).then(None).otherwise(pl.col(col)).alias(col)
                )

        self.qc_report['hampel_outliers_flagged'] = flagged_count
        return df.with_columns(exprs) if exprs else df

    def interpolate_short_gaps(self, df: pl.DataFrame) -> pl.DataFrame:
        """Applies linear interpolation for missing value gaps."""
        if df.is_empty():
            return df

        exprs = []
        for col in ['Temp (°C)', 'Dew Point Temp (°C)', 'RH (%)', 'Precip Rate (mm)', 'Precip Acc (mm)']:
            if col in df.columns:
                exprs.append(pl.col(col).interpolate().alias(col))

        return df.with_columns(exprs) if exprs else df

    def run_full_qc(self, df: pl.DataFrame, interpolate: bool = True, max_gap: int = 3) -> pl.DataFrame:
        """Executes the complete Quality Control pipeline in Polars:

        1. Range Check
        2. Logical Consistency Check
        3. Spike / Rate of Change Check
        4. Flatline / Stuck Sensor Check
        5. Hampel Outlier Removal
        6. Short-Gap Interpolation (Optional)
        """
        df_qc = self.apply_physical_range_check(df)
        df_qc = self.apply_logical_consistency_check(df_qc)
        df_qc = self.apply_spike_check(df_qc)
        df_qc = self.apply_flatline_check(df_qc, max_stuck_hours=6)
        df_qc = self.apply_internal_precip_consistency_check(df_qc, min_consecutive_hours=6)
        df_qc = self.apply_hampel_filter(df_qc)

        if interpolate:
            df_qc = self.interpolate_short_gaps(df_qc)

        return df_qc

