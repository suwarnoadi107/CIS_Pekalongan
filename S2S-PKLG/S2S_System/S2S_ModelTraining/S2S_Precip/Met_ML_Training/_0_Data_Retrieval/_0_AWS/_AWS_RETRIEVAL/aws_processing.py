"""AWS Data Preprocessing and Quality Control Pipeline (Polars-based).

This module processes raw observation CSVs collected from AWS stations using Polars,
performs string cleaning, unit conversions, Quality Control (QC), and aggregates into a
single daily summary dataset saved directly to the DAILY directory.

Input Variables (RAW):
- Hour, Temp (°F), Dew Point Temp (°F), RH (%), Precip Rate (in), Precip Acc (in), Date

Output Variables (DAILY):
- Date, temp_c, temp_c_max, temp_c_min, dew_point_temp_c, rh_percent, precip_rate_mm, precip_acc_mm, wind_dir_deg, wind_speed_ms
"""

import os
import re
import glob
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
import numpy as np
import polars as pl

CARDINAL_TO_DEG = {
    'N': 0.0, 'NNE': 22.5, 'NE': 45.0, 'ENE': 67.5,
    'E': 90.0, 'ESE': 112.5, 'SE': 135.0, 'SSE': 157.5,
    'S': 180.0, 'SSW': 202.5, 'SW': 225.0, 'WSW': 247.5,
    'W': 270.0, 'WNW': 292.5, 'NW': 315.0, 'NNW': 337.5,
    'NORTH': 0.0, 'SOUTH': 180.0, 'EAST': 90.0, 'WEST': 270.0,
    'UTARA': 0.0, 'SELATAN': 180.0, 'TIMUR': 90.0, 'BARAT': 270.0
}


def parse_wind_dir_deg(val: Any) -> Optional[float]:
    """Convert cardinal direction text or degree string to float azimuth (0-360 deg)."""
    if val is None:
        return None
    s = str(val).strip().upper()
    if not s or s in ("CALM", "VAR", "VARIABLE", "NONE", "NAN", "NULL"):
        return None
    if s in CARDINAL_TO_DEG:
        return CARDINAL_TO_DEG[s]
    m = re.search(r"[-+]?\d*\.?\d+", s)
    if m:
        try:
            return float(m.group(0)) % 360.0
        except ValueError:
            return None
    return None

try:
    from .aws_qc import AWS_QualityControl
except ImportError:
    from aws_qc import AWS_QualityControl


# Resolve retrieval config paths if available
try:
    from ...config import AWS_RAW_DIR, AWS_DAILY_DIR
except (ImportError, ValueError):
    try:
        current_dir = Path(__file__).resolve().parent
        config_path = current_dir.parent.parent / "config.py"
        if config_path.exists():
            import importlib.util
            spec = importlib.util.spec_from_file_location("config", str(config_path))
            cfg = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cfg)
            AWS_RAW_DIR = cfg.AWS_RAW_DIR
            AWS_DAILY_DIR = cfg.AWS_DAILY_DIR
        else:
            AWS_RAW_DIR = current_dir.parent.parent.parent / "_DATASET_NEW" / "_DATA_AWS" / "RAW"
            AWS_DAILY_DIR = current_dir.parent.parent.parent / "_DATASET_NEW" / "_DATA_AWS" / "DAILY"
    except Exception:
        AWS_RAW_DIR = Path("./_DATASET_NEW/_DATA_AWS/RAW")
        AWS_DAILY_DIR = Path("./_DATASET_NEW/_DATA_AWS/DAILY")



class AWS_Preprocess:
    """Preprocessing and Quality Control pipeline for AWS meteorological observation datasets (Polars).

    Generates and saves ONLY the daily aggregated dataset to the DAILY directory.
    """

    def __init__(
        self,
        aws_name: str,
        aws_path: Optional[Union[str, Path]] = None,
        raw_path: Optional[Union[str, Path]] = None,
        daily_path: Optional[Union[str, Path]] = None,
        enable_qc: bool = True
    ):
        """Initialize AWS_Preprocess pipeline.

        Parameters:
            aws_name (str): Station identifier name (e.g. 'IPEKAL5').
            aws_path (str or Path, optional): Deprecated base directory fallback.
            raw_path (str or Path, optional): Directory where raw CSV files are stored. Defaults to AWS_RAW_DIR.
            daily_path (str or Path, optional): Directory where daily summary CSV files should be saved. Defaults to AWS_DAILY_DIR.
            enable_qc (bool): Whether to apply full meteorological Quality Control. Defaults to True.
        """
        self.aws_name = str(aws_name).strip()
        self.enable_qc = enable_qc
        self.qc_handler = AWS_QualityControl()
        self.df_hourly = pl.DataFrame()
        self.df_daily = pl.DataFrame()

        # Path resolution
        base_raw = raw_path or aws_path or AWS_RAW_DIR
        self.raw_path = Path(base_raw)
        self.daily_path = Path(daily_path or aws_path or AWS_DAILY_DIR)

        # Target station raw directory: <raw_path>/<aws_name>/
        if self.raw_path.name == self.aws_name:
            self.aws_station_path = self.raw_path
        else:
            self.aws_station_path = self.raw_path / self.aws_name

        os.makedirs(self.daily_path, exist_ok=True)

    @staticmethod
    def _clean_expr(col_name: str) -> pl.Expr:
        """Helper to extract float numbers from raw text columns containing units or formatting."""
        return pl.col(col_name).cast(pl.String).str.extract(r'([-\d\.]+)', 1).cast(pl.Float64, strict=False)

    def parse_datetime(self, df: pl.DataFrame) -> pl.Series:
        """Parse 'Date' and 'Hour' columns into a unified Polars Datetime Series."""
        if 'Tanggal' in df.columns and df['Tanggal'].dtype == pl.Datetime:
            return df['Tanggal']

        if 'Date' not in df.columns:
            raise KeyError("DataFrame is missing required 'Date' column.")

        if 'Hour' in df.columns:
            dt_str = pl.concat_str([pl.col('Date').cast(pl.String), pl.lit(' '), pl.col('Hour').cast(pl.String).str.strip_chars()])
            
            # Try 12h format (e.g. '2026-05-01 12:04 AM')
            t1 = dt_str.str.to_datetime(format='%Y-%m-%d %I:%M %p', strict=False)
            # Try 24h format (e.g. '2026-05-01 12:04' or '2026-05-01 12:04:00')
            t2 = dt_str.str.to_datetime(format='%Y-%m-%d %H:%M:%S', strict=False)
            t3 = dt_str.str.to_datetime(format='%Y-%m-%d %H:%M', strict=False)

            parsed = pl.coalesce([t1, t2, t3])
            return df.select(parsed.alias('Tanggal'))['Tanggal']

        # Fallback date only
        return df.select(pl.col('Date').cast(pl.String).str.to_datetime(strict=False).alias('Tanggal'))['Tanggal']

    def preprocessing_data(self, path_data: Union[str, Path]) -> pl.DataFrame:
        """Preprocess a single raw AWS observation CSV file in-memory using Polars.

        Parameters:
            path_data (str or Path): Path to raw CSV file.

        Returns:
            pl.DataFrame: Processed & QC-cleaned hourly DataFrame.
        """
        path_data = Path(path_data)
        if not path_data.exists():
            print(f"[ERROR] File not found: {path_data}")
            return pl.DataFrame()

        try:
            data = pl.read_csv(path_data, infer_schema_length=10000, ignore_errors=True)
        except Exception:
            return pl.DataFrame()

        if data.is_empty():
            return pl.DataFrame()

        # Parse datetime
        tanggal_series = self.parse_datetime(data)
        data = data.with_columns(tanggal_series.alias('Tanggal'))
        data = data.filter(pl.col('Tanggal').is_not_null()).sort('Tanggal')

        if data.is_empty():
            return pl.DataFrame()

        # Clean string numeric columns and apply unit conversions
        exprs = []
        if 'Temp (°F)' in data.columns:
            exprs.append(((self._clean_expr('Temp (°F)') - 32.0) * 5.0 / 9.0).alias('Temp (°C)'))
        if 'Dew Point Temp (°F)' in data.columns:
            exprs.append(((self._clean_expr('Dew Point Temp (°F)') - 32.0) * 5.0 / 9.0).alias('Dew Point Temp (°C)'))
        if 'RH (%)' in data.columns:
            exprs.append(self._clean_expr('RH (%)').alias('RH (%)'))
        if 'Precip Rate (in)' in data.columns:
            exprs.append((self._clean_expr('Precip Rate (in)') * 25.4).alias('Precip Rate (mm)'))
        if 'Precip Acc (in)' in data.columns:
            exprs.append((self._clean_expr('Precip Acc (in)') * 25.4).alias('Precip Acc (mm)'))
        if 'Wind Speed (mph)' in data.columns:
            exprs.append((self._clean_expr('Wind Speed (mph)') * 0.44704).alias('Wind Speed (m/s)'))

        if exprs:
            data = data.with_columns(exprs)

        if 'Wind' in data.columns:
            w_dirs = [parse_wind_dir_deg(v) for v in data['Wind'].to_list()]
            data = data.with_columns(pl.Series('Wind Dir (°)', w_dirs, dtype=pl.Float64))

        desired_cols = ['Tanggal', 'Temp (°C)', 'Dew Point Temp (°C)', 'RH (%)', 'Precip Rate (mm)', 'Precip Acc (mm)', 'Wind Dir (°)', 'Wind Speed (m/s)']
        available_cols = [c for c in desired_cols if c in data.columns]
        data = data.select(available_cols)

        # Execute Quality Control if enabled
        if self.enable_qc:
            data = self.qc_handler.run_full_qc(data, interpolate=True, max_gap=3)

        return data

    def hourly_to_daily(self, df_hourly: pl.DataFrame, min_valid_hours: int = 19) -> pl.DataFrame:
        """Aggregate cleaned hourly observation data to daily summaries with completeness check in Polars.

        Requires at least min_valid_hours (default 19 of 24 hours, i.e. 80%) valid readings per day.

        Parameters:
            df_hourly (pl.DataFrame): Cleaned hourly observation DataFrame.
            min_valid_hours (int): Minimum required valid hourly readings per day.

        Returns:
            pl.DataFrame: Aggregated daily summary DataFrame.
        """
        if df_hourly.is_empty() or 'Tanggal' not in df_hourly.columns:
            return pl.DataFrame()

        df = df_hourly.with_columns(pl.col('Tanggal').dt.date().alias('Date'))

        agg_exprs = []
        if 'Temp (°C)' in df.columns:
            agg_exprs.extend([
                pl.when(pl.col('Temp (°C)').is_not_null().sum() >= min_valid_hours)
                  .then(pl.col('Temp (°C)').mean())
                  .otherwise(None)
                  .alias('temp_c'),
                pl.when(pl.col('Temp (°C)').is_not_null().sum() >= min_valid_hours)
                  .then(pl.col('Temp (°C)').max())
                  .otherwise(None)
                  .alias('temp_c_max'),
                pl.when(pl.col('Temp (°C)').is_not_null().sum() >= min_valid_hours)
                  .then(pl.col('Temp (°C)').min())
                  .otherwise(None)
                  .alias('temp_c_min')
            ])

        if 'Dew Point Temp (°C)' in df.columns:
            agg_exprs.append(
                pl.when(pl.col('Dew Point Temp (°C)').is_not_null().sum() >= min_valid_hours)
                  .then(pl.col('Dew Point Temp (°C)').mean())
                  .otherwise(None)
                  .alias('dew_point_temp_c')
            )

        if 'RH (%)' in df.columns:
            agg_exprs.append(
                pl.when(pl.col('RH (%)').is_not_null().sum() >= min_valid_hours)
                  .then(pl.col('RH (%)').mean())
                  .otherwise(None)
                  .alias('rh_percent')
            )

        if 'Precip Rate (mm)' in df.columns:
            agg_exprs.append(
                pl.when(pl.col('Precip Rate (mm)').is_not_null().sum() >= min_valid_hours)
                  .then(pl.col('Precip Rate (mm)').sum())
                  .otherwise(None)
                  .alias('precip_rate_mm')
            )

        if 'Precip Acc (mm)' in df.columns:
            agg_exprs.append(
                pl.col('Precip Acc (mm)').max().alias('precip_acc_mm')
            )

        if 'Wind Dir (°)' in df.columns:
            # Vector circular averaging for daily wind direction
            rad = pl.col('Wind Dir (°)') * (np.pi / 180.0)
            agg_exprs.append(
                pl.when(pl.col('Wind Dir (°)').is_not_null().sum() >= min_valid_hours)
                  .then(
                      (pl.arctan2(
                          rad.sin().mean(),
                          rad.cos().mean()
                      ) * (180.0 / np.pi) + 360.0) % 360.0
                  )
                  .otherwise(None)
                  .alias('wind_dir_deg')
            )

        if 'Wind Speed (m/s)' in df.columns:
            agg_exprs.append(
                pl.when(pl.col('Wind Speed (m/s)').is_not_null().sum() >= min_valid_hours)
                  .then(pl.col('Wind Speed (m/s)').mean())
                  .otherwise(None)
                  .alias('wind_speed_ms')
            )

        df_daily_out = df.group_by('Date', maintain_order=True).agg(agg_exprs).sort('Date')
        return df_daily_out

    def merge_and_process_all(self) -> pl.DataFrame:
        """Find all raw daily CSV files under station directory, runs preprocessing & QC,
        aggregates into daily summaries, and saves the final daily dataset to DAILY/<aws_name>.csv.

        Returns:
            pl.DataFrame: Merged daily summary DataFrame.
        """
        search_path = str(self.aws_station_path / "*.csv")
        files = glob.glob(search_path)

        # Exclude summary file if already exists
        files = [f for f in files if not f.endswith(f"{self.aws_name}.csv") and not f.endswith("_hourly_clean.csv")]

        if not files:
            print(f"[WARN] No raw CSV files found in {self.aws_station_path}")
            return pl.DataFrame()

        print(f"[+] Processing {len(files)} raw daily CSV file(s) for station '{self.aws_name}'...")

        processed_dfs = []
        for file_path in sorted(files):
            df_proc = self.preprocessing_data(file_path)
            if not df_proc.is_empty():
                processed_dfs.append(df_proc)

        if not processed_dfs:
            print(f"[WARN] No valid data extracted after preprocessing for '{self.aws_name}'")
            return pl.DataFrame()

        # Combine all hourly records in-memory for daily aggregation
        self.df_hourly = pl.concat(processed_dfs, how="diagonal_relaxed").unique(subset=['Tanggal']).sort('Tanggal')

        # Generate daily summary dataset
        self.df_daily = self.hourly_to_daily(self.df_hourly)

        # Save ONLY the daily merged dataset to DAILY directory
        daily_out_path = self.daily_path / f"{self.aws_name}.csv"
        self.df_daily.write_csv(daily_out_path)
        print(f"[✓] Successfully saved daily dataset ({self.df_daily.height} rows) to: {daily_out_path}")

        return self.df_daily