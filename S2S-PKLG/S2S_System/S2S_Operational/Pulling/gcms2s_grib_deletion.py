"""GRIB and temporary index file deletion utilities for data pulling.

This module provides the `DeleteFiles` class to purge temporary `.grib` and `.idx` files
as well as expired NetCDF datasets exceeding the specified retention period.
"""

import os
import shutil
from datetime import datetime, date, timedelta
from pathlib import Path
import polars as pl
try:
    from .config import *
except ImportError:
    from config import *

class DeleteFiles:
    """File deletion manager for raw download storage cleanup.

    Attributes:
        rawdir (str): Base raw directory path.
        time (datetime): Execution reference datetime.
        LATENCY (int): Data latency in days.
        RETENTION (int): Retention duration in days.
        day (int): Calculated cutoff day.
        month (int): Calculated cutoff month.
        year (int): Calculated cutoff year.
        base_dir3 (str): Directory path for temporary GRIB file cleanup.
        base_dir10 (str): Directory path for retention cutoff file cleanup.
    """
    def __init__(self, RAW_DIR, TIME, RETENTION=RETENTION_DAYS, LATENCY=LATENCY_PULLING_DAYS):
        """Initialize DeleteFiles raw data retention manager.

        Parameters:
            RAW_DIR (str): Base raw data directory path.
            TIME (str or datetime): Execution reference datetime.
            RETENTION (int, optional): Maximum retention period in days. Defaults to RETENTION_DAYS.
            LATENCY (int, optional): Data pulling latency offset in days. Defaults to LATENCY_PULLING_DAYS.
        """
        self.rawdir = RAW_DIR
        if isinstance(TIME, datetime):
            self.time = TIME
        elif isinstance(TIME, date):
            self.time = datetime.combine(TIME, datetime.min.time())
        else:
            try:
                self.time = datetime.strptime(str(TIME).strip(), "%Y%m%d")
            except ValueError:
                self.time = datetime.fromisoformat(str(TIME).strip())

        self.LATENCY = LATENCY
        self.RETENTION = RETENTION


        # DELETE GRIB H-3
        date_3 = self.time - timedelta(days=self.LATENCY)
        self.day = date_3.day; self.month = date_3.month; self.year = date_3.year
        self.base_dir3 = f'{self.rawdir}/{self.year}{self.month:02d}{self.day:02d}'

        # DELETE NC > RETENTION
        date_ret = self.time - timedelta(days=self.RETENTION)
        self.day = date_ret.day; self.month = date_ret.month; self.year = date_ret.year
        self.base_dir10 = f'{self.rawdir}/{self.year}{self.month:02d}{self.day:02d}'


    # Delete files by extension
    def delete_files(self):
        """Delete temporary `.grib`, `.idx`, and expired `.nc` files."""

        # Delete GRIB
        if os.path.exists(self.base_dir3):
            for f in os.listdir(self.base_dir3):
                if f.endswith(".grib"):
                    os.remove(os.path.join(self.base_dir3, f))

        # Delete GRIB.*.idx
        if os.path.exists(self.base_dir3):
            for f in os.listdir(self.base_dir3):
                if f.endswith(".idx"):
                    os.remove(os.path.join(self.base_dir3, f))

        # Delete NC
        if os.path.exists(self.base_dir10):
            for f in os.listdir(self.base_dir10):
                if f.endswith(".nc"):
                    os.remove(os.path.join(self.base_dir10, f))

    # Delete whole folder (retention)
    def delete_folder(self):
        """Remove the entire retention cutoff directory tree if present on disk."""
        if os.path.exists(self.base_dir10):
            shutil.rmtree(self.base_dir10)

