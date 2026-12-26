"""File cleanup utilities for product generation outputs.

This module provides the `DeleteFiles` class to delete NetCDF (`.nc`) and CSV (`.csv`)
files, as well as obsolete directory trees beyond the target retention period.
"""

from .modul import *
from .config import *

class DeleteFiles:
    """File deletion manager for product directory retention enforcement.

    Attributes:
        rawdir (str): Base output directory.
        time (datetime): Current reference datetime.

        LATENCY (int): Data latency in days.
        RETENTION (int): Retention duration in days.
        day (int): Target deletion date day.
        month (int): Target deletion date month.
        year (int): Target deletion date year.
        base_dir (str): Formatted directory path for the retention cutoff date.
    """

    def __init__(self, RAW_DIR, TIME, RETENTION=RETENTION_DAYS, LATENCY=LATENCY_PULLING_DAYS):
        """Initialize DeleteFiles retention manager.

        Parameters:
            RAW_DIR (str): Base product directory path.
            TIME (str or datetime): Current reference datetime.
            RETENTION (int, optional): Retention duration in days. Defaults to RETENTION_DAYS.
            LATENCY (int, optional): Data latency offset in days. Defaults to LATENCY_PULLING_DAYS.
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

        self.LATENCY =  LATENCY
        self.RETENTION = RETENTION


        # DELETE NC > RETENTION
        date_ret = self.time - timedelta(days=self.RETENTION)
        self.day = date_ret.day; self.month = date_ret.month; self.year = date_ret.year
        self.base_dir = f'{self.rawdir}/{self.year}{self.month:02d}{self.day:02d}'


    # Delete files by extension
    def delete_files(self):
        """Delete all `.nc` and `.csv` files within the retention cutoff directory if it exists."""

        # Delete NC
        if os.path.exists(self.base_dir):
            for f in os.listdir(self.base_dir):
                if f.endswith(".nc"):
                    os.remove(os.path.join(self.base_dir, f))

        # Delete CSV
        if os.path.exists(self.base_dir):
            for f in os.listdir(self.base_dir):
                if f.endswith(".csv"):
                    os.remove(os.path.join(self.base_dir, f))

    # Delete whole folder (retention)
    def delete_folder(self):
        """Remove the entire retention cutoff directory tree if present on disk."""
        if os.path.exists(self.base_dir):
            shutil.rmtree(self.base_dir)

