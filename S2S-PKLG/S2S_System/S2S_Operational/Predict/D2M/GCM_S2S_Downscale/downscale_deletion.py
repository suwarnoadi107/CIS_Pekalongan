"""File retention and deletion utilities for the downscaling stage.

This module provides the `DeleteFiles` class to purge older NetCDF datasets
or entire directory trees exceeding the specified retention period.
"""

from .modul import *
from .config import *

class DeleteFiles:
    """File deletion manager for maintaining storage retention policies.

    Attributes:
        rawdir (str): Base target directory.
        time (datetime): Reference datetime.

        LATENCY (int): Data latency in days.
        RETENTION (int): Maximum retention period in days.
        day (int): Target deletion date day.
        month (int): Target deletion date month.
        year (int): Target deletion date year.
        base_dir (str): Formatted directory path for the retention cutoff date.
    """
    def __init__(self, RAW_DIR, TIME, RETENTION=RETENTION_DAYS, LATENCY=LATENCY_PULLING_DAYS):
        """Initialize DeleteFiles retention manager.

        Parameters:
            RAW_DIR (str): Base directory path.
            TIME (str or datetime): Reference current datetime.
            RETENTION (int, optional): Retention threshold in days. Defaults to RETENTION_DAYS.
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

        self.LATENCY = LATENCY
        self.RETENTION = RETENTION


        # DELETE NC > RETENTION
        date_ret = self.time - timedelta(days=self.RETENTION)
        self.day = date_ret.day; self.month = date_ret.month; self.year = date_ret.year
        self.base_dir = f'{self.rawdir}/{self.year}{self.month:02d}{self.day:02d}'


    # Delete files by extension
    def delete_files(self):
        """Delete all `.nc` NetCDF files within the retention directory if it exists."""

        # Delete NC
        if os.path.exists(self.base_dir):
            for f in os.listdir(self.base_dir):
                if f.endswith(".nc"):
                    os.remove(os.path.join(self.base_dir, f))

    # Delete whole folder (retention)
    def delete_folder(self):
        """Remove the entire retention cutoff directory tree if present on disk."""
        if os.path.exists(self.base_dir):
            shutil.rmtree(self.base_dir)

