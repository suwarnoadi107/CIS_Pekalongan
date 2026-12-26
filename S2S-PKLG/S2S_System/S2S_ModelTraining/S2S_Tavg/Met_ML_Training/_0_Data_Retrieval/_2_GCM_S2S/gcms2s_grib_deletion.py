"""GRIB and temporary intermediate file cleanup manager for Met_ML GCM S2S retrieval.

This module provides the `DeleteFiles` class to purge temporary `.grib`, `.idx`, and intermediate `.nc`
files directly from `_DATA_GCM_S2S/RAW/` with naming pattern `<YYYYMM>_*` after successful NetCDF merging.
All master processed NetCDF datasets in `_DATA_GCM_S2S/PROCESSED/` are strictly preserved.
"""

import os
import shutil
from datetime import datetime, date
from pathlib import Path
from typing import Optional, Union

try:
    from .config import RAW_DIR
except ImportError:
    from config import RAW_DIR


class DeleteFiles:
    """File deletion manager for raw download storage cleanup.

    Attributes:
        rawdir (str): Base raw directory path (_DATA_GCM_S2S/RAW).
        year (int): Target year.
        month (int): Target month.
        month_str (str): Formatted month string (YYYYMM).
    """

    def __init__(
        self,
        RAW_DIR: Union[str, Path] = RAW_DIR,
        YEAR: Optional[int] = None,
        MONTH: Optional[int] = None,
        TIME: Optional[Union[str, date, datetime]] = None,
    ):
        """Initialize DeleteFiles raw data cleanup manager for a target month.

        Parameters:
            RAW_DIR (str or Path): Base raw data directory path.
            YEAR (int, optional): Target year.
            MONTH (int, optional): Target month.
            TIME (str, date, datetime, optional): Fallback date reference if YEAR/MONTH not passed.
        """
        self.rawdir = str(RAW_DIR)

        if YEAR is not None and MONTH is not None:
            self.year = int(YEAR)
            self.month = int(MONTH)
        elif TIME is not None:
            if isinstance(TIME, datetime):
                t_date = TIME.date()
            elif isinstance(TIME, date):
                t_date = TIME
            else:
                try:
                    t_date = datetime.strptime(str(TIME).strip(), "%Y-%m-%d").date()
                except ValueError:
                    t_date = datetime.strptime(str(TIME).strip(), "%Y%m%d").date()
            self.year = t_date.year
            self.month = t_date.month
        else:
            today = date.today()
            self.year = today.year
            self.month = today.month

        self.month_str = f"{self.year}{self.month:02d}"

    def delete_grib_files(self, var: Optional[str] = None):
        """Delete temporary `.grib` and `.idx` files for the target month."""
        if not os.path.exists(self.rawdir):
            return

        for f in os.listdir(self.rawdir):
            if f.startswith(self.month_str) and (f.endswith(".grib") or f.endswith(".idx")):
                if var is None or f"_{var}_" in f or f"_{var}." in f:
                    file_path = os.path.join(self.rawdir, f)
                    try:
                        os.remove(file_path)
                        print(f"  [✓] Removed temporary raw file: {f}")
                    except Exception as e:
                        print(f"[WARN] Could not remove {file_path}: {e}")

    def delete_intermediate_nc_files(self, var: Optional[str] = None):
        """Delete intermediate monthly `.nc` files in RAW directory after merging into master datasets."""
        if not os.path.exists(self.rawdir):
            return

        for f in os.listdir(self.rawdir):
            if f.startswith(self.month_str) and f.endswith(".nc") and ('CONTROL' in f or 'PERTURBED' in f):
                if var is None or f"_{var}_" in f:
                    file_path = os.path.join(self.rawdir, f)
                    try:
                        os.remove(file_path)
                        print(f"  [✓] Removed intermediate raw NC file: {f}")
                    except Exception as e:
                        print(f"[WARN] Could not remove {file_path}: {e}")

    def delete_files(self, var: Optional[str] = None):
        """Alias to clean all temporary GRIB and intermediate raw files."""
        self.delete_grib_files(var=var)
        self.delete_intermediate_nc_files(var=var)

    def delete_all_files_for_var(self, var: str):
        """Delete all temporary GRIB, IDX, and intermediate NC files for a variable across all months."""
        if not os.path.exists(self.rawdir):
            return

        for f in os.listdir(self.rawdir):
            if (f"_{var}_" in f or f"_{var}." in f) and (f.endswith((".grib", ".idx", ".nc"))):
                if 'CONTROL' in f or 'PERTURBED' in f or f.endswith('.grib') or f.endswith('.idx'):
                    file_path = os.path.join(self.rawdir, f)
                    try:
                        os.remove(file_path)
                        print(f"  [✓] Removed temporary raw file: {f}")
                    except Exception as e:
                        print(f"[WARN] Could not remove {file_path}: {e}")


    def delete_folder_if_empty(self):
        """No-op kept for API compatibility."""
        pass
