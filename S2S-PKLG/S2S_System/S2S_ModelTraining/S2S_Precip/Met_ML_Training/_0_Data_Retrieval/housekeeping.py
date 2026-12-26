"""Automated Housekeeping and Data Retention Lifecycle Management for Met_ML Training.

This module provides automated cleanup routines for pruning expired intermediate and raw
meteorological datasets whose age exceeds the configured retention window (default: > 3 months / 90 days).

Target Reanalysis & Raw Directories:
1.  (Raw GRIB forecast chunks)
2.  &  (Daily/monthly NetCDF & GRIB ERA5 cache)
3.  (Daily/monthly NetCDF and temporary cache files)
4.  (Daily/monthly NetCDF and temporary cache files)
5.  (Daily TIF and temporary cache files)
6.  (Generic reanalysis cache)
7.  (Raw station-level daily CSV files)
8.  (QC-processed daily observation CSV files)

Safety Guards:
- Never deletes , , progress state JSON files, ground truth NetCDF, DEM raster, or Parquet masters.
- Supports  to preview deletions before execution.
- Evaluates file age using both parsed filename dates and filesystem timestamps.
"""

import os
import sys
import re
import time
import shutil
import logging
import argparse
from pathlib import Path
from datetime import datetime, date, timedelta
from typing import Dict, Any, List, Optional, Set, Tuple

# Path resolution
CURRENT_DIR = Path(__file__).resolve().parent
MET_ML_DIR = CURRENT_DIR.parent
BASE_DIR = MET_ML_DIR.parent
SYSTEM_DIR = BASE_DIR.parent if BASE_DIR.name.startswith("S2S_") else BASE_DIR

DATASET_NEW_DIR = MET_ML_DIR / "_DATASET_NEW"
GCM_S2S_RAW_DIR = DATASET_NEW_DIR / "_DATA_GCM_S2S" / "RAW"
AWS_RAW_DIR = DATASET_NEW_DIR / "_DATA_AWS" / "RAW"
AWS_DAILY_DIR = DATASET_NEW_DIR / "_DATA_AWS" / "DAILY"
DATA_MSWEP_DIR = DATASET_NEW_DIR / "_DATA_MSWEP"
DATA_MSWX_DIR = DATASET_NEW_DIR / "_DATA_MSWX"
DATA_CHIRPS_DIR = DATASET_NEW_DIR / "_DATA_CHIRPS"
DATA_ERA5_DIR = DATASET_NEW_DIR / "_DATA_ERA5"
DATA_REANALYSIS_DIR = DATASET_NEW_DIR / "_DATA_REANALYSIS"
LOGS_DIR = MET_ML_DIR / "logs"

S2S_SUBSYSTEMS = [
    "S2S_Precip", "S2S_Tavg", "S2S_Tmin", "S2S_Tmax",
    "S2S_D2M", "S2S_RH", "S2S_SSRD", "S2S_Wind"
]


class MetDataHousekeeper:
    """Automated retention and lifecycle manager for Met_ML retrieval data across all 8 subsystems."""

    DEFAULT_RETENTION_DAYS = 90

    # Protected file patterns that must never be deleted
    PROTECTED_FILENAMES = {
        ".gitkeep", ".gitignore", "README.md", "active_weather_stations.csv",
        "pekalongan_climate_1km.nc", "pekalongan_1km.nc", "blend.parquet",
        "_DATA_TOPO.parquet", "DEM_SRTM_30m_Jawa_Bali.tif", "best_interpolation_config.json"
    }
    PROTECTED_EXTENSIONS = {".json", ".zarr", ".pt", ".pth"}

    def __init__(
        self,
        retention_days: int = DEFAULT_RETENTION_DAYS,
        target_dirs: Optional[List[Path]] = None,
        dry_run: bool = False,
    ):
        self.retention_days = int(retention_days)
        self.dry_run = bool(dry_run)
        self.cutoff_date = date.today() - timedelta(days=self.retention_days)
        self.cutoff_timestamp = time.time() - (self.retention_days * 86400)

        candidate_dirs = []
        for sub in S2S_SUBSYSTEMS:
            sub_new = SYSTEM_DIR / sub / "Met_ML_Training" / "_DATASET_NEW"
            sub_logs = SYSTEM_DIR / sub / "Met_ML_Training" / "logs"
            candidate_dirs.extend([
                sub_new / "_DATA_GCM_S2S" / "RAW",
                sub_new / "_DATA_ERA5",
                sub_new / "_DATA_ERA5" / "RAW",
                sub_new / "_DATA_REANALYSIS",
                sub_new / "_DATA_CHIRPS",
                sub_new / "_DATA_MSWEP",
                sub_new / "_DATA_MSWX",
                sub_new / "_DATA_AWS" / "RAW",
                sub_new / "_DATA_AWS" / "DAILY",
                sub_logs,
            ])

        # Also include current subsystem candidates
        candidate_dirs.extend([
            GCM_S2S_RAW_DIR,
            DATA_ERA5_DIR,
            DATA_ERA5_DIR / "RAW",
            DATA_REANALYSIS_DIR,
            DATA_CHIRPS_DIR,
            DATA_MSWEP_DIR,
            DATA_MSWX_DIR,
            AWS_RAW_DIR,
            AWS_DAILY_DIR,
            LOGS_DIR,
        ])
        # Deduplicate existing directories
        seen: Set[str] = set()
        resolved_dirs = []
        for d in candidate_dirs:
            if d.exists():
                rp = str(d.resolve())
                if rp not in seen:
                    seen.add(rp)
                    resolved_dirs.append(d)

        self.target_dirs = target_dirs or resolved_dirs

    @staticmethod
    def extract_date_from_filename(filename: str) -> Optional[date]:
        stem = Path(filename).stem
        m = re.search(r"(\d{4})-(\d{2})-(\d{2})", stem)
        if m:
            try:
                return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            except ValueError:
                pass

        m = re.search(r"(?:^|[_\-])(\d{4})_?(\d{2})(?:[_\-]|$)", stem)
        if m:
            try:
                year, month = int(m.group(1)), int(m.group(2))
                if 1900 <= year <= 2100 and 1 <= month <= 12:
                    next_month = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
                    return next_month - timedelta(days=1)
            except ValueError:
                pass

        m = re.search(r"^(\d{4})(\d{3})$", stem)
        if m:
            try:
                year, doy = int(m.group(1)), int(m.group(2))
                if 1900 <= year <= 2100 and 1 <= doy <= 366:
                    return date(year, 1, 1) + timedelta(days=doy - 1)
            except ValueError:
                pass

        return None

    def is_file_expired(self, file_path: Path) -> bool:
        if file_path.name in self.PROTECTED_FILENAMES:
            return False
        if file_path.suffix.lower() in self.PROTECTED_EXTENSIONS:
            return False
        if file_path.name.endswith(".parquet") or file_path.name.endswith(".nc"):
            # Never delete master ground truth or topo
            if "pekalongan" in file_path.name or "topo" in file_path.name or "blend" in file_path.name:
                return False

        d = self.extract_date_from_filename(file_path.name)
        if d is not None:
            return d < self.cutoff_date

        try:
            mtime = file_path.stat().st_mtime
            return mtime < self.cutoff_timestamp
        except OSError:
            return False

    def clean_directory(self, target_dir: Path) -> Dict[str, Any]:
        if not target_dir.exists():
            return {"path": str(target_dir), "deleted_count": 0, "reclaimed_bytes": 0}

        deleted_count = 0
        reclaimed_bytes = 0

        for root, dirs, files in os.walk(target_dir, topdown=False):
            root_path = Path(root)
            for f_name in files:
                f_path = root_path / f_name
                if self.is_file_expired(f_path):
                    try:
                        sz = f_path.stat().st_size
                        if not self.dry_run:
                            f_path.unlink()
                        deleted_count += 1
                        reclaimed_bytes += sz
                    except Exception:
                        pass

            # Prune empty subdirectories
            if not self.dry_run and root_path != target_dir:
                try:
                    if not any(root_path.iterdir()):
                        root_path.rmdir()
                except Exception:
                    pass

        return {
            "path": str(target_dir),
            "deleted_count": deleted_count,
            "reclaimed_bytes": reclaimed_bytes,
            "reclaimed_mb": round(reclaimed_bytes / (1024 ** 2), 2),
        }

    def run_all_cleanup(self) -> Dict[str, Any]:
        results = []
        tot_del = 0
        tot_bytes = 0

        for d in self.target_dirs:
            r = self.clean_directory(d)
            results.append(r)
            tot_del += r["deleted_count"]
            tot_bytes += r["reclaimed_bytes"]

        return {
            "total_deleted": tot_del,
            "total_deleted_files": tot_del,
            "total_reclaimed_mb": round(tot_bytes / (1024 ** 2), 2),
            "retention_days": self.retention_days,
            "directories": results,
        }
