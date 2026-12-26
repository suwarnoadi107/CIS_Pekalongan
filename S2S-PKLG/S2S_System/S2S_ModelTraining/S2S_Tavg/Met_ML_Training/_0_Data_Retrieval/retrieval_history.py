"""Centralized Retrieval History & Checkpoint Tracker for S2S System.

Tracks, verifies, and persists retrieval history for all meteorological models and products:
- CHIRPS (Precipitation)
- MSWEP (Precipitation)
- MSWX (Tmin, Tmax, Temp, RelHum, Wind, SWd)
- GCM S2S (ECMWF, JMA, KMA)
- AWS (Automated Weather Stations)

Ensures that restarted pipelines resume seamlessly and never re-download or
re-process dates that are already completed on disk.
"""

import os
import sys
import json
import logging
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, Union, List, Tuple, Dict, Set, Any

import xarray as xr
import polars as pl


def find_system_root(current_path: Optional[Path] = None) -> Path:
    """Find the root directory of the S2S_System project."""
    p = (current_path or Path(__file__)).resolve()
    for parent in [p] + list(p.parents):
        if (parent / "sync_gdrive.sh").exists() or (parent / "S2S_ModelTraining").exists():
            return parent
    return p.parent


SYSTEM_ROOT = find_system_root()
DEFAULT_LOGS_DIR = SYSTEM_ROOT / "logs"
DEFAULT_HISTORY_FILE = DEFAULT_LOGS_DIR / "retrieval_history.json"
DEFAULT_PARQUET_FILE = DEFAULT_LOGS_DIR / "retrieval_history.parquet"


class RetrievalHistoryManager:
    """Persistent history manager and smart-skip validator for data retrieval."""

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(RetrievalHistoryManager, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, history_file: Optional[Union[str, Path]] = None, auto_sync: bool = True):
        if getattr(self, "_initialized", False):
            return

        self.history_file = Path(history_file or DEFAULT_HISTORY_FILE)
        self.parquet_file = self.history_file.with_suffix(".parquet")
        self.logs_dir = self.history_file.parent
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        self.history: Dict[str, Any] = self._load()

        if auto_sync:
            self.sync_with_disk()

        self._initialized = True

    def _load(self) -> Dict[str, Any]:
        """Load history from JSON file."""
        if self.history_file.exists():
            try:
                with open(self.history_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict) and "datasets" in data:
                        return data
            except Exception as e:
                logging.warning(f"Could not read {self.history_file}: {e}")

        return {
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
            "datasets": {
                "mswep": {},
                "chirps": {},
                "mswx": {},
                "gcm_s2s": {},
                "aws": {}
            }
        }

    def save(self):
        """Save history to JSON and Parquet atomically."""
        self.history["updated_at"] = datetime.now().isoformat()
        temp_file = self.history_file.with_suffix(".tmp")
        try:
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(self.history, f, indent=2, default=str)
            os.replace(temp_file, self.history_file)
        except Exception as e:
            logging.error(f"Failed to write history JSON: {e}")
            if temp_file.exists():
                try:
                    temp_file.unlink()
                except Exception:
                    pass

        # Also export parquet snapshot if polars available
        try:
            df = self.to_dataframe()
            if df is not None and len(df) > 0:
                df.write_parquet(self.parquet_file, compression="zstd")
        except Exception:
            pass

    @staticmethod
    def _normalize_date_str(d: Union[str, date, datetime]) -> str:
        if isinstance(d, (datetime, date)):
            return d.strftime("%Y-%m-%d")
        return str(d).strip()[:10]

    def record_date(
        self,
        dataset: str,
        target_date: Union[str, date, datetime],
        status: str = "SUCCESS",
        sub_key: Optional[str] = None,
        file_path: Optional[Union[str, Path]] = None,
        details: str = "",
        size_bytes: int = 0
    ):
        """Record the retrieval status of a specific date."""
        d_str = self._normalize_date_str(target_date)
        dataset_key = dataset.lower().strip()

        if "datasets" not in self.history:
            self.history["datasets"] = {}

        if dataset_key not in self.history["datasets"]:
            self.history["datasets"][dataset_key] = {}

        target_dict = self.history["datasets"][dataset_key]
        if sub_key:
            if sub_key not in target_dict or not isinstance(target_dict[sub_key], dict):
                target_dict[sub_key] = {}
            target_dict = target_dict[sub_key]

        target_dict[d_str] = {
            "status": status.upper(),
            "timestamp": datetime.now().isoformat(),
            "file": str(file_path) if file_path else "",
            "details": details,
            "size_bytes": size_bytes
        }

    def is_date_completed(
        self,
        dataset: str,
        target_date: Union[str, date, datetime],
        sub_key: Optional[str] = None
    ) -> bool:
        """Check if target date is already recorded as SUCCESS."""
        d_str = self._normalize_date_str(target_date)
        dataset_key = dataset.lower().strip()

        target_dict = self.history.get("datasets", {}).get(dataset_key, {})
        if sub_key:
            target_dict = target_dict.get(sub_key, {})

        entry = target_dict.get(d_str)
        if isinstance(entry, dict):
            return entry.get("status") in ("SUCCESS", "CACHED")
        return False

    def get_completed_dates(
        self,
        dataset: str,
        sub_key: Optional[str] = None
    ) -> Set[str]:
        """Return set of YYYY-MM-DD date strings with SUCCESS status."""
        dataset_key = dataset.lower().strip()
        target_dict = self.history.get("datasets", {}).get(dataset_key, {})
        if sub_key:
            target_dict = target_dict.get(sub_key, {})

        completed = set()
        for d_str, info in target_dict.items():
            if isinstance(info, dict) and info.get("status") in ("SUCCESS", "CACHED"):
                completed.add(d_str)
        return completed

    def filter_pending_dates(
        self,
        dataset: str,
        dates_list: List[Union[str, date]],
        sub_key: Optional[str] = None
    ) -> Tuple[List[date], List[date]]:
        """Separate input dates into (pending_dates, completed_dates)."""
        completed_set = self.get_completed_dates(dataset, sub_key)
        pending: List[date] = []
        cached: List[date] = []

        for item in dates_list:
            if isinstance(item, str):
                d = datetime.strptime(item.strip()[:10], "%Y-%m-%d").date()
            elif isinstance(item, datetime):
                d = item.date()
            else:
                d = item

            d_str = d.strftime("%Y-%m-%d")
            if d_str in completed_set:
                cached.append(d)
            else:
                pending.append(d)

        return pending, cached

    def sync_with_disk(self):
        """Scan local files on disk (NetCDFs, Zarrs, CSVs) and register existing dates."""
        precip_data_dir = SYSTEM_ROOT / "S2S_ModelTraining" / "S2S_Precip" / "Met_ML_Training" / "_DATASET_NEW"

        # 1. Sync MSWEP
        mswep_dir = precip_data_dir / "_DATA_MSWEP"
        if mswep_dir.exists():
            for f in sorted(mswep_dir.glob("mswep_*.nc")):
                try:
                    with xr.open_dataset(f) as ds:
                        if "time" in ds.coords:
                            for t in ds.time.values:
                                d_str = str(t)[:10]
                                if not self.is_date_completed("mswep", d_str):
                                    self.record_date("mswep", d_str, status="SUCCESS", file_path=f.name, details="Discovered from NetCDF on disk")
                except Exception:
                    pass

        # 2. Sync CHIRPS
        chirps_dir = precip_data_dir / "_DATA_CHIRPS"
        if chirps_dir.exists():
            for f in sorted(chirps_dir.glob("chirps_*.nc")):
                try:
                    with xr.open_dataset(f) as ds:
                        if "time" in ds.coords:
                            for t in ds.time.values:
                                d_str = str(t)[:10]
                                if not self.is_date_completed("chirps", d_str):
                                    self.record_date("chirps", d_str, status="SUCCESS", file_path=f.name, details="Discovered from NetCDF on disk")
                except Exception:
                    pass

        # 3. Sync MSWX
        mswx_dir = SYSTEM_ROOT / "S2S_DataTraining" / "Reanalysis" / "MSWX"
        if not mswx_dir.exists():
            mswx_dir = precip_data_dir / "_DATA_MSWX"
        if mswx_dir.exists():
            for f in sorted(mswx_dir.glob("mswx_*.nc")):
                parts = f.stem.split("_")
                var_key = parts[1].capitalize() if len(parts) >= 2 else "All"
                try:
                    with xr.open_dataset(f) as ds:
                        if "time" in ds.coords:
                            for t in ds.time.values:
                                d_str = str(t)[:10]
                                if not self.is_date_completed("mswx", d_str, sub_key=var_key):
                                    self.record_date("mswx", d_str, status="SUCCESS", sub_key=var_key, file_path=f.name, details="Discovered from NetCDF on disk")
                except Exception:
                    pass

        # 4. Sync GCM S2S (Processed Zarr)
        gcm_dir = SYSTEM_ROOT / "S2S_DataTraining" / "GCM_S2S" / "PROCESSED"
        if not gcm_dir.exists():
            gcm_dir = precip_data_dir / "_DATA_GCM_S2S" / "PROCESSED"
        if gcm_dir.exists():
            for z in gcm_dir.glob("*.zarr"):
                model_name = z.stem.split("_")[-1].lower()
                try:
                    ds = xr.open_zarr(z)
                    if "time" in ds.coords:
                        for t in ds.time.values:
                            d_str = str(t)[:10]
                            if not self.is_date_completed("gcm_s2s", d_str, sub_key=model_name):
                                self.record_date("gcm_s2s", d_str, status="SUCCESS", sub_key=model_name, file_path=z.name)
                except Exception:
                    pass

        self.save()

    def get_status_summary(
        self,
        start_date: Union[date, str],
        end_date: Union[date, str]
    ) -> Dict[str, Dict[str, int]]:
        """Get summary count of completed vs total days in range."""
        s = datetime.strptime(str(start_date)[:10], "%Y-%m-%d").date() if isinstance(start_date, str) else start_date
        e = datetime.strptime(str(end_date)[:10], "%Y-%m-%d").date() if isinstance(end_date, str) else end_date
        total_days = (e - s).days + 1
        all_dates = [s + timedelta(days=i) for i in range(total_days)]

        summary = {}
        for ds_name in ["mswep", "chirps"]:
            completed = sum(1 for d in all_dates if self.is_date_completed(ds_name, d))
            summary[ds_name] = {
                "total": total_days,
                "completed": completed,
                "pending": total_days - completed,
                "pct": round(completed / total_days * 100, 1) if total_days > 0 else 0
            }

        mswx_dict = self.history.get("datasets", {}).get("mswx", {})
        for sub_var in ["Tmin", "Tmax", "Temp", "RelHum", "Wind", "SWd"]:
            completed = sum(1 for d in all_dates if self.is_date_completed("mswx", d, sub_key=sub_var))
            summary[f"mswx_{sub_var.lower()}"] = {
                "total": total_days,
                "completed": completed,
                "pending": total_days - completed,
                "pct": round(completed / total_days * 100, 1) if total_days > 0 else 0
            }

        return summary

    def print_status_banner(
        self,
        start_date: Union[date, str],
        end_date: Union[date, str],
        target_dataset: Optional[str] = None
    ):
        """Print an informative terminal banner showing completed vs pending dates."""
        s = str(start_date)[:10]
        e = str(end_date)[:10]
        summary = self.get_status_summary(start_date, end_date)

        print("\n" + "=" * 80)
        print("📋 S2S RETRIEVAL CHECKPOINT & DATE HISTORY AUDIT")
        print(f"[*] Target Range : {s} s/d {e}")
        print(f"[*] History File : {self.history_file}")
        print("-" * 80)
        print(f"{'DATASET / MODEL':<20} | {'TOTAL':<8} | {'COMPLETED':<10} | {'PENDING':<9} | {'STATUS':<15}")
        print("-" * 80)

        keys = [target_dataset.lower()] if (target_dataset and target_dataset.lower() in summary) else summary.keys()
        for k in keys:
            info = summary.get(k)
            if not info:
                continue
            status_str = f"✅ 100% (READY)" if info["pending"] == 0 else f"⏳ {info['pct']}% (RESUMABLE)"
            print(f"{k.upper():<20} | {info['total']:<8} | {info['completed']:<10} | {info['pending']:<9} | {status_str:<15}")

        print("=" * 80 + "\n")

    def to_dataframe(self) -> Optional[pl.DataFrame]:
        """Convert all nested history entries to a flat Polars DataFrame."""
        rows = []
        datasets = self.history.get("datasets", {})
        for ds_name, records in datasets.items():
            if not isinstance(records, dict):
                continue
            # Check if has sub_keys
            first_val = next(iter(records.values()), None)
            if isinstance(first_val, dict) and "status" in first_val:
                for d_str, meta in records.items():
                    rows.append({
                        "dataset": ds_name,
                        "sub_variable": "ALL",
                        "date": d_str,
                        "status": meta.get("status", ""),
                        "timestamp": meta.get("timestamp", ""),
                        "file": meta.get("file", ""),
                        "details": meta.get("details", "")
                    })
            else:
                for sub_k, sub_dict in records.items():
                    if isinstance(sub_dict, dict):
                        for d_str, meta in sub_dict.items():
                            if isinstance(meta, dict):
                                rows.append({
                                    "dataset": ds_name,
                                    "sub_variable": sub_k,
                                    "date": d_str,
                                    "status": meta.get("status", ""),
                                    "timestamp": meta.get("timestamp", ""),
                                    "file": meta.get("file", ""),
                                    "details": meta.get("details", "")
                                })

        if rows:
            return pl.DataFrame(rows).sort(["dataset", "sub_variable", "date"])
        return None


# Global singleton helper
_tracker_instance = None

def get_history_tracker(auto_sync: bool = True) -> RetrievalHistoryManager:
    """Retrieve shared global instance of RetrievalHistoryManager."""
    global _tracker_instance
    if _tracker_instance is None:
        _tracker_instance = RetrievalHistoryManager(auto_sync=auto_sync)
    return _tracker_instance


if __name__ == "__main__":
    tracker = get_history_tracker(auto_sync=True)
    today = date.today()
    start_d = date(2025, 10, 1)
    end_d = date(2025, 10, 31)
    tracker.print_status_banner(start_d, end_d)
