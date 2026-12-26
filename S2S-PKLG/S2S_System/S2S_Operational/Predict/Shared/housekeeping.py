"""Production Housekeeping and Cache Management Module for S2S Operations.

This module provides automated cleanup routines for:
1. Purging expired log files based on retention policy.
2. Removing orphaned GRIB index files (*.idx) and temporary download artifacts (*.tmp, *.temp).
3. Reclaiming GPU VRAM (CUDA cache) and Python heap memory.
4. Monitoring system disk space and issuing health warnings.
"""

import os
import gc
import shutil
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class OperationalHousekeeper:
    """Manager for operational cache, temporary file, and log maintenance."""

    def __init__(self, base_dir: Optional[Path] = None, log_retention_days: int = 30, min_free_percent: float = 15.0):
        """Initialize the housekeeper.

        Parameters:
            base_dir (Path, optional): Root directory of the S2S system. Defaults to S2S_Ops parent.
            log_retention_days (int): Maximum age in days for log files before deletion.
            min_free_percent (float): Minimum acceptable percentage of free disk space.
        """
        self.ops_dir = Path(__file__).resolve().parents[2]
        self.base_dir = base_dir or self.ops_dir.parent
        self.log_retention_days = log_retention_days
        self.min_free_percent = min_free_percent

    def clean_memory(self) -> Dict[str, Any]:
        """Release unused Python heap memory and PyTorch CUDA VRAM cache."""
        gc.collect()
        cuda_cleaned = False
        cuda_mem_allocated = 0
        if TORCH_AVAILABLE and torch.cuda.is_available():
            cuda_mem_allocated = torch.cuda.memory_allocated()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            cuda_cleaned = True

        return {
            "gc_collected": True,
            "cuda_cleaned": cuda_cleaned,
            "cuda_mem_before_bytes": cuda_mem_allocated
        }

    def check_disk_space(self, target_path: Optional[Path] = None) -> Dict[str, Any]:
        """Check available disk space and alert if below safe operational threshold.

        Parameters:
            target_path (Path, optional): Path to inspect. Defaults to base system directory.

        Returns:
            dict: Detailed disk metrics and health status.
        """
        path = target_path or self.base_dir
        stat = shutil.disk_usage(path)
        total_gb = stat.total / (1024 ** 3)
        free_gb = stat.free / (1024 ** 3)
        used_gb = stat.used / (1024 ** 3)
        free_percent = (stat.free / stat.total) * 100

        is_healthy = free_percent >= self.min_free_percent
        status_msg = f"Disk Space: {free_gb:.2f} GB free of {total_gb:.2f} GB ({free_percent:.1f}% free)"

        if not is_healthy:
            logging.warning(f"[DISK WARNING] Free disk space ({free_percent:.1f}%) is below minimum threshold ({self.min_free_percent}%): {status_msg}")
        else:
            logging.info(f"[DISK OK] {status_msg}")

        return {
            "total_gb": round(total_gb, 2),
            "used_gb": round(used_gb, 2),
            "free_gb": round(free_gb, 2),
            "free_percent": round(free_percent, 1),
            "is_healthy": is_healthy,
            "message": status_msg
        }

    def clean_expired_logs(self, retention_days: Optional[int] = None) -> int:
        """Purge log files older than the configured retention period.

        Parameters:
            retention_days (int, optional): Retention cutoff in days. Defaults to self.log_retention_days.

        Returns:
            int: Number of deleted log files.
        """
        days = retention_days if retention_days is not None else self.log_retention_days
        cutoff_time = datetime.now() - timedelta(days=days)
        deleted_count = 0

        # Scan all operational and system log directories
        log_dirs = [
            self.ops_dir / "logs",
            self.ops_dir / "Pulling" / "logs",
            self.base_dir / "logs",
            self.ops_dir / "GCM_S2S_Pulling" / "logs",
            self.ops_dir / "GCM_S2S_Downscale" / "logs",
            self.ops_dir / "GCM_S2S_Product" / "logs",
            self.base_dir / "Met_ML_Training" / "_0_Data_Retrieval" / "logs",
        ]
        predict_dir = self.ops_dir / "Predict"
        if predict_dir.exists():
            log_dirs.extend(predict_dir.glob("*/*/logs"))

        for ld in log_dirs:
            if not ld.exists():
                continue
            for log_file in ld.glob("*.log"):
                try:
                    mtime = datetime.fromtimestamp(log_file.stat().st_mtime)
                    if mtime < cutoff_time:
                        log_file.unlink()
                        deleted_count += 1
                        logging.info(f"[HOUSEKEEPING] Deleted expired log: {log_file.name} (mtime: {mtime})")
                except Exception as e:
                    logging.error(f"[HOUSEKEEPING] Failed to delete log {log_file}: {e}")

        return deleted_count

    def clean_orphan_indices_and_temps(self) -> int:
        """Remove orphaned `*.idx`, `*.tmp`, and temporary `.temp` files.

        Returns:
            int: Number of cleaned temporary files.
        """
        deleted_count = 0
        extensions = [".idx", ".tmp", ".temp", ".part"]

        scan_dirs = [
            self.ops_dir / "Pulling" / "RAW",
            self.ops_dir / "Pulling" / "PROCESSED",
            self.base_dir / "S2S_DataTraining" / "GCM_S2S" / "RAW",
            self.ops_dir / "RAW",
            self.ops_dir / "PROCESSED",
            self.base_dir / "Met_ML_Training" / "_DATASET_NEW" / "_DATA_GCM_S2S" / "RAW",
            self.base_dir / "Met_ML_Training" / "_DATASET_NEW" / "_DATA_AWS" / "RAW",
        ]

        for s_dir in scan_dirs:
            if not s_dir.exists():
                continue
            for ext in extensions:
                for temp_file in s_dir.rglob(f"*{ext}"):
                    try:
                        temp_file.unlink()
                        deleted_count += 1
                        logging.info(f"[HOUSEKEEPING] Deleted temporary artifact: {temp_file}")
                    except Exception as e:
                        logging.error(f"[HOUSEKEEPING] Failed to delete temporary file {temp_file}: {e}")

        return deleted_count

    def run_all(self) -> Dict[str, Any]:
        """Execute full housekeeping routine."""
        mem_res = self.clean_memory()
        disk_res = self.check_disk_space()
        deleted_logs = self.clean_expired_logs()
        deleted_temps = self.clean_orphan_indices_and_temps()

        summary = {
            "timestamp": datetime.now().isoformat(),
            "disk_status": disk_res,
            "memory_status": mem_res,
            "deleted_logs_count": deleted_logs,
            "deleted_temps_count": deleted_temps
        }
        return summary


def run_housekeeping(log_retention_days: int = 30, min_free_percent: float = 15.0) -> Dict[str, Any]:
    """Helper entry point for pipeline integration and CLI."""
    hk = OperationalHousekeeper(log_retention_days=log_retention_days, min_free_percent=min_free_percent)
    return hk.run_all()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Operational Housekeeping & Cache Cleanup CLI")
    parser.add_argument("--retention-days", type=int, default=30, help="Log retention days (default: 30)")
    parser.add_argument("--min-disk-free", type=float, default=15.0, help="Minimum disk free percent warning threshold (default: 15.0)")
    args = parser.parse_args()

    print("=" * 60)
    print("🧹 Starting S2S Operational Housekeeping & Cache Cleanup")
    print("=" * 60)
    res = run_housekeeping(log_retention_days=args.retention_days, min_free_percent=args.min_disk_free)
    print(f"[+] Disk Status: {res['disk_status']['message']}")
    print(f"[+] Memory: Python GC collected, CUDA VRAM cleared: {res['memory_status']['cuda_cleaned']}")
    print(f"[+] Cleaned Expired Logs: {res['deleted_logs_count']} files")
    print(f"[+] Cleaned Temporary & Index Artifacts: {res['deleted_temps_count']} files")
    print("=" * 60)
    print("✅ Housekeeping complete!")
