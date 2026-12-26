#!/usr/bin/env bash
"""
version_manager.py
===================
Modul Manajemen Versi & Cadangan (Backup) Model Koreksi Bias AWQM FORECAST.

Fungsi utama:
1. backup_current_version():
   - Memeriksa apakah AWQM_FORECAST/CORRECTION_MODEL sudah ada.
   - Jika ada, mencadangkannya ke AWQM_FORECAST/CORRECTION_MODEL_ARCHIVE/.
2. deploy_to_forecast():
   - Menyalin hasil pelatihan dan seleksi terbaik dari AWQM_POSTPROCESSING
     ke AWQM_FORECAST/CORRECTION_MODEL/ sebagai model operasional aktif.
   - Menghasilkan file manifest/metadata versi (version_metadata.json).
3. get_latest_backup_dir():
   - Menemukan direktori model cadangan versi sebelumnya untuk turnamen Champion vs Challenger.
"""

import os
import shutil
import json
import glob
from datetime import datetime
import pandas as pd
from typing import Optional

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
FORECAST_DIR = os.path.join(PROJECT_ROOT, "AWQM_FORECAST")
ACTIVE_CORRECTION_DIR = os.path.join(FORECAST_DIR, "CORRECTION_MODEL")
ARCHIVE_DIR = os.path.join(FORECAST_DIR, "CORRECTION_MODEL_ARCHIVE")


def get_version_tag_from_dir(target_dir: str) -> str:
    """Membaca version tag dari metadata atau timestamp direktori."""
    meta_path = os.path.join(target_dir, "version_metadata.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return meta.get("version_tag", datetime.now().strftime("v%Y%m%d"))
        except Exception:
            pass

    mtime = os.path.getmtime(target_dir) if os.path.exists(target_dir) else datetime.now().timestamp()
    return datetime.fromtimestamp(mtime).strftime("v%Y%m%d_%H%M")


def backup_current_version(forecast_dir: Optional[str] = None) -> Optional[str]:
    """
    Mencadangkan folder CORRECTION_MODEL yang sedang aktif sebelum proses update baru.
    """
    base_forecast = forecast_dir or FORECAST_DIR
    active_dir = os.path.join(base_forecast, "CORRECTION_MODEL")
    archive_root = os.path.join(base_forecast, "CORRECTION_MODEL_ARCHIVE")

    if not os.path.exists(active_dir) or not os.listdir(active_dir):
        print("  [VersionManager] Belum ada folder CORRECTION_MODEL aktif. Tidak ada cadangan dibuat.")
        return None

    v_tag = get_version_tag_from_dir(active_dir)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_folder_name = f"CORRECTION_MODEL_{v_tag}_{timestamp_str}"
    archive_backup_path = os.path.join(archive_root, backup_folder_name)

    os.makedirs(archive_root, exist_ok=True)
    print(f"  [VersionManager] Mencadangkan model aktif ({v_tag}) ke: {archive_backup_path}")
    shutil.copytree(active_dir, archive_backup_path, dirs_exist_ok=True)
    return archive_backup_path


def get_latest_backup_dir(forecast_dir: Optional[str] = None) -> Optional[str]:
    """
    Menemukan direktori model cadangan versi sebelumnya untuk komparasi Champion.
    """
    base_forecast = forecast_dir or FORECAST_DIR
    archive_root = os.path.join(base_forecast, "CORRECTION_MODEL_ARCHIVE")

    if not os.path.exists(archive_root):
        return None

    candidates = [
        os.path.join(archive_root, d) for d in os.listdir(archive_root)
        if os.path.isdir(os.path.join(archive_root, d)) and d.startswith("CORRECTION_MODEL")
    ]
    if not candidates:
        return None

    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]


def deploy_to_forecast(version_tag: Optional[str] = None, forecast_dir: Optional[str] = None) -> str:
    """
    Men-deploy model pemenang dari AWQM_POSTPROCESSING ke AWQM_FORECAST/CORRECTION_MODEL/.
    """
    base_forecast = forecast_dir or FORECAST_DIR
    target_active_dir = os.path.join(base_forecast, "CORRECTION_MODEL")

    tag = version_tag or datetime.now().strftime("v%Y%m%d_%H%M")
    print(f"\n🚀 [Deploy] Memulai deployment model koreksi bias versi {tag} ke AWQM_FORECAST...")

    # Backup terlebih dahulu jika sudah ada
    backup_current_version(base_forecast)
    os.makedirs(target_active_dir, exist_ok=True)

    # 1. Salin berkas evaluasi komparasi
    comp_src = os.path.join(CURRENT_DIR, "comparison_direct_vs_error_approach.csv")
    comp_sum_src = os.path.join(CURRENT_DIR, "comparison_summary_by_variable.csv")

    if os.path.exists(comp_src):
        shutil.copy2(comp_src, os.path.join(target_active_dir, "comparison_direct_vs_error_approach.csv"))
    if os.path.exists(comp_sum_src):
        shutil.copy2(comp_sum_src, os.path.join(target_active_dir, "comparison_summary_by_variable.csv"))

    # 2. Salin model Direct dan Error approach
    dir_src = os.path.join(CURRENT_DIR, "MODEL_CORRECTION")
    err_src = os.path.join(CURRENT_DIR, "MODEL_CORRECTION_ERROR_APPROACH")

    if os.path.exists(dir_src):
        shutil.copytree(dir_src, os.path.join(target_active_dir, "MODEL_CORRECTION"), dirs_exist_ok=True)
    if os.path.exists(err_src):
        shutil.copytree(err_src, os.path.join(target_active_dir, "MODEL_CORRECTION_ERROR_APPROACH"), dirs_exist_ok=True)

    # 3. Tulis metadata versi
    meta = {
        "version_tag": tag,
        "deployed_at": datetime.now().isoformat(),
        "source_path": CURRENT_DIR,
        "active_path": target_active_dir,
        "horizon_days": 10
    }
    with open(os.path.join(target_active_dir, "version_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"  [✓] Sukses deploy versi {tag} ke {target_active_dir}")
    return target_active_dir
