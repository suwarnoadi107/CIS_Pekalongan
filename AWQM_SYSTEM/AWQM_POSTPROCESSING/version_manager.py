#!/usr/bin/env python3
"""
version_manager.py
===================
Modul Manajemen Versi & Cadangan (Backup) Model Koreksi Bias AWQM.

Fungsi utama:
1. backup_current_version():
   - Memeriksa apakah AWQM_NOWCAST/CORRECTION_MODEL sudah ada.
   - Jika ada, mencadangkannya menjadi AWQM_NOWCAST/CORRECTION_MODEL_{version_date}
     atau AWQM_NOWCAST/CORRECTION_MODEL_ARCHIVE/CORRECTION_MODEL_{version_date}.
2. deploy_to_nowcast():
   - Menyalin hasil pelatihan dan seleksi terbaik dari AWQM_POSTPROCESSING
     ke AWQM_NOWCAST/CORRECTION_MODEL/ sebagai model operasional aktif.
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

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
NOWCAST_DIR = os.path.join(PROJECT_ROOT, "AWQM_NOWCAST")
ACTIVE_CORRECTION_DIR = os.path.join(NOWCAST_DIR, "CORRECTION_MODEL")
ARCHIVE_DIR = os.path.join(NOWCAST_DIR, "CORRECTION_MODEL_ARCHIVE")


def get_version_tag_from_dir(target_dir):
    """Membaca version tag dari metadata atau tanggal pembuatan direktori."""
    meta_path = os.path.join(target_dir, "version_metadata.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return meta.get("version_tag")
        except Exception:
            pass

    # Fallback: gunakan timestamp modifikasi file/folder
    mtime = os.path.getmtime(target_dir)
    return datetime.fromtimestamp(mtime).strftime("v%Y%m%d_%H%M")


def backup_current_version(nowcast_dir=None):
    """
    Mencadangkan folder CORRECTION_MODEL yang sedang aktif sebelum proses re-training baru dimulai.
    
    Format penamaan cadangan:
    - Di root nowcast: AWQM_NOWCAST/CORRECTION_MODEL_{version_date}
    - Di dalam arsip:  AWQM_NOWCAST/CORRECTION_MODEL_ARCHIVE/CORRECTION_MODEL_{version_date}
    """
    base_nowcast = nowcast_dir or NOWCAST_DIR
    active_dir = os.path.join(base_nowcast, "CORRECTION_MODEL")
    archive_root = os.path.join(base_nowcast, "CORRECTION_MODEL_ARCHIVE")

    if not os.path.exists(active_dir):
        print("  [VersionManager] Belum ada folder CORRECTION_MODEL aktif. Tidak ada cadangan yang dibuat.")
        return None

    v_tag = get_version_tag_from_dir(active_dir)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_folder_name = f"CORRECTION_MODEL_{v_tag}"

    # Path 1: Cadangan langsung di nowcast
    direct_backup_path = os.path.join(base_nowcast, backup_folder_name)
    if os.path.exists(direct_backup_path):
        direct_backup_path = os.path.join(base_nowcast, f"CORRECTION_MODEL_{v_tag}_{timestamp_str}")

    # Path 2: Cadangan di arsip
    os.makedirs(archive_root, exist_ok=True)
    archive_backup_path = os.path.join(archive_root, os.path.basename(direct_backup_path))

    print(f"  [VersionManager] Mencadangkan model aktif ({v_tag}) ke:")
    print(f"    • {direct_backup_path}")

    # Salin direktori lengkap
    shutil.copytree(active_dir, direct_backup_path, dirs_exist_ok=True)
    shutil.copytree(active_dir, archive_backup_path, dirs_exist_ok=True)

    # Catat log ke manifest arsip
    manifest_file = os.path.join(archive_root, "archive_manifest.json")
    manifest_data = []
    if os.path.exists(manifest_file):
        try:
            with open(manifest_file, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)
        except Exception:
            manifest_data = []

    manifest_data.append({
        "backup_name": os.path.basename(direct_backup_path),
        "source_version": v_tag,
        "backup_time": datetime.now().isoformat(),
        "backup_path": direct_backup_path,
        "archive_path": archive_backup_path
    })

    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    print(f"  [VersionManager] Pencadangan sukses selesai. Siap memulai training model baru.")
    return direct_backup_path


def get_latest_backup_dir(nowcast_dir=None):
    """Mencari direktori cadangan model versi sebelumnya untuk turnamen komparasi."""
    base_nowcast = nowcast_dir or NOWCAST_DIR
    archive_root = os.path.join(base_nowcast, "CORRECTION_MODEL_ARCHIVE")

    candidates = []
    # Cek di CORRECTION_MODEL_ARCHIVE
    if os.path.exists(archive_root):
        for entry in os.listdir(archive_root):
            full_p = os.path.join(archive_root, entry)
            if os.path.isdir(full_p) and entry.startswith("CORRECTION_MODEL_"):
                candidates.append((os.path.getmtime(full_p), full_p))

    # Cek di root nowcast (CORRECTION_MODEL_v*)
    for entry in os.listdir(base_nowcast):
        full_p = os.path.join(base_nowcast, entry)
        if os.path.isdir(full_p) and entry.startswith("CORRECTION_MODEL_") and entry not in ["CORRECTION_MODEL", "CORRECTION_MODEL_ARCHIVE"]:
            candidates.append((os.path.getmtime(full_p), full_p))

    if not candidates:
        # Fallback ke CORRECTION_MODEL aktif jika ada
        active = os.path.join(base_nowcast, "CORRECTION_MODEL")
        if os.path.exists(active):
            return active
        return None

    # Urutkan berdasarkan waktu modifikasi terbaru
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def deploy_to_nowcast(source_postprocessing_dir=None, target_nowcast_dir=None, version_name=None):
    """
    Menyalin hasil seleksi dan model terbaik dari AWQM_POSTPROCESSING ke AWQM_NOWCAST/CORRECTION_MODEL/
    serta membuat version_metadata.json.
    """
    src_dir = source_postprocessing_dir or CURRENT_DIR
    dst_nowcast = target_nowcast_dir or NOWCAST_DIR
    target_active_dir = os.path.join(dst_nowcast, "CORRECTION_MODEL")

    os.makedirs(target_active_dir, exist_ok=True)

    today_tag = version_name or datetime.now().strftime("v%Y%m%d_%H%M")

    # 1. Salin CSV Tabel Komparasi dan Summary
    csv_files = [
        "comparison_direct_vs_error_approach.csv",
        "comparison_summary_by_variable.csv"
    ]
    for cfile in csv_files:
        src_f = os.path.join(src_dir, cfile)
        if os.path.exists(src_f):
            shutil.copy2(src_f, os.path.join(target_active_dir, cfile))

    # 2. Salin Direktori MODEL_CORRECTION (Direct)
    src_direct = os.path.join(src_dir, "MODEL_CORRECTION")
    dst_direct = os.path.join(target_active_dir, "MODEL_CORRECTION")
    if os.path.exists(src_direct):
        for st in ["AWQ1", "AWQ2", "AWQ3", "SRGI"]:
            st_src = os.path.join(src_direct, st)
            if os.path.exists(st_src):
                st_dst = os.path.join(dst_direct, st)
                shutil.copytree(st_src, st_dst, dirs_exist_ok=True)
        # Salin summary csv
        sum_f = os.path.join(src_direct, "all_variables_correction_summary.csv")
        if os.path.exists(sum_f):
            os.makedirs(dst_direct, exist_ok=True)
            shutil.copy2(sum_f, os.path.join(dst_direct, "all_variables_correction_summary.csv"))

    # 3. Salin Direktori MODEL_CORRECTION_ERROR_APPROACH (Error)
    src_error = os.path.join(src_dir, "MODEL_CORRECTION_ERROR_APPROACH")
    dst_error = os.path.join(target_active_dir, "MODEL_CORRECTION_ERROR_APPROACH")
    if os.path.exists(src_error):
        for st in ["AWQ1", "AWQ2", "AWQ3", "SRGI"]:
            st_src = os.path.join(src_error, st)
            if os.path.exists(st_src):
                st_dst = os.path.join(dst_error, st)
                shutil.copytree(st_src, st_dst, dirs_exist_ok=True)
        sum_f = os.path.join(src_error, "all_variables_correction_summary.csv")
        if os.path.exists(sum_f):
            os.makedirs(dst_error, exist_ok=True)
            shutil.copy2(sum_f, os.path.join(dst_error, "all_variables_correction_summary.csv"))

    # 4. Hitung Statistik Model Aktif
    total_pkl = len(glob.glob(os.path.join(target_active_dir, "**", "*.pkl"), recursive=True))
    comp_csv = os.path.join(target_active_dir, "comparison_direct_vs_error_approach.csv")
    approach_stats = {}
    if os.path.exists(comp_csv):
        try:
            df_c = pd.read_csv(comp_csv)
            approach_stats = df_c["winning_approach"].value_counts().to_dict()
        except Exception:
            pass

    # 5. Tulis Metadata Versi
    meta = {
        "version_tag": today_tag,
        "deployment_time": datetime.now().isoformat(),
        "total_pickle_models": total_pkl,
        "approach_distribution": approach_stats,
        "status": "active_production",
        "description": "Model Koreksi Bias AWQM Operasional Hasil Seleksi Hybrid + Adaptive Gating"
    }

    meta_file = os.path.join(target_active_dir, "version_metadata.json")
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"  [VersionManager] Sukses deploy model operasional aktif ke: {target_active_dir}")
    print(f"    • Versi Aktif: {today_tag} ({total_pkl} model pickle terpasang)")
    return target_active_dir


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="AWQM Bias Correction Model Version Manager")
    parser.add_argument("--backup", action="store_true", help="Cadangkan model aktif saat ini")
    parser.add_argument("--deploy", action="store_true", help="Deploy hasil postprocessing ke AWQM_NOWCAST/CORRECTION_MODEL")
    parser.add_argument("--version", type=str, default=None, help="Nama tag versi (default: auto date)")
    args = parser.parse_args()

    if args.backup:
        backup_current_version()
    if args.deploy:
        deploy_to_nowcast(version_name=args.version)
