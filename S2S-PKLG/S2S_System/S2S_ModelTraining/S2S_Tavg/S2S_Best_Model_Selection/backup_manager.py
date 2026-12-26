"""
================================================================================
📦 S2S BEST MODEL SELECTION - BACKUP & ARCHIVAL MANAGER
================================================================================
Modul manajemen pencadangan (archival) otomatis yang bertugas:
1. Mengekstrak timestamp pembuatan/modifikasi file (DateCreated: YYYYMMDD_HHMMSS).
2. Melakukan rename file cadangan menjadi: {DateCreated}_{filename}.
3. Memindahkan file lama dari MODEL/ (Model, MeanStd, Visualization) ke
   MODEL/Last_Version/ sebelum proses S2S_DL_Training baru dimulai.
4. Memindahkan file model lama dari S2S_Ops/GCM_S2S_Downscale/ ke
   MODEL/Last_Version/ saat terjadi penggantian (replacement) oleh model baru.
"""

import os
import shutil
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Union, Tuple, Any

try:
    from .config import (
        MODEL_DIR,
        MEANSTD_DIR,
        VIZ_DIR,
        LOADER_DIR,
        LAST_VERSION_DIR,
        LAST_VERSION_MODEL_DIR,
        LAST_VERSION_MEANSTD_DIR,
        LAST_VERSION_VIZ_DIR,
        LAST_VERSION_LOADER_DIR,
        OPS_MODEL_DIR,
        OPS_MEANSTD_DIR,
        PRIMARY_MEANSTD_PREFIX,
    )
except (ImportError, ValueError):
    from config import (
        MODEL_DIR,
        MEANSTD_DIR,
        VIZ_DIR,
        LOADER_DIR,
        LAST_VERSION_DIR,
        LAST_VERSION_MODEL_DIR,
        LAST_VERSION_MEANSTD_DIR,
        LAST_VERSION_VIZ_DIR,
        LAST_VERSION_LOADER_DIR,
        OPS_MODEL_DIR,
        OPS_MEANSTD_DIR,
        PRIMARY_MEANSTD_PREFIX,
    )


def get_file_timestamp(file_path: Union[str, Path]) -> str:
    """
    Mengambil timestamp pembuatan/modifikasi file dalam format YYYYMMDD_HHMMSS.
    Fallback ke datetime.now() jika file tidak ditemukan.
    """
    p = Path(file_path)
    if not p.exists():
        return datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        stat = p.stat()
        mtime = datetime.fromtimestamp(stat.st_mtime)
        return mtime.strftime("%Y%m%d_%H%M%S")
    except Exception:
        return datetime.now().strftime("%Y%m%d_%H%M%S")


def archive_single_file(
    src_file: Union[str, Path],
    dest_dir: Union[str, Path],
    move: bool = True,
    custom_prefix: Optional[str] = None,
    verbose: bool = True,
) -> Optional[Path]:
    """
    Mencadangkan satu file ke dest_dir dengan me-rename menjadi {DateCreated}_{filename}.
    Jika move=True, file dipindahkan (cut & paste). Jika move=False, file disalin (copy).
    """
    src = Path(src_file)
    if not src.exists() or not src.is_file():
        return None

    dest_folder = Path(dest_dir)
    dest_folder.mkdir(parents=True, exist_ok=True)

    timestamp = custom_prefix or get_file_timestamp(src)
    dest_name = f"{timestamp}_{src.name}"
    dest_path = dest_folder / dest_name

    # Hindari collision nama jika file dengan nama sama sudah ada
    counter = 1
    while dest_path.exists():
        dest_path = dest_folder / f"{timestamp}_{counter}_{src.name}"
        counter += 1

    try:
        if move:
            shutil.move(str(src), str(dest_path))
            action = "Dipindahkan & Dicadangkan"
        else:
            shutil.copy2(str(src), str(dest_path))
            action = "Disalin & Dicadangkan"

        if verbose:
            print(f"  [✓] {action}: {src.name} -> {dest_path.relative_to(dest_path.parents[2])}")
        return dest_path
    except Exception as e:
        logging.error(f"Gagal mencadangkan file {src} ke {dest_path}: {e}")
        print(f"  [✗] Gagal mencadangkan {src.name}: {e}")
        return None


def is_dataloader_fresh(
    loader_path: Union[str, Path],
    gt_path: Optional[Union[str, Path]] = None,
    max_age_days: int = 150,
) -> bool:
    """
    Memeriksa apakah file .pt DataLoader valid dan berasal dari periode training yang sama:
    1. Usia file tidak melebihi batas kedaluwarsa (> 5 bulan / 150 hari).
    2. Waktu modifikasi file .pt tidak lebih tua dari pekalongan_1km.nc (mtime loader >= mtime NetCDF).
    """
    l_path = Path(loader_path)
    if not l_path.exists() or not l_path.is_file():
        return False

    now_ts = time.time()
    l_mtime = l_path.stat().st_mtime

    # 1. Cek aturan kedaluwarsa 5 bulan (> 150 hari)
    age_days = (now_ts - l_mtime) / (24 * 3600)
    if age_days > max_age_days:
        return False

    # 2. Cek sinkronisasi timestamp dengan pekalongan_1km.nc
    if gt_path is not None:
        g_path = Path(gt_path)
        if g_path.exists() and l_mtime < g_path.stat().st_mtime:
            return False  # NetCDF lebih baru -> .pt lama usang

    return True


def purge_dataloader_cache(
    loader_dir: Optional[Union[str, Path]] = None,
    gt_file: Optional[Union[str, Path]] = None,
    max_age_days: int = 150,
    force_all: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Membersihkan file cache .pt di MODEL/DataLoader/ dengan aturan cerdas:
    1. force_all=True: Menghapus seluruh file .pt (misal saat hard reset siklus baru).
    2. Usia > 5 bulan (> 150 hari): Dihapus otomatis untuk mencegah penggunaan data kedaluwarsa.
    3. Setelah Data Retrieval: Jika pekalongan_1km.nc lebih baru daripada file .pt, file .pt lama dihapus.
    4. Periode Training yang Sama: File .pt yang dibuat setelah pekalongan_1km.nc dan < 5 bulan TETAP DIPERTAHANKAN.
    """
    target_dir = Path(loader_dir) if loader_dir is not None else LOADER_DIR
    deleted_count = 0
    retained_count = 0
    reclaimed_bytes = 0
    now_ts = time.time()

    gt_mtime = 0.0
    if gt_file is not None:
        g_path = Path(gt_file)
        if g_path.exists():
            gt_mtime = g_path.stat().st_mtime

    if target_dir.exists():
        for f in list(target_dir.iterdir()):
            if f.is_file() and (f.suffix.lower() == ".pt" or f.name.startswith("Loader_")):
                try:
                    f_mtime = f.stat().st_mtime
                    f_age_days = (now_ts - f_mtime) / (24 * 3600)
                    sz = f.stat().st_size

                    should_delete = False
                    reason = ""

                    if force_all:
                        should_delete = True
                        reason = "Pembersihan total (force_all)"
                    elif f_age_days > max_age_days:
                        should_delete = True
                        reason = f"Kedaluwarsa ({f_age_days:.1f} hari > {max_age_days} hari / ~5 bulan)"
                    elif gt_mtime > 0 and f_mtime < gt_mtime:
                        should_delete = True
                        reason = "Data usang (pekalongan_1km.nc diperbarui pasca data retrieval)"

                    if should_delete:
                        f.unlink()
                        deleted_count += 1
                        reclaimed_bytes += sz
                        if verbose and (deleted_count <= 5 or force_all):
                            logging.info(f"Purged loader {f.name}: {reason}")
                    else:
                        retained_count += 1

                except Exception as e:
                    logging.warning(f"Gagal memproses file loader {f.name}: {e}")

    reclaimed_mb = round(reclaimed_bytes / (1024 * 1024), 2)
    if verbose:
        if deleted_count > 0:
            print(f"  [🧹 Cache .pt] Dihapus: {deleted_count} file ({reclaimed_mb} MB) | Dipertahankan: {retained_count} file valid dari periode aktif.")
        elif retained_count > 0:
            print(f"  [✓ Cache .pt] {retained_count} file .pt dari periode training aktif dipertahankan (Sinkron dengan pekalongan_1km.nc).")
        else:
            print(f"  [✓ Cache .pt] Direktori {target_dir.name}/ bersih.")
    return {"deleted_count": deleted_count, "retained_count": retained_count, "reclaimed_mb": reclaimed_mb}


def backup_training_workspace(
    include_loaders: bool = False,
    purge_loaders: bool = True,
    force_purge_loaders: bool = False,
    gt_file: Optional[Union[str, Path]] = None,
    verbose: bool = True,
) -> Dict[str, List[Path]]:
    """
    Mencadangkan seluruh data hasil training sebelumnya di MODEL/ (Model, MeanStd, Visualization)
    ke MODEL/Last_Version/ sebelum proses S2S_DL_Training baru dijalankan.
    Seluruh file lama akan di-rename menjadi {DateCreated}_{filename} dan dipindahkan ke Last_Version.
    Membersihkan file .pt lama yang kedaluwarsa (> 5 bulan) atau yang mendahului pekalongan_1km.nc.
    """
    print("\n" + "=" * 80)
    print("📦 PENCADANGAN RUANG KERJA PELATIHAN (MODEL/ -> MODEL/Last_Version/)")
    print("=" * 80)

    archived_summary: Dict[str, List[Path]] = {
        "model": [],
        "meanstd": [],
        "viz": [],
        "loader": [],
    }

    folders_mapping = [
        (MODEL_DIR, LAST_VERSION_MODEL_DIR, "model"),
        (MEANSTD_DIR, LAST_VERSION_MEANSTD_DIR, "meanstd"),
        (VIZ_DIR, LAST_VERSION_VIZ_DIR, "viz"),
    ]
    if include_loaders:
        folders_mapping.append((LOADER_DIR, LAST_VERSION_LOADER_DIR, "loader"))

    total_files = 0
    for src_d, dst_d, key in folders_mapping:
        if not src_d.exists():
            continue
        files = [f for f in src_d.iterdir() if f.is_file()]
        if files:
            print(f"\n[*] Mengarsipkan {len(files)} file dari {src_d.name}/ ke {dst_d.relative_to(MODEL_DIR.parent)}/ ...")
            for f in files:
                archived_path = archive_single_file(f, dst_d, move=True, verbose=verbose)
                if archived_path:
                    archived_summary[key].append(archived_path)
                    total_files += 1

    # Kelola cache DataLoader .pt (bersihkan yang usang / kedaluwarsa > 5 bulan)
    if purge_loaders and not include_loaders:
        print(f"\n[*] Memeriksa sinkronisasi & kedaluwarsa cache DataLoader (.pt) di {LOADER_DIR.name}/ ...")
        purge_dataloader_cache(loader_dir=LOADER_DIR, gt_file=gt_file, max_age_days=150, force_all=force_purge_loaders, verbose=verbose)

    print(f"\n[✓] Selesai: Total {total_files} file berhasil dicadangkan dan dipindahkan ke MODEL/Last_Version/.")
    return archived_summary


def backup_ops_model_and_meanstd(
    gcm_name: str,
    step: int,
    verbose: bool = True,
) -> Dict[str, List[Path]]:
    """
    Mencadangkan file model dan mean/std operasional lama di S2S_Ops/GCM_S2S_Downscale/
    sebelum digantikan oleh model baru pemenang.
    File dicadangkan ke MODEL/Last_Version/Model/ dan MODEL/Last_Version/MeanStd/
    dengan format penamaan {DateCreated}_{filename}.
    """
    archived_files: Dict[str, List[Path]] = {"model": [], "meanstd": []}

    # Pola file model lama di S2S_Ops/GCM_S2S_Downscale/Model/
    model_patterns = [
        f"srdrn_{gcm_name}_{step}.pth",
        f"metrics_{gcm_name}_{step}.xlsx",
        f"metrics_continuous_{gcm_name}_{step}.csv",
        f"metrics_threshold_{gcm_name}_{step}.csv",
        f"log_train_srdrn_{gcm_name}_{step}.csv",
        f"hist_train_srdrn_{gcm_name}_{step}.png",
    ]

    for pat in model_patterns:
        f_path = OPS_MODEL_DIR / pat
        if f_path.is_symlink():
            # Jika file di OPS_MODEL_DIR adalah symlink (misal ke MODEL_DIR), cukup lepas symlink-nya
            try:
                f_path.unlink()
            except Exception:
                pass
        elif f_path.exists() and f_path.is_file():
            archived = archive_single_file(
                src_file=f_path,
                dest_dir=LAST_VERSION_MODEL_DIR,
                move=True,
                verbose=verbose,
            )
            if archived:
                archived_files["model"].append(archived)

    # Pola file mean/std lama di S2S_Ops/GCM_S2S_Downscale/MeanStd/
    meanstd_patterns = [
        f"NonPrecip_{gcm_name}_{step}.csv",
        f"{PRIMARY_MEANSTD_PREFIX}_{gcm_name}_{step}.csv",
    ]

    for pat in meanstd_patterns:
        f_path = OPS_MEANSTD_DIR / pat
        if f_path.is_symlink():
            try:
                f_path.unlink()
            except Exception:
                pass
        elif f_path.exists() and f_path.is_file():
            archived = archive_single_file(
                src_file=f_path,
                dest_dir=LAST_VERSION_MEANSTD_DIR,
                move=True,
                verbose=verbose,
            )
            if archived:
                archived_files["meanstd"].append(archived)

    return archived_files
