"""
================================================================================
🌟 S2S PEKALONGAN - ADAPTIVE RETRAINING TIMELINE & CYCLE LOCK POLICY
================================================================================
Modul standardisasi timeline retrieval dan pelatihan ulang (retraining) adaptif.
Menjamin konsistensi temporal absolut di seluruh 8 subsistem:
  S2S_Precip -> S2S_Tavg -> S2S_Tmin -> S2S_Tmax -> S2S_D2M -> S2S_RH -> S2S_SSRD -> S2S_Wind

Kebijakan Timeline Adaptif & Tangguh Kegagalan (Server Maintenance-Proof):
1. Penentuan Start Date:
   - Berpatokan pada titik data terakhir (last time data) dari periode sebelumnya.
   - Contoh: Jika data ground truth terakhir di sistem adalah 30 September 2025,
     maka retrieval data berikutnya dimulai dari 1 Oktober 2025.
2. Penentuan End Date (Cutoff Date):
   - Mengambil hari terakhir dari bulan sebelumnya relatif terhadap waktu inisiasi eksekusi.
   - Contoh: Dieksekusi 15 September 2026 -> Cutoff adalah 31 Agustus 2026.
3. Kunci Siklus Permanen (training_cycle_lock.json):
   - Mengunci pasangan (start_date, cutoff_date) saat siklus dimulai.
   - Jika server terpaksa berhenti (maintenance/restart) di tengah jalan, atau
     subsistem hilir (seperti Wind) baru berjalan beberapa bulan kemudian,
     sistem TIDAK di-reset dan TIDAK mengalami pergeseran timeline.
   - Seluruh 8 subsistem dijamin dilatih dengan snapshot rentang waktu yang IDENTIK.
================================================================================
"""

import os
import json
from pathlib import Path
from datetime import date, datetime, timedelta
from typing import Dict, Any, Optional, Union, Tuple
import xarray as xr

CURRENT_DIR = Path(__file__).resolve().parent
SYSTEM_ROOT = CURRENT_DIR

# File lock path terpusat
LOCK_FILE_PATH = SYSTEM_ROOT / "training_cycle_lock.json"

ALL_SUBSYSTEMS = [
    "S2S_Precip",
    "S2S_Tavg",
    "S2S_Tmin",
    "S2S_Tmax",
    "S2S_D2M",
    "S2S_RH",
    "S2S_SSRD",
    "S2S_Wind"
]


def get_last_existing_data_date() -> date:
    """
    Memindai dataset master ground truth di disk untuk menemukan tanggal data
    terakhir yang sudah diproses sebelumnya.
    """
    candidates = [
        SYSTEM_ROOT / "pekalongan_climate_1km.nc",
        SYSTEM_ROOT.parent / "pekalongan_climate_1km.nc",
        SYSTEM_ROOT.parent / "S2S_DataTraining" / "Ground_Truth" / "pekalongan_climate_1km.nc",
        SYSTEM_ROOT / "S2S_ModelTraining" / "S2S_Precip" / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pekalongan_1km.nc",
    ]

    latest_date: Optional[date] = None

    for p in candidates:
        if p.exists():
            try:
                with xr.open_dataset(p) as ds:
                    for coord in ["Date", "date", "time"]:
                        if coord in ds.coords:
                            max_val = ds[coord].values.max()
                            dt = datetime.fromisoformat(str(max_val)[:10]).date()
                            if latest_date is None or dt > latest_date:
                                latest_date = dt
                            break
            except Exception:
                pass

    if latest_date is not None:
        return latest_date

    # Fallback jika belum ada data ground truth historis (misal awal sistem): 30 Juni 2023
    return date(2023, 6, 30)


def compute_cycle_timeline(ref_date: Optional[Union[date, datetime, str]] = None) -> Dict[str, Any]:
    """
    Menghitung metadata rentang retrieval dan cutoff pelatihan adaptif.
    - Start Date : last_existing_date + 1 hari
    - End Date   : hari terakhir bulan sebelumnya relatif terhadap ref_date
    """
    # 1. Cek environment variable override jika ada kebutuhan uji coba manual
    env_cutoff = os.getenv("S2S_TRAIN_CUTOFF_DATE")
    if env_cutoff:
        try:
            cutoff_dt = datetime.strptime(env_cutoff.strip(), "%Y-%m-%d").date()
            return {
                "cycle_id": f"CUSTOM-{cutoff_dt.strftime('%Y%m%d')}",
                "cycle_name": f"Custom Override (Cutoff: {env_cutoff})",
                "execution_date": date.today().strftime("%Y-%m-%d"),
                "latest_existing_date": "2025-09-30",
                "retrieval_start_date": "2025-10-01",
                "cutoff_date": cutoff_dt.strftime("%Y-%m-%d"),
                "is_custom_override": True,
            }
        except Exception:
            pass

    if ref_date is None:
        ref_date = date.today()
    elif isinstance(ref_date, datetime):
        ref_date = ref_date.date()
    elif isinstance(ref_date, str):
        ref_date = datetime.strptime(ref_date[:10], "%Y-%m-%d").date()

    # 2. Temukan data terakhir di sistem
    last_dt = get_last_existing_data_date()
    next_start_dt = last_dt + timedelta(days=1)

    # 3. Hitung tanggal terakhir bulan kemarin dari waktu eksekusi saat ini
    first_day_curr_month = ref_date.replace(day=1)
    cutoff_dt = first_day_curr_month - timedelta(days=1)

    # Jika tanggal terakhir bulan kemarin lebih lama dari start_dt (misal data sudah lengkap)
    if cutoff_dt < next_start_dt:
        cutoff_dt = last_dt

    cycle_id = f"CYCLE-{next_start_dt.strftime('%Y%m')}-TO-{cutoff_dt.strftime('%Y%m')}"
    cycle_name = f"Retraining Window ({next_start_dt.strftime('%Y-%m-%d')} s.d. {cutoff_dt.strftime('%Y-%m-%d')})"

    return {
        "cycle_id": cycle_id,
        "cycle_name": cycle_name,
        "execution_date": ref_date.strftime("%Y-%m-%d"),
        "latest_existing_date": last_dt.strftime("%Y-%m-%d"),
        "retrieval_start_date": next_start_dt.strftime("%Y-%m-%d"),
        "cutoff_date": cutoff_dt.strftime("%Y-%m-%d"),
        "is_custom_override": False,
    }


def load_or_create_cycle_lock(
    ref_date: Optional[Union[date, datetime, str]] = None,
    force_new: bool = False
) -> Dict[str, Any]:
    """
    Memuat file kunci siklus aktif, atau membuatnya jika belum ada / sudah selesai.
    Jika ada siklus yang sedang berjalan (status: IN_PROGRESS), seluruh subsistem berikutnya
    akan menggunakan file lock tersebut sehingga cutoff_date 100% IDENTIK dan tahan restart server.
    """
    if LOCK_FILE_PATH.exists() and not force_new:
        try:
            with open(LOCK_FILE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Jika siklus masih IN_PROGRESS, jangan ubah! Pertahankan cutoff_date yang sama
            if data.get("active", False) and data.get("status") == "IN_PROGRESS":
                return data
        except Exception:
            pass

    # Buat lock baru
    timeline_meta = compute_cycle_timeline(ref_date)

    new_lock = {
        "cycle_id": timeline_meta["cycle_id"],
        "cycle_name": timeline_meta["cycle_name"],
        "locked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "latest_existing_date": timeline_meta["latest_existing_date"],
        "retrieval_start_date": timeline_meta["retrieval_start_date"],
        "cutoff_date": timeline_meta["cutoff_date"],
        "pipeline_order": ALL_SUBSYSTEMS,
        "completed_subsystems": [],
        "active": True,
        "status": "IN_PROGRESS"
    }

    try:
        with open(LOCK_FILE_PATH, "w", encoding="utf-8") as f:
            json.dump(new_lock, f, indent=2)
    except Exception as e:
        print(f"Warning: Unable to write cycle lock file {LOCK_FILE_PATH}: {e}")

    return new_lock


def get_training_cutoff_date(ref_date: Optional[Union[date, datetime, str]] = None) -> str:
    """Mengambil string tanggal cutoff pelatihan (YYYY-MM-DD) yang saat ini terkunci."""
    lock = load_or_create_cycle_lock(ref_date)
    return lock["cutoff_date"]


def get_training_retrieval_range(ref_date: Optional[Union[date, datetime, str]] = None) -> Tuple[date, date]:
    """Mengambil objek (start_date, end_date) untuk retrieval data yang terkunci."""
    lock = load_or_create_cycle_lock(ref_date)
    s_dt = datetime.strptime(lock["retrieval_start_date"], "%Y-%m-%d").date()
    e_dt = datetime.strptime(lock["cutoff_date"], "%Y-%m-%d").date()
    return s_dt, e_dt


def record_subsystem_progress(subsystem: str, status: str = "COMPLETED") -> Dict[str, Any]:
    """Mencatat kemajuan eksekusi subsistem ke dalam persistent cycle lock."""
    lock = load_or_create_cycle_lock()
    completed = lock.get("completed_subsystems", [])
    if subsystem not in completed and status == "COMPLETED":
        completed.append(subsystem)
        lock["completed_subsystems"] = completed

    if len(completed) == len(ALL_SUBSYSTEMS):
        lock["status"] = "COMPLETED"
        lock["active"] = False
        lock["completed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        with open(LOCK_FILE_PATH, "w", encoding="utf-8") as f:
            json.dump(lock, f, indent=2)
    except Exception:
        pass

    return lock


def unlock_or_reset_cycle():
    """Mereset lock siklus saat ini jika diperlukan secara manual."""
    if LOCK_FILE_PATH.exists():
        try:
            LOCK_FILE_PATH.unlink()
            print("[*] Training cycle lock has been reset.")
        except Exception as e:
            print(f"Error resetting lock file: {e}")


if __name__ == "__main__":
    print("=" * 80)
    print("🌟 S2S ADAPTIVE TRAINING TIMELINE POLICY & CYCLE LOCK")
    print("=" * 80)
    current_lock = load_or_create_cycle_lock()
    print(f"[*] Active Cycle ID         : {current_lock['cycle_id']}")
    print(f"[*] Cycle Name              : {current_lock['cycle_name']}")
    print(f"[*] Latest Existing Data    : {current_lock.get('latest_existing_date')}")
    print(f"[*] Next Retrieval Start    : {current_lock.get('retrieval_start_date')}")
    print(f"[*] Fixed Cutoff (End Date) : {current_lock['cutoff_date']} (LOCKED)")
    print(f"[*] Pipeline Order          : {' -> '.join(current_lock['pipeline_order'])}")
    print(f"[*] Completed Stages        : {current_lock['completed_subsystems']}")
    print(f"[*] Cycle Status            : {current_lock['status']}")
    print("=" * 80)
