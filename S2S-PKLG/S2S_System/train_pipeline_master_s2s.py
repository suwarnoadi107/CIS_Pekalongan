#!/usr/bin/env python3
"""
================================================================================
🌟 S2S PEKALONGAN - MASTER 8-SUBSYSTEM SEQUENTIAL TRAINING ORCHESTRATOR
================================================================================
Single entry-point for orchestrating the semi-annual retraining cycle across
all 8 meteorological sub-systems in strict sequential order:
  1. S2S_Precip (Curah Hujan)
  2. S2S_Tavg   (Suhu Rata-rata)
  3. S2S_Tmin   (Suhu Minimum)
  4. S2S_Tmax   (Suhu Maksimum)
  5. S2S_D2M    (Titik Embun / Dew Point)
  6. S2S_RH     (Kelembaban Relatif)
  7. S2S_SSRD   (Radiasi Surya)
  8. S2S_Wind   (Kecepatan Angin)

Jaminan Konsistensi Timeline Siklus 6-Bulanan:
- Siklus 1 (Januari - Juni): Cutoff data dikunci ke 31 Desember tahun sebelumnya.
- Siklus 2 (Juli - Desember): Cutoff data dikunci ke 30 Juni tahun berjalan.
- Seluruh 8 subsistem dijamin memuat periode data yang IDENTIK, bahkan jika
  subsistem hilir (seperti Wind) baru dieksekusi di bulan-bulan berikutnya.

Fitur:
- Persistent Cycle Lock (training_cycle_lock.json) terintegrasi.
- Resume capability: Secara otomatis melanjutkan subsistem yang belum selesai.
- Memory isolation: Setiap step dan model dilatih dalam proses terisolasi.
- Auto-finalization: Menjalankan ekspor master NetCDF setelah subsistem ke-8 tuntas.

Penggunaan:
  python train_pipeline_master_s2s.py
  python train_pipeline_master_s2s.py --force-new-cycle
  python train_pipeline_master_s2s.py --subsystems S2S_Precip S2S_Tavg
================================================================================
"""

import os
import sys
import time
import shutil
import subprocess
import argparse
from pathlib import Path
from datetime import datetime

CURRENT_DIR = Path(__file__).resolve().parent
SYSTEM_ROOT = CURRENT_DIR

# Pastikan environment python climate_pekal digunakan
_CLIMATE_PY = Path(os.environ.get("PYTHON_BIN", "")) if os.environ.get("PYTHON_BIN") else (Path(os.environ["CONDA_PREFIX"]) / "bin" / "python" if os.environ.get("CONDA_PREFIX") else Path.home() / "miniconda3" / "envs" / "climate_pekal" / "bin" / "python")
PYTHON_BIN = str(_CLIMATE_PY) if _CLIMATE_PY.exists() else sys.executable

from training_timeline_policy import (
    load_or_create_cycle_lock,
    record_subsystem_progress,
    unlock_or_reset_cycle,
    ALL_SUBSYSTEMS
)

SUBSYSTEM_SCRIPTS = {
    "S2S_Precip": "train_pipeline_precip.py",
    "S2S_Tavg":   "train_pipeline_tavg.py",
    "S2S_Tmin":   "train_pipeline_tmin.py",
    "S2S_Tmax":   "train_pipeline_tmax.py",
    "S2S_D2M":    "train_pipeline_d2m.py",
    "S2S_RH":     "train_pipeline_rh.py",
    "S2S_SSRD":   "train_pipeline_ssrd.py",
    "S2S_Wind":   "train_pipeline_wind.py",
}

LOG_FILE = SYSTEM_ROOT / "master_training_pipeline.log"


def log(msg: str):
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{now_str}] {msg}"
    print(line, flush=True)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def is_subsystem_fully_trained(sub_name: str, target_gcms=None) -> bool:
    """Verifikasi apakah seluruh 34 step untuk target_gcms di subsistem ini sudah lengkap."""
    sub_model_dir = SYSTEM_ROOT / "S2S_ModelTraining" / sub_name / "MODEL" / "Model"
    if not sub_model_dir.exists():
        return False

    gcms = target_gcms or ["KMA", "JMA", "ECMWF"]
    for gcm in gcms:
        for step in range(1, 35):
            pth = sub_model_dir / f"srdrn_{gcm}_{step}.pth"
            xlsx = sub_model_dir / f"metrics_{gcm}_{step}.xlsx"
            if not pth.exists() or pth.is_symlink() or pth.stat().st_size < 1000 or not xlsx.exists() or xlsx.is_symlink() or xlsx.stat().st_size < 1000:
                return False
    return True


def ensure_upstream_stages_ready(
    sub_name: str,
    start_date: str,
    cutoff_date: str,
    force_upstream: bool = False
) -> bool:
    """
    Jembatan Hulu-ke-Tengah: Memastikan tahap Data Retrieval, ML Bias Correction,
    dan HRES IDW Blending (pekalongan_1km.nc) di master_orchestrator.py sudah siap
    sebelum pelatihan Deep Learning (train_pipeline_<var>.py) dijalankan.
    """
    orch_script = SYSTEM_ROOT / "S2S_ModelTraining" / sub_name / "master_orchestrator.py"
    if not orch_script.exists():
        return True

    sub_dir = SYSTEM_ROOT / "S2S_ModelTraining" / sub_name
    pklg_dir = sub_dir / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA"
    nc_local = pklg_dir / "pekalongan_1km.nc"
    nc_master = SYSTEM_ROOT / "pekalongan_climate_1km.nc"
    rh_pq = pklg_dir / "pklg_rh_corrected.parquet"

    gt_exists = nc_local.exists() or nc_master.exists() or (sub_name == "S2S_RH" and rh_pq.exists())
    if gt_exists and not force_upstream:
        return True

    log(f"    -> [UPSTREAM] Menjalankan tahap hulu (Data/ML/HRES) untuk {sub_name}: {orch_script.name} --skip-dl")
    cmd = [
        PYTHON_BIN,
        str(orch_script),
        "--skip-dl",
        "--start-date", str(start_date),
        "--end-date", str(cutoff_date),
    ]
    ret = subprocess.run(cmd, cwd=str(sub_dir), env=os.environ.copy())
    if ret.returncode != 0:
        log(f"    [!] Peringatan: master_orchestrator.py ({sub_name}) mengembalikan kode {ret.returncode}")
        return False
    return True


def resolve_latest_operational_test_date() -> str:
    """
    Menentukan tanggal prakiraan terbaru secara dinamis dari Zarr GCM S2S atau
    Master Zarr operasional untuk verifikasi inferensi (menggantikan tanggal hardcoded).
    """
    try:
        import xarray as xr
        candidates = [
            SYSTEM_ROOT / "S2S_Operational" / "Pulling" / "PROCESSED" / "precip_control_ecmwf.zarr",
            SYSTEM_ROOT / "S2S_DataTraining" / "GCM_S2S" / "PROCESSED" / "precip_control_ecmwf.zarr",
            SYSTEM_ROOT / "S2S_ModelTraining" / "S2S_Precip" / "Met_ML_Training" / "_DATASET_NEW" / "_DATA_GCM_S2S" / "PROCESSED" / "precip_control_ecmwf.zarr",
        ]
        for z_path in candidates:
            if z_path.exists():
                with xr.open_zarr(z_path, consolidated=False) as ds:
                    for coord in ["time", "Date", "date"]:
                        if coord in ds.coords and len(ds[coord]) > 0:
                            max_dt = str(ds[coord].values.max())[:10]
                            if len(max_dt) == 10:
                                return max_dt
    except Exception:
        pass
    return datetime.now().strftime("%Y-%m-%d")


def promote_all_models_to_operational(target_gcms=None):
    """
    Mempromosikan bobot model (.pth), file metrik (.xlsx, .csv), dan normalisasi (.csv)
    dari S2S_ModelTraining/ ke direktori operasional terpusat:
    S2S_Operational/Predict/<Variable>/GCM_S2S_Downscale/
    """
    gcms = target_gcms or ["KMA", "JMA", "ECMWF"]
    subsystem_var_map = {
        "S2S_Precip": "Precip",
        "S2S_Tavg":   "Tavg",
        "S2S_Tmin":   "Tmin",
        "S2S_Tmax":   "Tmax",
        "S2S_D2M":    "D2M",
        "S2S_RH":     "RH",
        "S2S_SSRD":   "SSRD",
        "S2S_Wind":   "Wind",
    }

    total_promoted = 0
    ops_predict_dir = SYSTEM_ROOT / "S2S_Operational" / "Predict"

    for sub_name, var_name in subsystem_var_map.items():
        src_model_dir = SYSTEM_ROOT / "S2S_ModelTraining" / sub_name / "MODEL" / "Model"
        src_meanstd_dir = SYSTEM_ROOT / "S2S_ModelTraining" / sub_name / "MODEL" / "MeanStd"

        dst_model_dir = ops_predict_dir / var_name / "GCM_S2S_Downscale" / "Model"
        dst_meanstd_dir = ops_predict_dir / var_name / "GCM_S2S_Downscale" / "MeanStd"

        dst_model_dir.mkdir(parents=True, exist_ok=True)
        dst_meanstd_dir.mkdir(parents=True, exist_ok=True)

        if src_model_dir.exists():
            for pth in src_model_dir.glob("*.pth"):
                if not pth.is_symlink() and pth.stat().st_size > 1000:
                    dst_pth = dst_model_dir / pth.name
                    if dst_pth.exists() or dst_pth.is_symlink():
                        dst_pth.unlink()
                    try:
                        os.symlink(pth.resolve(), dst_pth)
                    except Exception:
                        shutil.copy2(pth, dst_pth)
                    total_promoted += 1

            for f in src_model_dir.glob("metrics_*.*"):
                if not f.is_symlink() and f.stat().st_size > 0:
                    dst_f = dst_model_dir / f.name
                    shutil.copy2(f, dst_f)

        if src_meanstd_dir.exists():
            # Hanya promosikan file kanonikal subsistem ({var_name}_*.csv, NonPrecip_*.csv, dan normalization_registry.parquet)
            for pattern in [f"{var_name}_*.csv", "NonPrecip_*.csv", "normalization_registry.parquet"]:
                for f in src_meanstd_dir.glob(pattern):
                    if not f.is_symlink() and f.stat().st_size > 0:
                        dst_f = dst_meanstd_dir / f.name
                        shutil.copy2(f, dst_f)
            # Hapus file alias usang jika variabel bukan Precip
            if var_name != "Precip":
                for obsolete in dst_meanstd_dir.glob("Precip_*.csv"):
                    try:
                        obsolete.unlink()
                    except Exception:
                        pass

    log(f"[✓] Auto-Promote: {total_promoted} bobot model berhasil dipromosikan ke S2S_Operational/Predict/")
    return total_promoted


def run_master_pipeline(
    target_subsystems=None,
    force_new_cycle=False,
    target_gcms=None,
    epochs=None,
    with_upstream=False,
    overwrite=False,
):
    log("=" * 80)
    log("🚀 MEMULAI MASTER S2S SEQUENTIAL TRAINING PIPELINE (8 SUBSISTEM)")
    log("=" * 80)

    # Prioritas proses os.nice(19) dan environment throttling
    if hasattr(os, "nice"):
        try:
            os.nice(19)
        except Exception:
            pass

    os.environ["S2S_GPU_THROTTLE_MS"] = os.environ.get("S2S_GPU_THROTTLE_MS", "40")
    effective_epochs = epochs if epochs is not None else (int(os.environ["S2S_TRAIN_EPOCHS"]) if "S2S_TRAIN_EPOCHS" in os.environ else None)
    if effective_epochs is not None:
        os.environ["S2S_TRAIN_EPOCHS"] = str(effective_epochs)
        epoch_str = str(effective_epochs)
    else:
        os.environ["S2S_TRAIN_EPOCHS"] = "1000"
        epoch_str = "1000 (Early Stopping: EPOCH_NUMBER=1000, PATIENCE=20)"

    # 1. Inisialisasi atau muat Persistent Cycle Lock
    lock = load_or_create_cycle_lock(force_new=force_new_cycle)
    cycle_id = lock["cycle_id"]
    cycle_name = lock["cycle_name"]
    start_date = lock.get("retrieval_start_date", "2023-07-01")
    cutoff_date = lock["cutoff_date"]

    log(f"[*] Siklus Pelatihan Aktif : {cycle_id} ({cycle_name})")
    log(f"[*] Rentang Retrieval Data : {start_date} s.d. {cutoff_date}")
    log(f"[*] Batas Akhir Data (Cutoff): {cutoff_date} (TERKUNCI & IDENTIK UNTUK SEMUA SUBSISTEM)")
    log(f"[*] Python Interpreter     : {PYTHON_BIN}")
    log(f"[*] Max Epochs Per Step    : {epoch_str}")
    log(f"[*] GPU Throttle (ms)      : {os.environ['S2S_GPU_THROTTLE_MS']}")
    log(f"[*] Mode Hulu (Upstream)   : {'AKTIF (--with-upstream)' if with_upstream else 'AUTO-CHECK GROUND TRUTH'}")
    log(f"[*] Urutan Pipeline        : {' -> '.join(ALL_SUBSYSTEMS)}")

    selected_subsystems = target_subsystems or ALL_SUBSYSTEMS
    gcms_to_run = target_gcms or ["KMA", "JMA", "ECMWF"]

    t0_master = time.time()

    for idx, sub_name in enumerate(selected_subsystems, start=1):
        log("-" * 80)
        log(f"[{idx}/{len(selected_subsystems)}] MEMPROSES SUBSISTEM: {sub_name}")
        log(f"    Timeline Cutoff Enforced: <= {cutoff_date}")

        # Pastikan tahap hulu (Data Retrieval, ML Bias Correction, & Ground Truth NetCDF) siap
        ensure_upstream_stages_ready(
            sub_name=sub_name,
            start_date=start_date,
            cutoff_date=cutoff_date,
            force_upstream=with_upstream,
        )

        # Periksa apakah sudah selesai
        if not overwrite and is_subsystem_fully_trained(sub_name, gcms_to_run):
            log(f"    -> [SKIP] {sub_name} sudah 100% terlatih ({'/'.join(gcms_to_run)} x 34 Step lengkap).")
            record_subsystem_progress(sub_name, status="COMPLETED")
            continue

        script_name = SUBSYSTEM_SCRIPTS.get(sub_name)
        if not script_name:
            log(f"    [!] Error: Script untuk {sub_name} tidak terdefinisi!")
            continue

        script_path = SYSTEM_ROOT / "S2S_ModelTraining" / sub_name / "S2S_DL_Training" / script_name
        if not script_path.exists():
            log(f"    [!] Error: Script {script_path} tidak ditemukan!")
            continue

        cmd = [
            PYTHON_BIN,
            str(script_path),
            "--gcms", *gcms_to_run
        ]
        if overwrite:
            cmd.append("--overwrite")

        log(f"    -> Menjalankan: {' '.join(cmd)}")
        cwd_dir = script_path.parent

        t_sub_start = time.time()
        sub_env = os.environ.copy()
        ret = subprocess.run(cmd, cwd=str(cwd_dir), env=sub_env)

        elapsed_sub = time.time() - t_sub_start
        if ret.returncode == 0:
            log(f"    -> [SUCCESS] {sub_name} selesai dalam {elapsed_sub / 60:.2f} menit.")
            record_subsystem_progress(sub_name, status="COMPLETED")
        else:
            log(f"    -> [ERROR] {sub_name} gagal dengan returncode {ret.returncode}!")
            log("    Menghentikan pipeline sementara. Perbaiki error sebelum melanjutkan.")
            return False

    elapsed_total = time.time() - t0_master
    log("=" * 80)
    log(f"🎉 SELURUH {len(selected_subsystems)} SUBSISTEM SELESAI DILATIH DALAM {elapsed_total / 3600:.2f} JAM!")
    log(f"    Semua model berhasil dilatih dengan timeline seragam: <= {cutoff_date}")
    log("=" * 80)

    # 3. Jalankan export unified climate netcdf jika master export script ada
    export_script = SYSTEM_ROOT / "export_unified_climate_nc.py"
    if export_script.exists():
        log("[*] Menjalankan Ekspor Master NetCDF Terpadu (pekalongan_climate_1km.nc)...")
        subprocess.run([PYTHON_BIN, str(export_script)], cwd=str(SYSTEM_ROOT))

    # 4. Promosikan model ke operasional
    promote_all_models_to_operational(gcms_to_run)

    # 5. Verifikasi Inferensi Operasional Bebas Bug (Tanggal Dinamis)
    ops_main = SYSTEM_ROOT / "S2S_Operational" / "main_operational.py"
    if ops_main.exists():
        test_date = resolve_latest_operational_test_date()
        log(f"[*] Menjalankan Verifikasi Inferensi Operasional (S2S_Operational/main_operational.py --date {test_date})...")
        ops_cmd = [
            PYTHON_BIN,
            str(ops_main),
            "--date", test_date,
            "--gcms", *gcms_to_run
        ]
        ret_ops = subprocess.run(ops_cmd, cwd=str(ops_main.parent))
        if ret_ops.returncode == 0:
            log("    -> [✓] Verifikasi inferensi operasional BERHASIL BEBAS BUG.")
        else:
            log(f"    -> [!] Peringatan inferensi operasional returncode: {ret_ops.returncode}")

    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Master S2S Sequential Training Orchestrator")
    parser.add_argument("--subsystems", nargs="+", default=None, help="Specific subsystems to train")
    parser.add_argument("--gcms", nargs="+", default=["KMA", "JMA", "ECMWF"], help="GCMs to train")
    parser.add_argument("--epochs", type=int, default=1000, help="Max epochs override (default: 1000)")
    parser.add_argument("--with-upstream", action="store_true", help="Run upstream master_orchestrator.py (--skip-dl) before DL training")
    parser.add_argument("--overwrite", action="store_true", help="Force overwrite/retrain existing DL models")
    parser.add_argument("--force-new-cycle", action="store_true", help="Force initialize a new cycle lock")
    parser.add_argument("--status", action="store_true", help="Display current cycle lock status and exit")

    args = parser.parse_args()

    if args.status:
        from training_timeline_policy import load_or_create_cycle_lock
        current_lock = load_or_create_cycle_lock()
        print(f"Cycle ID      : {current_lock['cycle_id']} ({current_lock['cycle_name']})")
        print(f"Locked Cutoff : {current_lock['cutoff_date']}")
        print(f"Status        : {current_lock['status']}")
        print(f"Completed     : {current_lock['completed_subsystems']}")
        sys.exit(0)

    run_master_pipeline(
        target_subsystems=args.subsystems,
        force_new_cycle=args.force_new_cycle,
        target_gcms=args.gcms,
        epochs=args.epochs,
        with_upstream=args.with_upstream,
        overwrite=args.overwrite,
    )
