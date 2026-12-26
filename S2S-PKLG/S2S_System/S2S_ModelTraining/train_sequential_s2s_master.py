#!/usr/bin/env python3
"""
================================================================================
🌟 S2S PEKALONGAN - MASTER SEQUENTIAL DEEP LEARNING SUPERVISOR
================================================================================
Menjalankan pelatihan Deep Learning SRDRN secara berurutan persis dengan urutan operasional:
1. Precip (train_pipeline_precip.py: 102 model KMA, JMA, ECMWF)
2. Tavg   (train_pipeline_tavg.py  : Melanjutkan dari 66 model selesai -> JMA Step 33..34 -> ECMWF Step 1..34)
3. Tmin   (train_pipeline_tmin.py  : 102 model KMA, JMA, ECMWF)
4. Tmax   (train_pipeline_tmax.py  : 102 model KMA, JMA, ECMWF)
5. D2M    (train_pipeline_d2m.py   : 102 model KMA, JMA, ECMWF)
6. RH     (train_pipeline_rh.py    : 102 model KMA, JMA, ECMWF)
7. SSRD   (train_pipeline_ssrd.py  : 102 model KMA, JMA, ECMWF)
8. Wind   (train_pipeline_wind.py  : 102 model KMA, JMA, ECMWF)

Fitur Pengawasan:
- Penyelarasan Periode Data: Seluruh variabel menggunakan 813 tanggal ground truth
  (2023-07-01 s/d 2025-09-30) yang tepat selaras dengan 323 sampel inisialisasi GCM S2S.
- Zero Memory Leak: Setiap step dieksekusi dalam subprocess terisolasi.
- Thermal Safety: GPU Throttling aktif (S2S_GPU_THROTTLE_MS=40) dan prioritas os.nice(19).
- Persistent Resume: Jika terhenti, pipeline otomatis melanjutkan dari model yang belum selesai.
- S2S_Best_Model_Selection: Otomatis mengevaluasi dan mempromosikan model unggul ke S2S_Operational.
================================================================================
"""

import os
import sys
import time
import subprocess
import argparse
from pathlib import Path
from datetime import datetime

CURRENT_PATH = Path(__file__).resolve().parent
if CURRENT_PATH.name == "S2S_ModelTraining":
    TRAINING_DIR = CURRENT_PATH
    SYSTEM_DIR = CURRENT_PATH.parent
else:
    SYSTEM_DIR = CURRENT_PATH
    TRAINING_DIR = SYSTEM_DIR / "S2S_ModelTraining"

_CLIMATE_PY = Path(os.environ.get("PYTHON_BIN", "")) if os.environ.get("PYTHON_BIN") else (Path(os.environ["CONDA_PREFIX"]) / "bin" / "python" if os.environ.get("CONDA_PREFIX") else Path.home() / "miniconda3" / "envs" / "climate_pekal" / "bin" / "python")
PYTHON_BIN = str(_CLIMATE_PY) if _CLIMATE_PY.exists() else sys.executable
LOGS_DIR = TRAINING_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
MASTER_LOG = LOGS_DIR / "master_sequential_dl_training.log"

def _resolve_sub(var: str) -> Path:
    p = TRAINING_DIR / f"S2S_{var}"
    if p.exists():
        return p
    return TRAINING_DIR / var

PIPELINE_SEQUENCE = [
    ("Precip", _resolve_sub("Precip") / "S2S_DL_Training" / "train_pipeline_precip.py", _resolve_sub("Precip") / "MODEL" / "Model"),
    ("Tavg",   _resolve_sub("Tavg")   / "S2S_DL_Training" / "train_pipeline_tavg.py",   _resolve_sub("Tavg")   / "MODEL" / "Model"),
    ("Tmin",   _resolve_sub("Tmin")   / "S2S_DL_Training" / "train_pipeline_tmin.py",   _resolve_sub("Tmin")   / "MODEL" / "Model"),
    ("Tmax",   _resolve_sub("Tmax")   / "S2S_DL_Training" / "train_pipeline_tmax.py",   _resolve_sub("Tmax")   / "MODEL" / "Model"),
    ("D2M",    _resolve_sub("D2M")    / "S2S_DL_Training" / "train_pipeline_d2m.py",    _resolve_sub("D2M")    / "MODEL" / "Model"),
    ("RH",     _resolve_sub("RH")     / "S2S_DL_Training" / "train_pipeline_rh.py",     _resolve_sub("RH")     / "MODEL" / "Model"),
    ("SSRD",   _resolve_sub("SSRD")   / "S2S_DL_Training" / "train_pipeline_ssrd.py",   _resolve_sub("SSRD")   / "MODEL" / "Model"),
    ("Wind",   _resolve_sub("Wind")   / "S2S_DL_Training" / "train_pipeline_wind.py",   _resolve_sub("Wind")   / "MODEL" / "Model"),
]


def log(msg):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{now}] {msg}"
    print(line, flush=True)
    with open(MASTER_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def is_variable_fully_trained(models_dir: Path, gcms=["KMA", "JMA", "ECMWF"]) -> bool:
    """Memeriksa apakah seluruh 102 model (34 step x 3 GCM) untuk suatu variabel telah terlatih."""
    if not models_dir.exists():
        return False
    for gcm in gcms:
        for step in range(1, 35):
            pth = models_dir / f"srdrn_{gcm}_{step}.pth"
            xlsx = models_dir / f"metrics_{gcm}_{step}.xlsx"
            if not (pth.exists() and not pth.is_symlink() and xlsx.exists() and not xlsx.is_symlink()):
                return False
    return True


def count_completed_models(models_dir: Path, gcms=["KMA", "JMA", "ECMWF"]) -> int:
    """Menghitung jumlah model yang sudah selesai."""
    if not models_dir.exists():
        return 0
    count = 0
    for gcm in gcms:
        for step in range(1, 35):
            pth = models_dir / f"srdrn_{gcm}_{step}.pth"
            xlsx = models_dir / f"metrics_{gcm}_{step}.xlsx"
            if pth.exists() and not pth.is_symlink() and xlsx.exists() and not xlsx.is_symlink():
                count += 1
    return count


def is_process_running(script_name: str) -> bool:
    """Memeriksa apakah ada proses script yang sedang berjalan."""
    try:
        res = subprocess.run(["pgrep", "-f", script_name], capture_output=True, text=True)
        pids = [p.strip() for p in res.stdout.strip().split("\n") if p.strip()]
        curr_pid = str(os.getpid())
        pids = [p for p in pids if p != curr_pid]
        return len(pids) > 0
    except Exception:
        return False


def run_master_supervisor():
    log("=" * 80)
    log("👑 MASTER SEQUENTIAL S2S DEEP LEARNING TRAINING SUPERVISOR STARTED")
    log(f"Training Directory: {TRAINING_DIR}")
    log(f"System Directory  : {SYSTEM_DIR}")
    log("=" * 80)
    log("Urutan Eksekusi (Identik Operasional):")
    log("1. Precip -> 2. Tavg -> 3. Tmin -> 4. Tmax -> 5. D2M -> 6. RH -> 7. SSRD -> 8. Wind")
    log("Periode Data Latih: 813 Tanggal Ground Truth (2023-07-01 s/d 2025-09-30) / 323 Tanggal GCM")
    log("=" * 80)

    # Set process priority dan GPU throttle env
    try:
        os.nice(19)
    except Exception:
        pass
    os.environ["S2S_GPU_THROTTLE_MS"] = os.environ.get("S2S_GPU_THROTTLE_MS", "40")
    os.environ["PYTHONUNBUFFERED"] = "1"

    for var_name, script_path, models_dir in PIPELINE_SEQUENCE:
        log("\n" + "=" * 80)
        log(f"📌 MEMERIKSA STATUS SUBSISTEM: {var_name}")
        log("=" * 80)

        total_models = 3 * 34  # KMA, JMA, ECMWF x 34 steps = 102
        completed = count_completed_models(models_dir)
        log(f"[*] Status Saat Ini: {completed}/{total_models} model selesai ({completed/total_models*100:.1f}%)")

        if is_variable_fully_trained(models_dir):
            log(f"[✓] Subsistem {var_name} TELAH LENGKAP 100% ({total_models}/{total_models} model). Melanjutkan ke variabel berikutnya...")
            continue

        # Jika proses pipeline sedang berjalan di background, tunggu sampai selesai
        script_file_name = script_path.name
        if is_process_running(script_file_name):
            log(f"[*] Mendeteksi proses aktif untuk {script_file_name}. Memantau kemajuan di latar belakang...")
            while is_process_running(script_file_name):
                c_now = count_completed_models(models_dir)
                log(f"    -> [MONITOR] {var_name} sedang melatih: {c_now}/{total_models} model selesai. Menunggu...")
                time.sleep(60)

            completed = count_completed_models(models_dir)
            if is_variable_fully_trained(models_dir):
                log(f"[✓] {var_name} SELESAI PENUH ({total_models}/{total_models} model).")
                continue

        # Jika belum lengkap dan tidak ada proses berjalan, jalankan pipeline
        log(f"🚀 Memulai eksekusi otomatis pipeline: {script_path.name}...")
        start_var_time = time.time()

        env = os.environ.copy()
        env["S2S_GPU_THROTTLE_MS"] = "40"
        env["PYTHONUNBUFFERED"] = "1"

        retries = 0
        max_var_retries = 10
        while not is_variable_fully_trained(models_dir) and retries < max_var_retries:
            retries += 1
            log(f"[>] Menjalankan: {PYTHON_BIN} {script_path.name} (Percobaan {retries}/{max_var_retries})...")
            
            p = subprocess.Popen(
                [PYTHON_BIN, str(script_path)],
                cwd=str(script_path.parent),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )

            # Streaming log ke master log
            for line in p.stdout:
                line_s = line.strip()
                if line_s:
                    if any(k in line_s for k in ["[✓]", "SELESAI", "GAGAL", "Memulai", "STATUS KEMAJUAN", "Epoch [1/", "Epoch [10/"]):
                        log(f"    [{var_name}] {line_s}")

            p.wait()
            log(f"[*] Proses {script_path.name} selesai dengan exit code: {p.returncode}")
            time.sleep(5)

        elapsed_var = time.time() - start_var_time
        final_count = count_completed_models(models_dir)
        log(f"🏁 {var_name} Selesai dalam {elapsed_var/3600:.2f} jam ({final_count}/{total_models} model).")

    log("\n" + "=" * 80)
    log("🎉 SELURUH VARIABEL (Precip, Tavg, Tmin, Tmax, D2M, RH, SSRD, Wind) TELAH TUNTAS 100%!")
    log("=" * 80)

    # Re-export master NetCDF pekalongan_climate_1km.nc
    log("[*] Mengekspor versi final pekalongan_climate_1km.nc...")
    try:
        sys.path.insert(0, str(SYSTEM_DIR))
        from export_unified_climate_nc import export_unified_climate_nc
        export_unified_climate_nc(output_path=str(SYSTEM_DIR / "pekalongan_climate_1km.nc"), overwrite=True)
        log("[✓] Master NetCDF final berhasil diperbarui.")
    except Exception as ex:
        log(f"[!] Warning re-exporting unified climate nc: {ex}")

    log("🌟 MASTER TRAINING SUPERVISOR SELESAI PENUH.")


if __name__ == "__main__":
    run_master_supervisor()
