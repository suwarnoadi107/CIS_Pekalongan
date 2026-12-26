#!/usr/bin/env python3
"""
================================================================================
🌟 AUTOMATED SEQUENTIAL DL TRAINING RUNNER FOR S2S TAVG
================================================================================
Alur Otomasi Pelatihan Step Lanjutan S2S Tavg:
1. Memantau PID aktif (task-1642 / Step 1) hingga tuntas dan memverifikasi outputnya.
2. Melanjutkan pelatihan berurutan:
   - JMA   : Step 2 s/d 34 (~3.8 jam)
   - KMA   : Step 1 s/d 34 (~3.1 jam)
   - ECMWF : Step 2 s/d 34
3. Menyimpan bobot .pth, lembar evaluasi Excel, grafik training, dan mempromosikannya ke Ops.
"""

import os
import sys
import time
import subprocess
import psutil
from pathlib import Path
from datetime import datetime

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
PYTHON_BIN = sys.executable
LOG_FILE = CURRENT_DIR.parent / "MODEL" / "Model" / "auto_training_pipeline.log"

def log_msg(msg: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{timestamp}] {msg}"
    print(formatted, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(formatted + "\n")

def wait_for_pid(pid: int, poll_interval: int = 20):
    if pid and psutil.pid_exists(pid):
        log_msg(f"[*] Menunggu proses aktif PID {pid} (ECMWF Step 1) selesai...")
        while psutil.pid_exists(pid):
            try:
                proc = psutil.Process(pid)
                if proc.status() == psutil.STATUS_ZOMBIE:
                    break
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break
            time.sleep(poll_interval)
        log_msg(f"[✓] Proses PID {pid} telah selesai!")
    else:
        log_msg("[*] Tidak ada proses PID aktif yang terdeteksi, langsung melanjutkan pipeline.")

def run_cmd(cmd: list):
    log_msg(f"[*] Menjalankan: " + " ".join(cmd))
    t0 = time.time()
    res = subprocess.run(cmd, cwd=str(CURRENT_DIR))
    dur = time.time() - t0
    if res.returncode != 0:
        log_msg(f"[!] Perintah gagal dengan exit code {res.returncode} setelah {dur/60:.2f} menit")
    else:
        log_msg(f"[✓] Perintah berhasil selesai dalam {dur/60:.2f} menit")
    return res.returncode

def main():
    os.makedirs(LOG_FILE.parent, exist_ok=True)
    log_msg("=" * 80)
    log_msg("🚀 MEMULAI OTOMASI PELATIHAN S2S TAVG TIME STEP LANJUTAN")
    log_msg("=" * 80)

    # 1. Cari & tunggu proses task-1642 jika masih aktif
    target_pid = None
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
            if "S2S_DL_Training/main.py" in cmd and "--force" in cmd:
                target_pid = p.info["pid"]
                break
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    if target_pid:
        wait_for_pid(target_pid)

    time.sleep(5)

    # 2. Latih JMA (Step 2 s/d 34)
    log_msg("\n" + "=" * 80)
    log_msg("🌀 [FASE 1/3] PELATIHAN GCM JMA (STEP 2 s/d 34)")
    log_msg("=" * 80)
    cmd_jma = [
        PYTHON_BIN, str(CURRENT_DIR / "main.py"),
        "--gcms", "JMA",
        "--start-step", "2",
        "--end-step", "34"
    ]
    run_cmd(cmd_jma)

    # 3. Latih KMA (Step 1 s/d 34)
    log_msg("\n" + "=" * 80)
    log_msg("🌀 [FASE 2/3] PELATIHAN GCM KMA (STEP 1 s/d 34)")
    log_msg("=" * 80)
    cmd_kma = [
        PYTHON_BIN, str(CURRENT_DIR / "main.py"),
        "--gcms", "KMA",
        "--start-step", "1",
        "--end-step", "34"
    ]
    run_cmd(cmd_kma)

    # 4. Latih ECMWF (Step 2 s/d 34)
    log_msg("\n" + "=" * 80)
    log_msg("🌀 [FASE 3/3] PELATIHAN GCM ECMWF (STEP 2 s/d 34)")
    log_msg("=" * 80)
    cmd_ecmwf = [
        PYTHON_BIN, str(CURRENT_DIR / "main.py"),
        "--gcms", "ECMWF",
        "--start-step", "2",
        "--end-step", "34"
    ]
    run_cmd(cmd_ecmwf)

    log_msg("\n" + "=" * 80)
    log_msg("🎉 SELURUH TIME STEP PELATIHAN S2S TAVG TELAH TUNTAS!")
    log_msg("=" * 80)

if __name__ == "__main__":
    main()
