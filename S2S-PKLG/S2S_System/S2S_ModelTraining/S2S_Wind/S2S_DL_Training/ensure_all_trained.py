#!/usr/bin/env python3
"""
Daemon yang memantau auto_train_remaining (PID 48431).
Setelah PID 48431 selesai, skrip ini memverifikasi seluruh 102 model (3 GCM x 34 Step).
Jika ada model yang belum terlatih (misal JMA Step 2-34), skrip ini langsung melatihnya
hingga seluruh 102 model tuntas 100%.
"""
import os
import sys
import time
import subprocess
import psutil
from pathlib import Path
from datetime import datetime

CURRENT_DIR = Path(__file__).resolve().parent
PYTHON_BIN = sys.executable
LOG_FILE = CURRENT_DIR.parent / "MODEL" / "Model" / "ensure_all_trained.log"

def log(msg):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{now}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def main():
    log("================================================================================")
    log("🛡️ ENSURE-ALL-TRAINED DAEMON STARTED")
    log("================================================================================")

    # Tunggu PID 48431 jika ada
    target_pid = 48431
    if psutil.pid_exists(target_pid):
        log(f"[*] Menunggu PID {target_pid} (auto_train_remaining) selesai...")
        while psutil.pid_exists(target_pid):
            time.sleep(30)
        log(f"[✓] PID {target_pid} telah selesai!")

    # Cek kelengkapan model
    models_dir = CURRENT_DIR.parent / "MODEL" / "Model"
    gcms = ["JMA", "KMA", "ECMWF"]
    missing = []
    for gcm in gcms:
        for s in range(1, 35):
            pth = models_dir / f"srdrn_{gcm}_{s}.pth"
            xlsx = models_dir / f"metrics_{gcm}_{s}.xlsx"
            if not (pth.exists() and xlsx.exists()):
                missing.append((gcm, s))

    log(f"[*] Status Pemeriksaan Model: {102 - len(missing)}/102 model telah tuntas.")
    if missing:
        log(f"[*] Ditemukan {len(missing)} model yang belum selesai. Menjalankan penyelesaian...")
        cmd = [
            PYTHON_BIN, str(CURRENT_DIR / "main.py"),
            "--gcms", "JMA", "KMA", "ECMWF",
            "--start-step", "1",
            "--end-step", "34"
        ]
        log(f"[*] Menjalankan: " + " ".join(cmd))
        subprocess.run(cmd, cwd=str(CURRENT_DIR))
        log("[✓] Penyelesaian model selesai.")
    else:
        log("[✓] Seluruh 102 model (100%) telah lengkap terverifikasi!")

if __name__ == "__main__":
    main()
