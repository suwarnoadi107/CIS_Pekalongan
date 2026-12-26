#!/usr/bin/env python3
"""
watch_and_chain_ecmwf.py
Monitors the active KMA/JMA training pipeline (PID 1621).
Once PID 1621 finishes, it automatically launches train_pipeline_tavg.py --gcms ECMWF
with the improved batch size (BATCH_SIZE_ECMWF = 128) and full 100 ensemble members.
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
LOG_FILE = CURRENT_DIR.parent / "MODEL" / "Model" / "watch_ecmwf_chain.log"

def log(msg):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{now}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def main():
    target_pid = 1621
    log("=" * 80)
    log(f"🛡️ ECMWF CHAIN WATCHER STARTED — Monitoring PID {target_pid} (KMA/JMA pipeline)")
    log("=" * 80)

    # Wait for KMA/JMA pipeline to complete
    while psutil.pid_exists(target_pid):
        try:
            p = psutil.Process(target_pid)
            if p.status() == psutil.STATUS_ZOMBIE:
                break
        except psutil.NoSuchProcess:
            break
        time.sleep(30)

    log(f"[✓] PID {target_pid} (KMA/JMA Pipeline) telah selesai!")
    log("[*] Memulai pelatihan otomatis ECMWF (Full 100 members, BATCH_SIZE=128)...")

    cmd = [
        PYTHON_BIN,
        str(CURRENT_DIR / "train_pipeline_tavg.py"),
        "--gcms", "ECMWF"
    ]

    log("[*] Menjalankan: " + " ".join(cmd))
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    subprocess.run(cmd, cwd=str(CURRENT_DIR), env=env)
    log("[✓] Seluruh pelatihan ECMWF selesai!")

if __name__ == "__main__":
    main()
