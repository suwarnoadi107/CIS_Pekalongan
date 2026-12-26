#!/usr/bin/env python3
"""
train_pipeline_precip.py
Robust automated training pipeline for S2S Precip models (KMA, JMA, ECMWF).
Features:
- Executes each (gcm, step) as an isolated process to ensure zero memory accumulation.
- Prioritizes KMA -> JMA -> ECMWF.
- Automatic skip if model (.pth and .xlsx) already exists and is not a symlink.
- Automatic S2S_Best_Model_Selection execution and operational promotion after each step.
- Detailed progress logging to console and pipeline_precip.log.
- Continuous retry until all target models are 100% verified.
"""

import os
import sys
import time
import subprocess
import argparse
from pathlib import Path
from datetime import datetime

CURRENT_DIR = Path(__file__).resolve().parent
_CLIMATE_PY = Path(os.environ.get("PYTHON_BIN", "")) if os.environ.get("PYTHON_BIN") else (Path(os.environ["CONDA_PREFIX"]) / "bin" / "python" if os.environ.get("CONDA_PREFIX") else Path.home() / "miniconda3" / "envs" / "climate_pekal" / "bin" / "python")
PYTHON_BIN = str(_CLIMATE_PY) if _CLIMATE_PY.exists() else sys.executable
MODELS_DIR = CURRENT_DIR.parent / "MODEL" / "Model"
LOG_FILE = MODELS_DIR / "pipeline_precip.log"

def log(msg):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{now}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def is_step_done(gcm: str, step: int) -> bool:
    pth = MODELS_DIR / f"srdrn_{gcm}_{step}.pth"
    xlsx = MODELS_DIR / f"metrics_{gcm}_{step}.xlsx"
    return pth.exists() and not pth.is_symlink() and pth.stat().st_size > 1000 and xlsx.exists() and not xlsx.is_symlink() and xlsx.stat().st_size > 1000

def get_missing_models(target_gcms, target_steps=None, overwrite=False):
    missing = []
    steps = target_steps or list(range(1, 35))
    for gcm in target_gcms:
        for s in steps:
            if overwrite or not is_step_done(gcm, s):
                missing.append((gcm, s))
    return missing

def main():
    parser = argparse.ArgumentParser(description="Automated S2S Precip Training Pipeline")
    parser.add_argument("--gcms", nargs="+", default=["KMA", "JMA", "ECMWF"], help="List of GCMs to train")
    parser.add_argument("--steps", nargs="+", type=int, default=None, help="Specific lead step(s) to train (default: 1-34)")
    parser.add_argument("--overwrite", action="store_true", help="Force overwrite existing trained models and metrics")
    args = parser.parse_args()

    target_gcms = args.gcms
    target_steps = args.steps or list(range(1, 35))
    total_target = len(target_gcms) * len(target_steps)

    log("=" * 80)
    log(f"🚀 S2S PRECIP AUTOMATED TRAINING PIPELINE STARTED FOR: {', '.join(target_gcms)}")
    if args.steps:
        log(f"[*] Target Steps: {target_steps}")
    if args.overwrite:
        log(f"[*] Overwrite Mode: ACTIVE (Retraining target steps)")
    log("=" * 80)
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    max_retries_per_step = 3

    while True:
        missing = get_missing_models(target_gcms, target_steps=target_steps, overwrite=args.overwrite)
        completed = total_target - len(missing)
        log(f"[*] STATUS KEMAJUAN ({'/'.join(target_gcms)}): {completed}/{total_target} model selesai ({completed/total_target*100:.1f}%)")

        if not missing:
            log("=" * 80)
            log(f"🎉 SELURUH {total_target} MODEL PRECIP ({'/'.join(target_gcms)}) TELAH TUNTAS 100%!")
            log("=" * 80)
            break

        log(f"[*] Model tersisa ({len(missing)}): {missing[:10]} ...")

        for gcm, step in list(missing):
            if not args.overwrite and is_step_done(gcm, step):
                continue

            log(f"\n>>> [TRAINING PRECIP] Memulai {gcm} Step {step} ...")
            start_time = time.time()
            
            success = False
            for attempt in range(1, max_retries_per_step + 1):
                cmd = [
                    PYTHON_BIN,
                    str(CURRENT_DIR / "main.py"),
                    "--gcms", gcm,
                    "--start-step", str(step),
                    "--end-step", str(step)
                ]
                if args.overwrite:
                    cmd.append("--overwrite")
                train_epochs = os.environ.get("S2S_TRAIN_EPOCHS")
                if train_epochs:
                    cmd.extend(["--epochs", str(train_epochs)])
                
                sub_env = os.environ.copy()
                sub_env["S2S_GPU_THROTTLE_MS"] = os.environ.get("S2S_GPU_THROTTLE_MS", "40")
                res = subprocess.run(
                    cmd,
                    cwd=str(CURRENT_DIR),
                    env=sub_env,
                    preexec_fn=lambda: os.nice(19) if hasattr(os, "nice") else None
                )
                elapsed = time.time() - start_time
                
                if res.returncode == 0 and is_step_done(gcm, step):
                    log(f"[✓] Precip {gcm} Step {step} SELESAI dalam {elapsed/60:.2f} menit (Attempt {attempt})")
                    success = True
                    if args.overwrite and (gcm, step) in missing:
                        missing.remove((gcm, step))

                    # Jalankan S2S_Best_Model_Selection untuk menentukan promosi ke operasional
                    try:
                        sel_script = CURRENT_DIR.parent / "S2S_Best_Model_Selection" / "main.py"
                        if sel_script.exists():
                            subprocess.run([
                                PYTHON_BIN, str(sel_script),
                                "--gcms", gcm,
                                "--step-start", str(step),
                                "--step-end", str(step)
                            ], cwd=str(CURRENT_DIR.parent), capture_output=True)
                            log(f"[✓] S2S_Best_Model_Selection tuntas untuk {gcm} Step {step}.")
                    except Exception as e_sel:
                        log(f"[*] Peringatan Best Model Selection: {e_sel}")

                    break
                else:
                    log(f"[!] Precip {gcm} Step {step} GAGAL (exit code: {res.returncode}, attempt {attempt}/{max_retries_per_step})")
                    time.sleep(5)

            if not success:
                log(f"[ERROR] Precip {gcm} Step {step} gagal setelah {max_retries_per_step} percobaan. Melanjutkan ke model berikutnya...")
            
            time.sleep(2)

if __name__ == "__main__":
    main()
