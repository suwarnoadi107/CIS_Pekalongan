#!/usr/bin/env python3
"""
check_training_status.py
-------------------------
Memeriksa status kemajuan pelatihan model Deep Learning S2S Pekalongan
untuk seluruh 8 parameter meteorologi (Precip, Tavg, Tmin, Tmax, D2M, RH, SSRD, Wind)
dan status proses latar belakang (GPU, PID, CPU, VRAM).
"""

import os
import sys
import json
import subprocess
from pathlib import Path
from datetime import datetime

SYSTEM_ROOT = Path(__file__).resolve().parent
TRAINING_DIR = SYSTEM_ROOT / "S2S_ModelTraining"

SUBSYSTEMS = [
    ("Precip", "Curah Hujan"),
    ("Tavg",   "Suhu Rata-rata"),
    ("Tmin",   "Suhu Minimum"),
    ("Tmax",   "Suhu Maksimum"),
    ("D2M",    "Titik Embun"),
    ("RH",     "Kelembaban Relatif"),
    ("SSRD",   "Radiasi Surya"),
    ("Wind",   "Kecepatan Angin"),
]

GCMS = ["KMA", "JMA", "ECMWF"]


def get_gpu_info():
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().split(",")]
            if len(parts) >= 5:
                return f"{parts[0]} | Suhu: {parts[1]}°C | GPU Util: {parts[2]}% | VRAM: {parts[3]}MB / {parts[4]}MB"
    except Exception:
        pass
    return "GPU info tidak tersedia atau nvidia-smi timeout"


def get_active_training_processes():
    processes = []
    try:
        res = subprocess.run(
            ["ps", "-eo", "pid,user,%cpu,%mem,etime,cmd"],
            capture_output=True, text=True
        )
        if res.returncode == 0:
            for line in res.stdout.strip().split("\n")[1:]:
                if any(k in line for k in ["train_pipeline", "train_sequential", "main.py"]) and "grep" not in line and "check_training_status" not in line:
                    parts = line.strip().split(None, 5)
                    if len(parts) >= 6:
                        processes.append({
                            "pid": parts[0],
                            "user": parts[1],
                            "cpu": parts[2],
                            "mem": parts[3],
                            "etime": parts[4],
                            "cmd": parts[5]
                        })
    except Exception:
        pass
    return processes


def count_models_for_sub(var_name):
    model_dir = TRAINING_DIR / f"S2S_{var_name}" / "MODEL" / "Model"
    if not model_dir.exists():
        model_dir = TRAINING_DIR / var_name / "MODEL" / "Model"

    counts = {gcm: 0 for gcm in GCMS}
    missing_steps = {gcm: [] for gcm in GCMS}

    if model_dir.exists():
        for gcm in GCMS:
            for s in range(1, 35):
                pth = model_dir / f"srdrn_{gcm}_{s}.pth"
                xlsx = model_dir / f"metrics_{gcm}_{s}.xlsx"
                if pth.exists() and not pth.is_symlink() and pth.stat().st_size > 1000 and xlsx.exists() and not xlsx.is_symlink() and xlsx.stat().st_size > 1000:
                    counts[gcm] += 1
                else:
                    missing_steps[gcm].append(s)

    return counts, missing_steps


def print_status():
    print("=" * 80)
    print("📊 S2S PEKALONGAN - STATUS PELATIHAN MODEL DEEP LEARNING (8 PARAMETER)")
    print(f"   Waktu Pengecekan : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   Hardware GPU     : {get_gpu_info()}")
    print("=" * 80)

    # 1. Cycle Lock info
    lock_file = SYSTEM_ROOT / "training_cycle_lock.json"
    if lock_file.exists():
        try:
            with open(lock_file, "r", encoding="utf-8") as f:
                lock = json.load(f)
            print(f"🔒 Siklus Terkunci : {lock.get('cycle_id')} ({lock.get('cycle_name')})")
            print(f"   Cutoff Date     : {lock.get('cutoff_date')} | Status Siklus: {lock.get('status')}")
            print(f"   Selesai Penuh   : {lock.get('completed_subsystems', [])}")
        except Exception:
            pass
    print("-" * 80)

    # 2. Table of progress
    header = f"{'No':<3} | {'Parameter':<10} | {'Deskripsi':<18} | {'KMA':<8} | {'JMA':<8} | {'ECMWF':<8} | {'Total':<14} | {'Status':<10}"
    print(header)
    print("-" * 80)

    total_models_all = 0
    total_target_all = len(SUBSYSTEMS) * 3 * 34  # 8 * 102 = 816

    next_to_train = None

    for idx, (var, desc) in enumerate(SUBSYSTEMS, start=1):
        counts, missing = count_models_for_sub(var)
        tot_var = sum(counts.values())
        total_models_all += tot_var
        pct = (tot_var / 102.0) * 100.0

        if tot_var == 102:
            status_str = "✅ SELESAI"
        elif tot_var > 0:
            status_str = f"⏳ IN PROGRESS ({tot_var}/102)"
            if next_to_train is None:
                next_to_train = (var, missing)
        else:
            status_str = "⏹️ BELUM MULAI"
            if next_to_train is None:
                next_to_train = (var, missing)

        row = f"{idx:<3} | {var:<10} | {desc:<18} | {counts['KMA']:>2}/34     | {counts['JMA']:>2}/34     | {counts['ECMWF']:>2}/34     | {tot_var:>3}/102 ({pct:4.1f}%) | {status_str}"
        print(row)

    print("-" * 80)
    total_pct = (total_models_all / total_target_all) * 100.0
    print(f"TOTAL AKUMULATIF : {total_models_all} / {total_target_all} Model Selesai ({total_pct:5.2f}%)")
    print("=" * 80)

    if next_to_train:
        var_next, missing_map = next_to_train
        print(f"🎯 PRIORITAS SELANJUTNYA: {var_next}")
        for gcm, steps in missing_map.items():
            if steps:
                step_str = f"Step {steps[0]} s/d {steps[-1]}" if len(steps) > 1 else f"Step {steps[0]}"
                print(f"   - {gcm}: {len(steps)} step tersisa ({step_str})")
        print("-" * 80)

    # 3. Active Processes
    procs = get_active_training_processes()
    if procs:
        print(f"🔥 PROSES TRAINING AKTIF ({len(procs)} proses berjalan):")
        for p in procs:
            cmd_short = p['cmd']
            if len(cmd_short) > 75:
                cmd_short = cmd_short[:72] + "..."
            print(f"   PID {p['pid']} | CPU {p['cpu']}% | MEM {p['mem']}% | Aktif: {p['etime']} | Cmd: {cmd_short}")
    else:
        print("💤 PROSES TRAINING: Tidak ada proses pelatihan aktif saat ini (IDLE).")

    print("=" * 80)


if __name__ == "__main__":
    print_status()
