#!/usr/bin/env python3
"""
================================================================================
🌟 UNIFIED S2S CROSS-SYSTEM RUNNER & ORCHESTRATOR (PEKALONGAN 1KM)
================================================================================
Single entry-point coordinating both sub-systems:
1. S2S_Precip : Precipitation & Relative Humidity (AWS + CHIRPS + MSWEP + ERA5 + GCM)
2. S2S_Tavg   : Mean Air Temperature (AWS + MSWX + Continuous Blending + SRDRN Tavg)

Folder Structure:
  S2S_System/
  ├── S2S_Precip/
  ├── S2S_Tavg/
  ├── run_unified_s2s.py
  └── pekalongan_climate_1km.nc

Features:
- Smart Pass-Through: S2S_Precip runs first; S2S_Tavg automatically skips redundant
  downloads for shared datasets (ERA5, GSMaP, DEM, GCM raw files).
- Unified Operational Execution: Concurrent or sequential GCM downscaling for both
  precipitation and temperature.
- Auto-Promotion & Unified Export: Automatically combines corrected variables into
  `pekalongan_climate_1km.nc`.
- System Health Diagnostics: Validates GPU CUDA status, disk storage, NetCDF datasets,
  and model weight files.

Usage:
  python run_unified_s2s.py --mode health
  python run_unified_s2s.py --mode train
  python run_unified_s2s.py --mode ops [--date YYYY-MM-DD] [--parallel] [--skip-pulling]
  python run_unified_s2s.py --mode export-nc
================================================================================
"""

import os
import sys
import time
import argparse
import shutil
import subprocess
from datetime import datetime, date
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT_DIR = Path(__file__).resolve().parent

# Support execution from repository root (/S2S-PKLG/) or wrapper (/S2S-PKLG/S2S_System/)
if (ROOT_DIR / "S2S_Precip").exists():
    SYSTEM_WRAPPER = ROOT_DIR
    PRECIP_DIR = ROOT_DIR / "S2S_Precip"
    TAVG_DIR = ROOT_DIR / "S2S_Tavg"
elif (ROOT_DIR / "S2S_System" / "S2S_Precip").exists():
    SYSTEM_WRAPPER = ROOT_DIR / "S2S_System"
    PRECIP_DIR = SYSTEM_WRAPPER / "S2S_Precip"
    TAVG_DIR = SYSTEM_WRAPPER / "S2S_Tavg"
else:
    SYSTEM_WRAPPER = ROOT_DIR
    PRECIP_DIR = ROOT_DIR / "S2S_Precip"
    TAVG_DIR = ROOT_DIR / "S2S_Tavg"

PYTHON_BIN = sys.executable


def banner(title: str, char: str = "="):
    line = char * 80
    print(f"\n{line}\n{title.center(80)}\n{line}\n")


def check_health():
    """Perform comprehensive cross-system health check."""
    banner("🌟 S2S PEKALONGAN - UNIFIED SYSTEM HEALTH CHECK")
    all_ok = True

    # 1. Environment & Python
    print(f"[*] Python Interpreter : {PYTHON_BIN}")
    print(f"[*] System Wrapper Dir : {SYSTEM_WRAPPER}")
    print(f"[*] Precip Module Dir  : {PRECIP_DIR}")
    print(f"[*] Tavg Module Dir    : {TAVG_DIR}")

    # 2. CUDA GPU Acceleration
    cuda_status = "Not Available (CPU mode)"
    try:
        import torch
        if torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0)
            mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            cuda_status = f"Available: {dev_name} ({mem_gb:.1f} GB VRAM)"
            print(f"[*] CUDA Acceleration  : ✅ {cuda_status}")
        else:
            print(f"[*] CUDA Acceleration  : ⚠️  {cuda_status}")
    except ImportError:
        print("[*] CUDA Acceleration  : ⚠️  PyTorch not installed")

    # 3. Storage Status
    usage = shutil.disk_usage(SYSTEM_WRAPPER)
    free_gb = usage.free / (1024 ** 3)
    free_pct = (usage.free / usage.total) * 100.0
    disk_health = "✅ OK" if free_gb >= 10.0 else "⚠️  LOW"
    print(f"[*] Disk Free Storage  : {disk_health} - {free_gb:.1f} GB ({free_pct:.1f}% free)")

    # 4. CDS API Credentials
    cds_file = Path.home() / ".cdsapirc"
    if cds_file.exists():
        print(f"[*] CDS API Config     : ✅ Found at {cds_file}")
    else:
        print(f"[*] CDS API Config     : ⚠️  Not found in {cds_file}")

    print("-" * 80)
    print("DATASET INTEGRITY:")

    # 5. S2S_Precip Dataset
    precip_nc = PRECIP_DIR / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pekalongan_1km.nc"
    if precip_nc.exists():
        sz = precip_nc.stat().st_size / (1024 ** 2)
        print(f"[*] S2S_Precip 1km NC  : ✅ Found ({sz:.2f} MB) -> {precip_nc.name}")
    else:
        print(f"[*] S2S_Precip 1km NC  : ❌ Missing -> {precip_nc}")
        all_ok = False

    # 6. S2S_Tavg Dataset
    tavg_nc = TAVG_DIR / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pekalongan_1km.nc"
    if tavg_nc.exists():
        sz = tavg_nc.stat().st_size / (1024 ** 2)
        print(f"[*] S2S_Tavg 1km NC    : ✅ Found ({sz:.2f} MB) -> {tavg_nc.name}")
    else:
        print(f"[*] S2S_Tavg 1km NC    : ❌ Missing -> {tavg_nc}")
        all_ok = False

    # 7. Unified Master NetCDF
    cand_nc = [
        SYSTEM_WRAPPER / "pekalongan_climate_1km.nc",
        ROOT_DIR / "pekalongan_climate_1km.nc",
    ]
    unified_nc = next((p for p in cand_nc if p.exists()), cand_nc[0])
    if unified_nc.exists():
        sz = unified_nc.stat().st_size / (1024 ** 2)
        print(f"[*] Master Climate NC  : ✅ Found ({sz:.2f} MB) -> {unified_nc}")
    else:
        print(f"[*] Master Climate NC  : ⚠️  Not generated yet (run export-nc)")

    print("-" * 80)
    print("MODEL WEIGHTS & ARTIFACTS:")

    # Check S2S_Precip models
    precip_models = list((PRECIP_DIR / "MODEL" / "Model").glob("*.pth")) if (PRECIP_DIR / "MODEL" / "Model").exists() else []
    precip_ops_models = list((PRECIP_DIR / "S2S_Ops" / "GCM_S2S_Downscale" / "Model").glob("*.pth")) if (PRECIP_DIR / "S2S_Ops" / "GCM_S2S_Downscale" / "Model").exists() else []
    print(f"[*] S2S_Precip DL Weights: {len(precip_models)} trained, {len(precip_ops_models)} in Ops")

    # Check S2S_Tavg models
    tavg_models = list((TAVG_DIR / "MODEL" / "Model").glob("*.pth")) if (TAVG_DIR / "MODEL" / "Model").exists() else []
    tavg_ops_models = list((TAVG_DIR / "S2S_Ops" / "GCM_S2S_Downscale" / "Model").glob("*.pth")) if (TAVG_DIR / "S2S_Ops" / "GCM_S2S_Downscale" / "Model").exists() else []
    tavg_best_pkl = TAVG_DIR / "Met_ML_Training" / "_2_Tavg_Correction_ML_Model" / "best_model_tavg" / "Ensemble_Tavg_Correction_Model.pkl"
    tavg_best_str = f"✅ Stacking Ensemble PKL found ({tavg_best_pkl.stat().st_size/(1024**2):.1f} MB)" if tavg_best_pkl.exists() else "⚠️  best_model_tavg missing"
    print(f"[*] S2S_Tavg Weights    : {len(tavg_models)} DL models, {len(tavg_ops_models)} in Ops | {tavg_best_str}")

    banner("HEALTH CHECK SUMMARY: " + ("100% OPERATIONAL & READY" if all_ok else "PARTIALLY INITIALIZED"))
    return all_ok


def run_training_pipeline():
    """Execute end-to-end training pipeline coordinating S2S_Precip, S2S_Tavg, and Unified Export."""
    banner("🚀 STARTING UNIFIED S2S TRAINING PIPELINE")
    t0 = time.time()

    # Step 1: Pre-run safe cleanup
    print("\n[Step 1/4] Safe Pre-Execution Cache Cleanup...")
    try:
        sys.path.insert(0, str(PRECIP_DIR))
        from cache_cleaner import clean_pre_execution_cache
        clean_pre_execution_cache(verbose=True, clean_cuda=True)
    except Exception as e:
        print(f"Cache cleaner warning: {e}")

    # Step 2: Run S2S_Precip Training First
    banner("[Step 2/4] Executing S2S_Precip Training Pipeline (Precipitation & RH)")
    cmd_system = [PYTHON_BIN, str(PRECIP_DIR / "master_orchestrator.py")]
    print(f"[*] Running command: {' '.join(cmd_system)}")
    ret_sys = subprocess.run(cmd_system, cwd=str(PRECIP_DIR))
    if ret_sys.returncode != 0:
        print(f"[x] Error: S2S_Precip training exited with code {ret_sys.returncode}")
        return False

    # Step 3: Run S2S_Tavg Training Second (Leveraging Smart Pass-Through)
    banner("[Step 3/4] Executing S2S_Tavg Training Pipeline (Smart Pass-Through)")
    print("[*] S2S_Tavg will automatically detect shared datasets from S2S_Precip and skip duplicate downloads.")
    cmd_tavg = [PYTHON_BIN, str(TAVG_DIR / "master_orchestrator.py")]
    print(f"[*] Running command: {' '.join(cmd_tavg)}")
    ret_tavg = subprocess.run(cmd_tavg, cwd=str(TAVG_DIR))
    if ret_tavg.returncode != 0:
        print(f"[x] Error: S2S_Tavg training exited with code {ret_tavg.returncode}")
        return False

    # Step 4: Generate Unified Multi-Parameter Climate NetCDF
    banner("[Step 4/4] Generating Unified Master NetCDF (pekalongan_climate_1km.nc)")
    export_script = SYSTEM_WRAPPER / "export_unified_climate_nc.py"
    if not export_script.exists():
        export_script = ROOT_DIR / "export_unified_climate_nc.py"
    cmd_export = [PYTHON_BIN, str(export_script)]
    subprocess.run(cmd_export, cwd=str(SYSTEM_WRAPPER), check=True)

    elapsed = time.time() - t0
    banner(f"🎉 UNIFIED TRAINING PIPELINE COMPLETED IN {elapsed/60:.2f} MINUTES")
    return True


def run_ops_pipeline(target_date: str = None, parallel: bool = False, skip_pulling: bool = False):
    """Execute operational forecasting workflow for both precipitation and temperature."""
    banner("⚡ STARTING UNIFIED S2S OPERATIONAL PIPELINE")
    t0 = time.time()

    date_arg = target_date or datetime.now().strftime("%Y-%m-%d")
    print(f"[*] Operational Forecast Date : {date_arg}")
    print(f"[*] Execution Mode            : {'PARALLEL' if parallel else 'SEQUENTIAL'}")
    print(f"[*] Skip CDS Pulling          : {'YES' if skip_pulling else 'NO'}")

    # Step 1: Pre-flight check & cache
    try:
        sys.path.insert(0, str(PRECIP_DIR))
        from cache_cleaner import clean_pre_execution_cache
        clean_pre_execution_cache(verbose=True, clean_cuda=True)
    except Exception:
        pass

    # Step 2: GCM Pulling
    if not skip_pulling:
        banner("[Ops 1/4] GCM S2S Forecast Data Ingestion")
        print("[*] 1. Ingesting GCM S2S for S2S_Precip (CDS API with Exponential Backoff)...")
        cmd_pull_sys = [PYTHON_BIN, str(PRECIP_DIR / "S2S_Ops" / "GCM_S2S_Pulling" / "run_pulling.py")]
        subprocess.run(cmd_pull_sys, cwd=str(PRECIP_DIR / "S2S_Ops"))

        print("[*] 2. Checking S2S_Tavg GCM Ingestion (Smart Cross-Project Pass-Through)...")
        cmd_pull_tavg = [PYTHON_BIN, str(TAVG_DIR / "S2S_Ops" / "GCM_S2S_Pulling" / "run_pulling.py")]
        subprocess.run(cmd_pull_tavg, cwd=str(TAVG_DIR / "S2S_Ops"))
    else:
        print("[*] Skipping GCM Pulling as requested (--skip-pulling).")

    # Step 3: Spatial Downscaling (Precipitation & Temperature)
    banner("[Ops 2/4] Deep Learning Spatial Downscaling (SRDRN)")
    def run_downscale_task(sys_name, script_path, work_dir):
        print(f"[*] Starting Downscale for {sys_name}...")
        cmd = [PYTHON_BIN, str(script_path)]
        res = subprocess.run(cmd, cwd=str(work_dir))
        print(f"[+] Finished Downscale for {sys_name} (Status: {res.returncode})")
        return res.returncode

    task_sys = (
        "S2S_Precip (Precipitation)",
        PRECIP_DIR / "S2S_Ops" / "GCM_S2S_Downscale" / "run_downscale.py",
        PRECIP_DIR / "S2S_Ops"
    )
    task_tavg = (
        "S2S_Tavg (Temperature)",
        TAVG_DIR / "S2S_Ops" / "GCM_S2S_Downscale" / "run_downscale.py",
        TAVG_DIR / "S2S_Ops"
    )

    if parallel:
        with ThreadPoolExecutor(max_workers=2) as executor:
            fut1 = executor.submit(run_downscale_task, *task_sys)
            fut2 = executor.submit(run_downscale_task, *task_tavg)
            fut1.result()
            fut2.result()
    else:
        run_downscale_task(*task_sys)
        run_downscale_task(*task_tavg)

    # Step 4: Probabilistic Product Generation
    banner("[Ops 3/4] Probabilistic & Statistical Product Generation")
    cmd_prod_sys = [PYTHON_BIN, "-c", "from GCM_S2S_Product import create_s2s_product; from datetime import datetime; create_s2s_product(datetime.now())"]
    subprocess.run(cmd_prod_sys, cwd=str(PRECIP_DIR / "S2S_Ops"))

    cmd_prod_tavg = [PYTHON_BIN, "-c", "from GCM_S2S_Product import create_s2s_product; from datetime import datetime; create_s2s_product(datetime.now())"]
    subprocess.run(cmd_prod_tavg, cwd=str(TAVG_DIR / "S2S_Ops"))

    # Step 5: Visualizations
    banner("[Ops 4/4] Automated Spatial Visualizations")
    print("[*] Generating Precipitation Maps...")
    subprocess.run([PYTHON_BIN, str(PRECIP_DIR / "S2S_Ops" / "visualize.py")], cwd=str(PRECIP_DIR / "S2S_Ops"))

    print("[*] Generating Thermal WMO Spectral_r Maps...")
    subprocess.run([PYTHON_BIN, str(TAVG_DIR / "S2S_Ops" / "visualize.py")], cwd=str(TAVG_DIR / "S2S_Ops"))

    elapsed = time.time() - t0
    banner(f"🎉 OPERATIONAL CYCLE COMPLETED IN {elapsed/60:.2f} MINUTES")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Unified S2S Cross-System Runner & Orchestrator for Pekalongan 1km Grid"
    )
    parser.add_argument(
        "--mode",
        choices=["health", "train", "ops", "export-nc"],
        default="health",
        help="Pipeline execution mode: 'health' (default), 'train', 'ops', 'export-nc'"
    )
    parser.add_argument("--check-health", action="store_true", help="Alias for --mode health")
    parser.add_argument("--date", type=str, default=None, help="Target date YYYY-MM-DD for operational cycle")
    parser.add_argument("--parallel", action="store_true", help="Run operational downscaling in parallel")
    parser.add_argument("--skip-pulling", action="store_true", help="Skip GCM data pulling in ops mode")

    args = parser.parse_args()

    if args.check_health or args.mode == "health":
        check_health()
    elif args.mode == "train":
        run_training_pipeline()
    elif args.mode == "ops":
        run_ops_pipeline(target_date=args.date, parallel=args.parallel, skip_pulling=args.skip_pulling)
    elif args.mode == "export-nc":
        banner("🌍 EXPORTING UNIFIED CLIMATE NETCDF")
        export_script = SYSTEM_WRAPPER / "export_unified_climate_nc.py"
        if not export_script.exists():
            export_script = ROOT_DIR / "export_unified_climate_nc.py"
        cmd_export = [PYTHON_BIN, str(export_script)]
        subprocess.run(cmd_export, cwd=str(SYSTEM_WRAPPER), check=True)


if __name__ == "__main__":
    main()
