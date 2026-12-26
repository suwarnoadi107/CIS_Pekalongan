#!/usr/bin/env python3
"""
================================================================================
🌟 S2S PEKALONGAN - MASTER S2S_D2M PRODUCTION SYSTEM ORCHESTRATOR
================================================================================
Orchestrator for 2m Dew Point Temperature (D2M) sub-system:
- Connects GCM S2S native raw D2M Zarr stores (ECMWF, JMA, KMA)
- Uses high-resolution ground truth d2m_corr (1km) from pekalongan_climate_1km.nc
- Super-Resolution Deep Residual Network (SRDRN) training & evaluation
- Operational forecasting downscaling
================================================================================
"""

import os
import sys
import time
import logging
import argparse
from datetime import datetime, date
from pathlib import Path
from typing import Optional, List, Dict, Any, Union, Tuple

MODULE_DIR = Path(__file__).resolve().parent
SYSTEM_WRAPPER = MODULE_DIR.parent
DL_TRAIN_DIR = MODULE_DIR / "S2S_DL_Training"
MODEL_DIR = MODULE_DIR / "MODEL"
DATASET_NEW_DIR = MODULE_DIR / "Met_ML_Training" / "_DATASET_NEW"
PKLG_DATA_DIR = DATASET_NEW_DIR / "_PKLG_DATA"
LOGS_DIR = MODULE_DIR / "logs"

for p in [str(MODULE_DIR), str(DL_TRAIN_DIR), str(SYSTEM_WRAPPER)]:
    if p not in sys.path:
        sys.path.insert(0, p)


class D2MSystemOrchestrator:
    """Production orchestrator for S2S Dew Point (D2M) sub-module."""

    def __init__(
        self,
        dl_gcms: Optional[List[str]] = None,
        dl_step_range: Optional[Tuple[int, int]] = None,
        dl_epochs: Optional[int] = None,
        dl_patience: Optional[int] = None,
        skip_dl: bool = False,
    ):
        self.dl_gcms = dl_gcms or ["KMA", "JMA", "ECMWF"]
        self.dl_step_range = dl_step_range or (1, 34)
        self.dl_epochs = dl_epochs
        self.dl_patience = dl_patience
        self.skip_dl = skip_dl

        self.setup_logging()

    def setup_logging(self):
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_file = LOGS_DIR / f"s2s_d2m_pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[
                logging.FileHandler(log_file, encoding="utf-8"),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.log_file = log_file

    def run_dl_training(self) -> Dict[str, Any]:
        """Train SRDRN super-resolution deep learning model for D2M."""
        print("\n" + "=" * 80)
        print("🧠 S2S_D2M: DEEP LEARNING SUPER-RESOLUTION TRAINING (SRDRN D2M)")
        print("=" * 80)
        if self.skip_dl:
            print("[✓] S2S_D2M DL Training Skipped (--skip-dl).")
            return {"status": "SKIPPED"}

        try:
            import subprocess
            _climate_py = Path(os.environ.get("PYTHON_BIN", "")) if os.environ.get("PYTHON_BIN") else (Path(os.environ["CONDA_PREFIX"]) / "bin" / "python" if os.environ.get("CONDA_PREFIX") else Path.home() / "miniconda3" / "envs" / "climate_pekal" / "bin" / "python")
            py_bin = str(_climate_py) if _climate_py.exists() else sys.executable
            pipeline_script = DL_TRAIN_DIR / "train_pipeline_d2m.py"
            gcms_upper = [g.upper() for g in self.dl_gcms]
            steps_list = [str(s) for s in range(self.dl_step_range[0], self.dl_step_range[1] + 1)]

            print(f"[*] Target GCM Models    : {', '.join(gcms_upper)}")
            print(f"[*] Timestep Step Range  : {self.dl_step_range[0]} s/d {self.dl_step_range[1]}")
            print(f"[*] Max Epochs Override  : {self.dl_epochs or os.environ.get('S2S_TRAIN_EPOCHS', '1000')}")

            if pipeline_script.exists():
                sub_env = os.environ.copy()
                if self.dl_epochs is not None:
                    sub_env["S2S_TRAIN_EPOCHS"] = str(self.dl_epochs)
                cmd = [py_bin, str(pipeline_script), "--gcms", *gcms_upper, "--steps", *steps_list]
                ret = subprocess.run(cmd, cwd=str(DL_TRAIN_DIR), env=sub_env)
                if ret.returncode != 0:
                    raise RuntimeError(f"train_pipeline_d2m.py exited with code {ret.returncode}")
            else:
                from S2S_DL_Training.main import main as run_dl_training_pipeline
                run_dl_training_pipeline(
                    gcm_list=self.dl_gcms,
                    step_range=self.dl_step_range,
                    epochs=self.dl_epochs,
                    patience=self.dl_patience
                )
            print("[✓] S2S_D2M DL Training Completed successfully.")
            return {"status": "SUCCESS"}
        except Exception as e:
            logging.error(f"S2S_D2M DL Training failed: {e}", exc_info=True)
            print(f"[!] ERROR in S2S_D2M DL Training: {e}")
            raise e

    def check_health(self) -> bool:
        """Validate D2M environment, ground truth, and Zarr stores."""
        print("\n" + "=" * 80)
        print("🏥 S2S_D2M SYSTEM HEALTH CHECK")
        print("=" * 80)
        nc_gt = PKLG_DATA_DIR / "pekalongan_1km.nc"
        if not nc_gt.exists():
            nc_gt = SYSTEM_WRAPPER / "pekalongan_climate_1km.nc"
        print(f"[*] Ground Truth NetCDF : {'✅ Found' if nc_gt.exists() else '❌ Missing'} ({nc_gt})")

        pq_gt = PKLG_DATA_DIR / "pklg_d2m_corrected.parquet"
        print(f"[*] Ground Truth Parquet: {'✅ Found' if pq_gt.exists() else '❌ Missing'} ({pq_gt.name})")

        models_count = len(list((MODEL_DIR / "Model").glob("*.pth"))) if (MODEL_DIR / "Model").exists() else 0
        print(f"[*] D2M Trained Models  : {models_count} PTH weight file(s) in MODEL/Model/")
        return True

    def run_all(self):
        t0 = time.time()
        print("\n" + "=" * 80)
        print("🚀 STARTING COMPLETE S2S_D2M SUB-SYSTEM PIPELINE")
        print("=" * 80)
        self.check_health()
        self.run_dl_training()
        print(f"\n[✓] S2S_D2M Pipeline finished in {time.time() - t0:.2f}s")


def main():
    parser = argparse.ArgumentParser(description="Master S2S_D2M Production Orchestrator")
    parser.add_argument("--stage", type=str, default="all", help="Stage to execute")
    parser.add_argument("--start-date", type=str, default=None, help="Start date override (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="End date override (YYYY-MM-DD)")
    parser.add_argument("--skip-dl", action="store_true", help="Skip Deep Learning SRDRN training")
    parser.add_argument("--dl-gcms", nargs="+", default=None, help="Target GCM models (KMA JMA ECMWF)")
    parser.add_argument("--dl-start-step", type=int, default=1, help="Start lead step (1)")
    parser.add_argument("--dl-end-step", type=int, default=34, help="End lead step (34)")
    parser.add_argument("--dl-epochs", type=int, default=None, help="Epochs override")
    parser.add_argument("--dl-patience", type=int, default=None, help="Patience override")
    parser.add_argument("--force-re-retrieve", action="store_true", help="Force re-retrieval compatibility flag")
    parser.add_argument("--check-health", action="store_true", help="Run health check only")
    args = parser.parse_args()

    orch = D2MSystemOrchestrator(
        dl_gcms=args.dl_gcms,
        dl_step_range=(args.dl_start_step, args.dl_end_step),
        dl_epochs=args.dl_epochs,
        dl_patience=args.dl_patience,
        skip_dl=args.skip_dl
    )
    if args.check_health:
        orch.check_health()
    else:
        orch.run_all()


if __name__ == "__main__":
    main()
