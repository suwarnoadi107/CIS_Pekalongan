#!/usr/bin/env python3
"""
================================================================================
🌟 S2S PEKALONGAN - MASTER S2S_RH PRODUCTION SYSTEM ORCHESTRATOR
================================================================================
Orchestrator for Relative Humidity (RH) sub-system:
- Manages RH Machine Learning Bias Correction (Stacking Regressor + MLP)
- Manages high-resolution grid dataset updates (pklg_rh_corrected.parquet)
- Operates thermodynamic S2S RH prediction generator from S2S Tavg & S2S D2M
================================================================================
"""

import os
import sys
import time
import logging
import argparse
from datetime import datetime, date
from pathlib import Path
from typing import Optional, List, Dict, Any, Union

MODULE_DIR = Path(__file__).resolve().parent
SYSTEM_WRAPPER = MODULE_DIR.parent
ML_TRAIN_DIR = MODULE_DIR / "Met_ML_Training" / "_1_RH_Correction_ML_Model"
DATASET_NEW_DIR = MODULE_DIR / "Met_ML_Training" / "_DATASET_NEW"
PKLG_DATA_DIR = DATASET_NEW_DIR / "_PKLG_DATA"
LOGS_DIR = MODULE_DIR / "logs"

for p in [str(MODULE_DIR), str(ML_TRAIN_DIR), str(SYSTEM_WRAPPER)]:
    if p not in sys.path:
        sys.path.insert(0, p)


class RHSystemOrchestrator:
    """Production orchestrator for S2S Relative Humidity (RH) sub-module."""

    def __init__(
        self,
        skip_selection: bool = True,
        tune_hyperparameters: bool = False,
    ):
        self.skip_selection = skip_selection
        self.tune_hyperparameters = tune_hyperparameters

        self.setup_logging()

    def setup_logging(self):
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_file = LOGS_DIR / f"s2s_rh_pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[
                logging.FileHandler(log_file, encoding="utf-8"),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.log_file = log_file

    def run_stage_rh_correction_ml(self) -> Dict[str, Any]:
        """Train or evaluate RH Machine Learning bias correction model."""
        print("\n" + "=" * 80)
        print("💧 S2S_RH: RELATIVE HUMIDITY BIAS CORRECTION MACHINE LEARNING PIPELINE")
        print("=" * 80)

        results = {}
        try:
            from Met_ML_Training._1_RH_Correction_ML_Model.main import run_pipeline as run_rh_ml_pipeline
            from Met_ML_Training._1_RH_Correction_ML_Model.model_config import (
                DEFAULT_DATA_PATH as RH_DATA_PATH,
                MODEL_RESULT_FOLDER as RH_OUT_DIR
            )

            eval_df = run_rh_ml_pipeline(
                data_path=RH_DATA_PATH,
                output_dir=RH_OUT_DIR,
                tune_hyperparameters=self.tune_hyperparameters,
                skip_selection=self.skip_selection,
                compare_versions=True
            )
            results["evaluation_rows"] = len(eval_df) if eval_df is not None else 0
            print("[✓] S2S_RH ML Pipeline finished successfully.")
            return results
        except Exception as e:
            logging.error(f"S2S_RH ML failed: {e}", exc_info=True)
            print(f"[!] ERROR in S2S_RH ML: {e}")
            raise e

    def run_stage_operational_rh(self) -> Dict[str, Any]:
        """Generate operational S2S RH forecast using thermodynamic formula."""
        print("\n" + "=" * 80)
        print("⚡ S2S_RH: OPERATIONAL S2S RELATIVE HUMIDITY FORECAST GENERATOR")
        print("=" * 80)
        try:
            ops_root = SYSTEM_WRAPPER.parent / "S2S_Operational"
            if str(ops_root) not in sys.path:
                sys.path.insert(0, str(ops_root))
            from ops_rh import run_ops_rh
            out_file = run_ops_rh()
            return {"status": "SUCCESS", "output": str(out_file) if out_file else None}
        except Exception as e:
            print(f"[*] Warning generating operational RH: {e}")
            return {"status": "SKIPPED", "error": str(e)}

    def check_health(self) -> bool:
        """Validate S2S_RH datasets and model artifacts."""
        print("\n" + "=" * 80)
        print("🏥 S2S_RH SYSTEM HEALTH CHECK")
        print("=" * 80)
        best_model_dir = ML_TRAIN_DIR / "best_model_rh"
        pkls = list(best_model_dir.glob("*.pkl")) if best_model_dir.exists() else []
        print(f"[*] Best Model Artifacts: {'✅ Found' if pkls else '⚠️ Missing'} ({len(pkls)} PKL(s)) in best_model_rh/")

        rh_pq = PKLG_DATA_DIR / "pklg_rh_corrected.parquet"
        print(f"[*] High-Res RH Parquet : {'✅ Found' if rh_pq.exists() else '❌ Missing'} ({rh_pq.name})")
        return True

    def run_all(self):
        t0 = time.time()
        print("\n" + "=" * 80)
        print("🚀 STARTING COMPLETE S2S_RH SUB-SYSTEM PIPELINE")
        print("=" * 80)
        self.check_health()
        self.run_stage_rh_correction_ml()
        self.run_stage_operational_rh()
        print(f"\n[✓] S2S_RH Pipeline finished in {time.time() - t0:.2f}s")


def main():
    parser = argparse.ArgumentParser(description="Master S2S_RH Production Orchestrator")
    parser.add_argument("--stage", type=str, default="all", help="Stage to execute")
    parser.add_argument("--start-date", type=str, default=None, help="Start date override (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="End date override (YYYY-MM-DD)")
    parser.add_argument("--skip-dl", action="store_true", help="Compatibility flag (RH uses thermodynamic derivation)")
    parser.add_argument("--skip-selection", action="store_true", help="Skip base model selection and use promoted best model")
    parser.add_argument("--tune", action="store_true", help="Tune hyperparameters")
    parser.add_argument("--force-re-retrieve", action="store_true", help="Compatibility flag")
    parser.add_argument("--check-health", action="store_true", help="Run health check only")
    args = parser.parse_args()

    orch = RHSystemOrchestrator(
        skip_selection=args.skip_selection,
        tune_hyperparameters=args.tune
    )
    if args.check_health:
        orch.check_health()
    else:
        orch.run_all()


if __name__ == "__main__":
    main()
