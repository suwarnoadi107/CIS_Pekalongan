#!/usr/bin/env python3
"""
================================================================================
🌟 S2S PEKALONGAN - MASTER SEQUENTIAL DEEP LEARNING SUPERVISOR (ROOT ENTRYPOINT)
================================================================================
Entrypoint yang meneruskan ke S2S_ModelTraining/train_sequential_s2s_master.py.
================================================================================
"""

import os
import sys
import subprocess
from pathlib import Path

SYSTEM_DIR = Path(__file__).resolve().parent
TARGET_SCRIPT = SYSTEM_DIR / "S2S_ModelTraining" / "train_sequential_s2s_master.py"

if __name__ == "__main__":
    _CLIMATE_PY = Path(os.environ.get("PYTHON_BIN", "")) if os.environ.get("PYTHON_BIN") else (Path(os.environ["CONDA_PREFIX"]) / "bin" / "python" if os.environ.get("CONDA_PREFIX") else Path.home() / "miniconda3" / "envs" / "climate_pekal" / "bin" / "python")
    py_bin = str(_CLIMATE_PY) if _CLIMATE_PY.exists() else sys.executable
    if TARGET_SCRIPT.exists():
        subprocess.run([py_bin, str(TARGET_SCRIPT)] + sys.argv[1:])
    else:
        print(f"Error: {TARGET_SCRIPT} not found!")
        sys.exit(1)
