#!/usr/bin/env python3
"""Main execution script for S2S RH Generator."""

import sys
from pathlib import Path
from datetime import datetime

_ops_dir = str(Path(__file__).resolve().parents[2])
if _ops_dir not in sys.path:
    sys.path.insert(0, _ops_dir)

from RH.GCM_S2S_RH_Generator.run_rh_generator import generate_s2s_rh_forecast

def main():
    print("[*] Menjalankan S2S Operational RH Pipeline...")
    res = generate_s2s_rh_forecast()
    if res:
        print(f"[✓] Pipeline RH selesai: {res}")
    else:
        print("[-] Pipeline RH dilewati (prasyarat belum terpenuhi).")

if __name__ == "__main__":
    main()
