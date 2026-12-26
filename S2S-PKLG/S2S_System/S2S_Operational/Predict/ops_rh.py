#!/usr/bin/env python3
"""
================================================================================
💧 S2S_Operational: RH (RELATIVE HUMIDITY) THERMODYNAMIC GENERATOR (HRES)
================================================================================
Menghasilkan produk prakiraan HRES Kelembaban Relatif RH (%) 1 km di Pekalongan:
- Lead step 1 s/d 34 hari
- Menggunakan formulasi termodinamika August-Roche-Magnus dari Tavg dan D2M
- Menyimpan hasil akhir terpusat di: S2S_Operational/Output/RH/rh_operational.zarr
================================================================================
"""

import sys
from pathlib import Path
_ops_root = Path(__file__).resolve().parent.parent
if str(_ops_root) not in sys.path:
    sys.path.insert(0, str(_ops_root))

import os
from datetime import datetime, timedelta
from typing import Optional, List, Union
import numpy as np
import xarray as xr

from config_operational import (
    OUTPUT_RH,
    OUTPUT_TAVG,
    OUTPUT_D2M,
    LEAD_STEPS,
    DEFAULT_GCMS,
)
from zarr_storage import get_master_zarr_path, export_station_csv_from_zarr


def run_ops_rh(
    target_date: Optional[Union[str, datetime]] = None,
    gcms: Optional[List[str]] = None,
    output_dir: Optional[Path] = None
) -> Optional[Path]:
    out_dir = Path(output_dir or OUTPUT_RH)
    out_dir.mkdir(parents=True, exist_ok=True)

    if target_date is None:
        date_dt = datetime.now()
    elif isinstance(target_date, str):
        date_dt = datetime.strptime(target_date.replace("-", "")[:8], "%Y%m%d")
    else:
        date_dt = target_date

    date_str = date_dt.strftime("%Y%m%d")
    print(f"\n[💧 S2S_Operational] Memeriksa Kesiapan HRES RH untuk Tanggal: {date_str}...")

    # 1. Periksa apakah sudah ada arsip tanggal di Master Zarr RH
    master_rh = get_master_zarr_path("rh")
    chk_time = np.datetime64(date_dt.strftime("%Y-%m-%d"))
    if master_rh.exists():
        try:
            ds_chk = xr.open_zarr(master_rh, consolidated=False)
            if chk_time in ds_chk.time.values:
                export_station_csv_from_zarr("rh", reference_dt=date_dt)
                print(f"[✓] Produk operasional HRES RH Zarr & CSV terverifikasi untuk {date_str} di {master_rh.name}")
                return master_rh
        except Exception:
            pass

    # 2. RH membutuhkan produk Tavg dan D2M di Master Zarr masing-masing
    master_tavg = get_master_zarr_path("tavg")
    master_d2m = get_master_zarr_path("d2m")

    has_tavg = False
    has_d2m = False
    if master_tavg.exists():
        try:
            ds_t = xr.open_zarr(master_tavg, consolidated=False)
            has_tavg = chk_time in ds_t.time.values
        except Exception:
            pass

    if master_d2m.exists():
        try:
            ds_d = xr.open_zarr(master_d2m, consolidated=False)
            has_d2m = chk_time in ds_d.time.values
        except Exception:
            pass

    if not (has_tavg and has_d2m):
        missing = []
        if not has_tavg: missing.append("Tavg (Zarr)")
        if not has_d2m: missing.append("D2M (Zarr)")
        print(f"[-] Dilewati: Produk prasyarat ({', '.join(missing)}) belum tersedia di Master Zarr untuk {date_str}. Menolak memproduksi RH dummy/mock!")
        return None

    print(f"[*] Input Tavg dan D2M siap. Menghitung RH via formulasi termodinamika August-Roche-Magnus...")
    from RH.GCM_S2S_RH_Generator.run_rh_generator import generate_s2s_rh_forecast
    out_file = generate_s2s_rh_forecast(target_date=date_dt)
    return out_file
