#!/usr/bin/env python3
"""
================================================================================
❄️ S2S_Operational: TMIN (MINIMUM TEMPERATURE) OPERATIONAL DOWNSCALING (HRES)
================================================================================
Menghasilkan produk prakiraan HRES Suhu Minimum Tmin (°C) 1 km di Pekalongan:
- Lead step 1 s/d 34 hari
- Multi-Model Ensemble (ECMWF, JMA, KMA)
- Hanya memproduksi Master Zarr jika bobot model SRDRN (.pth) riil telah selesai dilatih!
- Menyimpan hasil akhir terpusat di: S2S_Operational/Output/Tmin/
================================================================================
"""

import os
import sys
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, List, Union

_predict_dir = Path(__file__).resolve().parent
_ops_root = _predict_dir.parent
for _p in [str(_ops_root), str(_predict_dir)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import xarray as xr

from config_operational import (
    OUTPUT_TMIN,
    MODELS_ROOT,
    LEAD_STEPS,
    DEFAULT_GCMS,
)
from zarr_storage import get_master_zarr_path, export_station_csv_from_zarr


def get_available_models(model_dir: Path, target_gcms: List[str]) -> dict:
    """Memeriksa ketersediaan bobot model terlatih asli."""
    available = {}
    if not model_dir.exists():
        for gcm in target_gcms:
            available[gcm] = []
        return available
    existing_files = set(os.listdir(model_dir))
    for gcm in target_gcms:
        steps_found = []
        for s in range(1, LEAD_STEPS + 1):
            fname = f"srdrn_{gcm}_{s}.pth"
            if fname in existing_files:
                steps_found.append(s)
        available[gcm] = steps_found
    return available


def run_ops_tmin(
    target_date: Optional[Union[str, datetime]] = None,
    gcms: Optional[List[str]] = None,
    output_dir: Optional[Path] = None
) -> Optional[Path]:
    target_gcms = gcms or DEFAULT_GCMS
    out_dir = Path(output_dir or OUTPUT_TMIN)
    out_dir.mkdir(parents=True, exist_ok=True)

    if target_date is None:
        date_dt = datetime.now()
    elif isinstance(target_date, str):
        date_dt = datetime.strptime(target_date.replace("-", "")[:8], "%Y%m%d")
    else:
        date_dt = target_date

    date_str = date_dt.strftime("%Y%m%d")
    print(f"\n[❄️ S2S_Operational] Memeriksa Model HRES Tmin untuk Tanggal: {date_str}...")

    # 1. Periksa apakah sudah ada arsip tanggal di Master Zarr
    master_zarr = get_master_zarr_path("tmin")
    if master_zarr.exists():
        try:
            ds_chk = xr.open_zarr(master_zarr, consolidated=False)
            chk_time = np.datetime64(date_dt.strftime("%Y-%m-%d"))
            if chk_time in ds_chk.time.values:
                export_station_csv_from_zarr("tmin", reference_dt=date_dt)
                print(f"[✓] Produk operasional HRES Tmin Zarr & CSV terverifikasi untuk {date_str} di {master_zarr.name}")
                return master_zarr
        except Exception:
            pass

    # 2. Jika belum ada, periksa ketersediaan model untuk downscaling baru
    model_dir = MODELS_ROOT["tmin"]
    avail = get_available_models(model_dir, target_gcms)
    total_avail = sum(len(v) for v in avail.values())
    total_needed = len(target_gcms) * LEAD_STEPS

    print(f"[*] Ketersediaan Model S2S Tmin: {total_avail}/{total_needed} model step terdeteksi di {model_dir.name}")
    for gcm, stps in avail.items():
        print(f"    - {gcm:6s}: {len(stps)}/{LEAD_STEPS} step tersedia")

    min_required = LEAD_STEPS
    if total_avail < min_required:
        print(f"[-] Dilewati: Model Tmin belum selesai dilatih ({total_avail}/{total_needed} model selesai). Menolak memproduksi file dummy/mock!")
        return None

    print(f"[*] Model Tmin siap. Menjalankan inferensi downscaling HRES Tmin...")
    from Tmin.GCM_S2S_Downscale.run_downscale import run_downscale
    from Tmin.GCM_S2S_Product.run_s2s_product import create_s2s_product

    run_downscale(timenow=date_dt, gcms=target_gcms, LATENCY=0)
    create_s2s_product(timenow=date_dt, LATENCY=0)

    from physical_governor import AtmosphericPhysicalGovernor
    AtmosphericPhysicalGovernor(target_date=date_str).enforce_physical_governor()

    if master_zarr.exists():
        return master_zarr
    return None


if __name__ == "__main__":
    run_ops_tmin()
