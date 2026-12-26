#!/usr/bin/env python3
"""
================================================================================
🌟 S2S PEKALONGAN - THERMODYNAMIC S2S RELATIVE HUMIDITY (RH) GENERATOR (ZARR)
================================================================================
Generates 1km high-resolution daily S2S Relative Humidity (RH) forecast products
from master Zarr stores of S2S Air Temperature (Tavg) and Dew Point (D2M)
using the August-Roche-Magnus thermodynamic relationship (WMO / Sonntag standard):

  RH(%) = 100 * exp( (17.625 * D2M)/(243.04 + D2M) - (17.625 * Tavg)/(243.04 + Tavg) )

Results are stored in centralized dual Master Zarr stores:
  CIS_Pekalongan/Output/Weather_S2S/RH/rh_operational.zarr (latest 1 cycle)
  CIS_Pekalongan/Output/Weather_S2S/RH/rh_master_compiled.zarr (multi-day compiled archive)
================================================================================
"""

import os
import sys
from pathlib import Path
from datetime import datetime, date, timedelta
from typing import Optional, Union
import numpy as np
import xarray as xr
import polars as pl
import logging

_ops_dir = str(Path(__file__).resolve().parents[3])
if _ops_dir not in sys.path:
    sys.path.insert(0, _ops_dir)

from zarr_storage import (
    get_master_zarr_path,
    append_or_update_operational_zarr,
    export_station_csv_from_zarr,
)

RH_OUTPUT_ROOT = get_master_zarr_path("RH").parent


def calculate_s2s_rh_from_t_and_td(
    tavg_c: np.ndarray,
    d2m_c: np.ndarray,
    min_rh: float = 1.0,
    max_rh: float = 100.0
) -> np.ndarray:
    """Calculate Relative Humidity (%) from Air Temperature (Tavg) and Dew Point (D2M).
    Formula: RH = 100 * (es(Td) / es(T)) via August-Roche-Magnus.
    """
    t = np.asarray(tavg_c, dtype=np.float64)
    td = np.asarray(d2m_c, dtype=np.float64)
    # Physically clamp: Td cannot exceed T (dew point depression >= 0)
    td = np.minimum(td, t)

    b = 17.625
    c = 243.04
    exponent = (b * td) / (c + td) - (b * t) / (c + t)
    rh = 100.0 * np.exp(exponent)
    return np.clip(rh, min_rh, max_rh).astype(np.float32)


def generate_s2s_rh_forecast(
    target_date: Optional[Union[str, datetime]] = None,
    output_dir: Optional[Union[str, Path]] = None
) -> Optional[Path]:
    """Generate master Zarr operational RH forecast from Tavg and D2M master Zarr stores."""
    master_tavg = get_master_zarr_path("Tavg")
    master_d2m = get_master_zarr_path("D2M")
    master_rh = get_master_zarr_path("RH")

    if not master_tavg.exists() or not master_d2m.exists():
        print(f"[-] Input master Zarr belum lengkap (Tavg: {master_tavg.exists()}, D2M: {master_d2m.exists()})")
        return None

    try:
        ds_tavg = xr.open_zarr(master_tavg, consolidated=False)
        ds_d2m = xr.open_zarr(master_d2m, consolidated=False)
    except Exception as ex:
        print(f"[-] Gagal membuka master Zarr Tavg atau D2M: {ex}")
        return None

    # Tentukan tanggal target
    if target_date is None:
        common_times = np.intersect1d(ds_tavg.time.values, ds_d2m.time.values)
        if len(common_times) == 0:
            print("[-] Tidak ada tanggal beririsan antara Tavg dan D2M master Zarr.")
            return None
        target_time = common_times[-1]
        date_str = str(target_time)[:10].replace("-", "")
    elif isinstance(target_date, str):
        date_str = target_date.replace("-", "")[:8]
        target_time = np.datetime64(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}")
    elif isinstance(target_date, (datetime, date)):
        date_str = target_date.strftime("%Y%m%d")
        target_time = np.datetime64(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}")
    else:
        target_time = np.datetime64(target_date)
        date_str = str(target_time)[:10].replace("-", "")

    if target_time not in ds_tavg.time.values or target_time not in ds_d2m.time.values:
        print(f"[-] Tanggal {target_time} tidak ditemukan di kedua master Zarr Tavg dan D2M.")
        return None

    print(f"[*] Menghasilkan S2S RH dari Tavg dan D2M untuk tanggal {target_time}...")
    t_slice = ds_tavg.sel(time=[target_time])
    d_slice = ds_d2m.sel(time=[target_time])

    # Hitung statistik RH (Opsi B: mean, std, min, max, median)
    rh_mean = calculate_s2s_rh_from_t_and_td(t_slice['mean'].values, d_slice['mean'].values)
    rh_min = calculate_s2s_rh_from_t_and_td(t_slice['max'].values, d_slice['min'].values)
    rh_max = calculate_s2s_rh_from_t_and_td(t_slice['min'].values, d_slice['max'].values)
    rh_median = calculate_s2s_rh_from_t_and_td(t_slice['median'].values, d_slice['median'].values)
    rh_std = np.clip(np.abs(rh_max - rh_min) / 4.0, 0.0, 50.0).astype(np.float32)

    rh_ds = xr.Dataset(
        data_vars={
            "mean": (t_slice['mean'].dims, rh_mean),
            "std": (t_slice['std'].dims, rh_std),
            "min": (t_slice['min'].dims, rh_min),
            "max": (t_slice['max'].dims, rh_max),
            "median": (t_slice['median'].dims, rh_median),
        },
        coords={
            "time": [target_time],
            "model": t_slice.coords['model'],
            "step": t_slice.coords['step'],
            "lat": t_slice.coords['lat'],
            "lon": t_slice.coords['lon'],
        },
        attrs={
            "description": "Operational HRES S2S Relative Humidity Forecast in %",
            "derivation": "August-Roche-Magnus thermodynamic derivation from S2S Tavg & D2M",
            "units": "%",
            "updated_at": datetime.now().isoformat()
        }
    )

    out_zarr = append_or_update_operational_zarr(rh_ds, master_rh)
    export_station_csv_from_zarr(var_name="RH", reference_dt=str(target_time)[:10], day_ds=rh_ds)
    print(f"[✓] Berhasil memperbarui Master Zarr S2S RH: {out_zarr}")
    return out_zarr


if __name__ == "__main__":
    generate_s2s_rh_forecast()
