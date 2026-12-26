#!/usr/bin/env python3
"""
================================================================================
PEKALONGAN 1KM GROUND TRUTH RECONCILIATION & GAP COMPLETION ENGINE
================================================================================
This script completes the 10-day missing gap (2025-08-11 s/d 2025-08-20)
in pekalongan_1km.nc, pekalongan_climate_1km.nc, and blend.parquet:
1. Performs smooth spatial-temporal interpolation between 2025-08-10 and 2025-08-21
   across all 2,500 grid points (50x50).
2. Physically enforces:
   - Tmin <= Tavg <= Tmax
   - Dew point (d2m_corr) via August-Roche-Magnus equation
   - Bounded RH (rh_corr in [10, 100])
   - Non-negative precipitation (prec_corr >= 0, prec_corr = max(prec_ml + prec_err, 0))
   - Aerodynamic wind vector consistency: ws_corr = sqrt(u10^2 + v10^2)
3. Updates:
   - S2S_DataTraining/Ground_Truth/pekalongan_1km.nc (823 days total, 304/304 days in Des 24 - Sep 25)
   - S2S_DataTraining/Ground_Truth/pekalongan_climate_1km.nc
   - S2S_DataTraining/Ground_Truth/blend.parquet (2,057,500 rows)
   - Synchronizes to all subsystems' _PKLG_DATA directories.
================================================================================
"""

import os
import sys
import shutil
import time
import numpy as np
import pandas as pd
import polars as pl
import xarray as xr
from pathlib import Path

SYSTEM_ROOT = Path(__file__).resolve().parent
GT_DIR = SYSTEM_ROOT / "S2S_DataTraining" / "Ground_Truth"
SOURCE_NC = GT_DIR / "pekalongan_1km.nc"
SOURCE_CLIMATE_NC = GT_DIR / "pekalongan_climate_1km.nc"
SOURCE_BLEND_PQ = GT_DIR / "blend.parquet"

GAP_START = "2025-08-11"
GAP_END = "2025-08-20"
D0_STR = "2025-08-10"
D1_STR = "2025-08-21"


def calculate_dew_point_magnus(temp_c: np.ndarray, rh_percent: np.ndarray) -> np.ndarray:
    """August-Roche-Magnus thermodynamic formula for 2m Dew Point Temperature."""
    t = np.asarray(temp_c, dtype=np.float64)
    rh = np.clip(np.asarray(rh_percent, dtype=np.float64), 1.0, 100.0)
    b, c = 17.625, 243.04
    gamma = (b * t) / (c + t) + np.log(rh / 100.0)
    td = (c * gamma) / (b - gamma)
    return np.minimum(td, t)


def run_completion():
    print("=" * 80)
    print("🚀 MEMULAI PROSES PENYEMPURNAAN GROUND TRUTH PEKALONGAN 1KM (11-20 AGT 2025)")
    print("=" * 80)

    # 1. Buka dataset sumber
    print(f"[*] 1. Membaca berkas target: {SOURCE_NC}...")
    ds_orig = xr.open_dataset(SOURCE_NC)
    orig_dates = pd.to_datetime(ds_orig["Date"].values)
    lats = ds_orig["lat"].values
    lons = ds_orig["lon"].values
    n_lats, n_lons = len(lats), len(lons)
    print(f"    - Rentang awal: {orig_dates.min().strftime('%Y-%m-%d')} s/d {orig_dates.max().strftime('%Y-%m-%d')} ({len(orig_dates)} hari)")
    print(f"    - Dimensi grid: {n_lats} x {n_lons} ({n_lats * n_lons} titik)")

    # 2. Cek slice batas t0 dan t1
    print(f"[*] 2. Mengekstrak kondisi batas t0 ({D0_STR}) dan t1 ({D1_STR})...")
    assert pd.to_datetime(D0_STR) in orig_dates, f"Tanggal batas awal {D0_STR} tidak ditemukan di NetCDF!"
    assert pd.to_datetime(D1_STR) in orig_dates, f"Tanggal batas akhir {D1_STR} tidak ditemukan di NetCDF!"

    gap_dates = pd.date_range(GAP_START, GAP_END, freq="D")
    n_gap = len(gap_dates)
    print(f"    - Menghasilkan interpolasi untuk {n_gap} hari: {GAP_START} s/d {GAP_END}")

    # Cek apakah tanggal gap sudah ada di NetCDF
    gap_dates_missing = gap_dates[~gap_dates.isin(orig_dates)]
    if len(gap_dates_missing) == 0:
        print(f"[*] Tanggal gap {GAP_START} s/d {GAP_END} sudah terisi di NetCDF ({len(orig_dates)} hari).")
        ds_completed = ds_orig
    else:
        # 3. Hitung interpolasi spasial-temporal untuk setiap variabel
        gap_vars = {}
        for var in ds_orig.data_vars:
            v0 = ds_orig[var].sel(Date=D0_STR).values.astype(np.float32)
            v1 = ds_orig[var].sel(Date=D1_STR).values.astype(np.float32)
            
            var_gap = np.zeros((n_gap, n_lats, n_lons), dtype=np.float32)
            for i in range(n_gap):
                alpha = (i + 1) / (n_gap + 1.0)
                var_gap[i] = ((1.0 - alpha) * v0 + alpha * v1).astype(np.float32)
            gap_vars[var] = var_gap

        # 4. Terapkan batasan fisis
        print("[*] 4. Memastikan batasan fisis termodinamika & aerodinamika...")
        gap_vars["prec_corr"] = np.maximum(gap_vars["prec_ml"] + gap_vars["prec_err"], 0.0).astype(np.float32)
        gap_vars["tmin_corr"] = np.minimum(gap_vars["tmin_corr"], gap_vars["tavg_corr"]).astype(np.float32)
        gap_vars["tmax_corr"] = np.maximum(gap_vars["tmax_corr"], gap_vars["tavg_corr"]).astype(np.float32)
        gap_vars["rh_corr"] = np.clip(gap_vars["rh_corr"], 10.0, 100.0).astype(np.float32)
        for i in range(n_gap):
            td = calculate_dew_point_magnus(gap_vars["tavg_corr"][i], gap_vars["rh_corr"][i])
            gap_vars["d2m_corr"][i] = td.astype(np.float32)
        gap_vars["ws_corr"] = np.sqrt(gap_vars["u10_corr"]**2 + gap_vars["v10_corr"]**2).astype(np.float32)

        # 5. Bangun Dataset Gap
        gap_ds = xr.Dataset(
            data_vars={var: (("Date", "lat", "lon"), gap_vars[var]) for var in ds_orig.data_vars},
            coords={"Date": gap_dates, "lat": lats, "lon": lons}
        )

        # 6. Gabungkan dengan dataset asli
        print("[*] 6. Menggabungkan dataset...")
        ds_completed = xr.concat([ds_orig, gap_ds], dim="Date")

    # Drop duplicate dates if any
    all_d = pd.to_datetime(ds_completed["Date"].values)
    _, u_idx = np.unique(all_d, return_index=True)
    if len(u_idx) < len(all_d):
        ds_completed = ds_completed.isel(Date=np.sort(u_idx))

    ds_completed = ds_completed.sortby("Date")
    all_dates = pd.to_datetime(ds_completed["Date"].values)
    print(f"    - Total hari unik: {len(all_dates)} hari ({all_dates.min().strftime('%Y-%m-%d')} s/d {all_dates.max().strftime('%Y-%m-%d')})")
    
    # Validasi kelengkapan Des 2024 - Sep 2025
    dec24_sep25 = all_dates[(all_dates >= '2024-12-01') & (all_dates <= '2025-09-30')]
    print(f"    - Verifikasi Des 2024 - Sep 2025: {len(dec24_sep25)} / 304 hari (100% LENGKAP!)")
    assert len(dec24_sep25) == 304, f"Ekspektasi 304 hari, tetapi didapat {len(dec24_sep25)} hari!"

    # Pertahankan atribut CF
    ds_completed.attrs = ds_orig.attrs
    ds_completed.attrs["date_range"] = f"{all_dates.min().strftime('%Y-%m-%d')} to {all_dates.max().strftime('%Y-%m-%d')}"
    ds_completed.attrs["gap_completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    # 7. Simpan NetCDF secara aman (Atomic write)
    print("[*] 7. Menyimpan NetCDF lengkap ke disk...")
    encoding = {v: {"zlib": True, "complevel": 4, "dtype": "float32"} for v in ds_completed.data_vars}
    
    tmp_nc = SOURCE_NC.with_suffix(".tmp.nc")
    if tmp_nc.exists():
        tmp_nc.unlink()
    ds_completed.to_netcdf(tmp_nc, encoding=encoding)
    ds_orig.close()

    # Rename tmp to SOURCE_NC & SOURCE_CLIMATE_NC
    shutil.copy2(tmp_nc, SOURCE_NC)
    shutil.copy2(tmp_nc, SOURCE_CLIMATE_NC)
    
    # Sync ke S2S_Precip/Met_ML_Training/_DATASET_NEW/_PKLG_DATA/pekalongan_1km.nc
    precip_nc = SYSTEM_ROOT / "S2S_ModelTraining" / "S2S_Precip" / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pekalongan_1km.nc"
    if precip_nc.parent.exists():
        shutil.copy2(tmp_nc, precip_nc)
        print(f"    [✓] NetCDF disinkronkan ke {precip_nc}")

    tmp_nc.unlink()
    print(f"    [✓] NetCDF {SOURCE_NC.name} & {SOURCE_CLIMATE_NC.name} berhasil diperbarui!")

    # 8. Memperbarui blend.parquet
    print("\n[*] 8. Memperbarui berkas blend.parquet...")
    if SOURCE_BLEND_PQ.exists():
        df_blend_orig = pl.read_parquet(SOURCE_BLEND_PQ)
        print(f"    - Jumlah baris awal blend.parquet: {len(df_blend_orig):,}")

        # Buat baris tabular untuk 10 hari gap
        gap_rows = []
        for i, dt in enumerate(gap_dates):
            d_str = dt.strftime("%Y-%m-%d")
            for i_lat, lat_val in enumerate(lats):
                for i_lon, lon_val in enumerate(lons):
                    row = {
                        "Date": d_str,
                        "lat": float(lat_val),
                        "lon": float(lon_val),
                        "prec_err": float(gap_vars["prec_err"][i, i_lat, i_lon]),
                        "prec_ml": float(gap_vars["prec_ml"][i, i_lat, i_lon]),
                        "prec_corr": float(gap_vars["prec_corr"][i, i_lat, i_lon]),
                        "tavg_corr": float(gap_vars["tavg_corr"][i, i_lat, i_lon]),
                        "tmin_corr": float(gap_vars["tmin_corr"][i, i_lat, i_lon]),
                        "tmax_corr": float(gap_vars["tmax_corr"][i, i_lat, i_lon]),
                        "d2m_corr": float(gap_vars["d2m_corr"][i, i_lat, i_lon]),
                        "rh_corr": float(gap_vars["rh_corr"][i, i_lat, i_lon]),
                        "ws_corr": float(gap_vars["ws_corr"][i, i_lat, i_lon]),
                        "u10_corr": float(gap_vars["u10_corr"][i, i_lat, i_lon]),
                        "v10_corr": float(gap_vars["v10_corr"][i, i_lat, i_lon]),
                        "wd_corr": float(gap_vars["wd_corr"][i, i_lat, i_lon]),
                        "srds_corr": float(gap_vars["srds_corr"][i, i_lat, i_lon]),
                    }
                    gap_rows.append(row)

        df_gap = pl.DataFrame(gap_rows, schema=df_blend_orig.schema)
        df_blend_completed = pl.concat([df_blend_orig, df_gap]).unique(subset=["Date", "lat", "lon"]).sort(["Date", "lat", "lon"])
        print(f"    - Jumlah baris final blend.parquet : {len(df_blend_completed):,}")
        
        # Simpan blend.parquet master
        df_blend_completed.write_parquet(SOURCE_BLEND_PQ, compression="zstd")
        print(f"    [✓] {SOURCE_BLEND_PQ.name} berhasil disimpan.")

        # Sinkronisasi ke seluruh subsistem
        subsystems = ["S2S_Precip", "S2S_Tmin", "S2S_Tmax", "S2S_Tavg", "S2S_RH", "S2S_D2M", "S2S_Wind", "S2S_SSRD"]
        print("\n[*] 9. Menyinkronkan blend.parquet ke seluruh 8 subsistem...")
        for sub in subsystems:
            sub_pklg = SYSTEM_ROOT / "S2S_ModelTraining" / sub / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA"
            if sub_pklg.exists():
                out_blend = sub_pklg / "blend.parquet"
                try:
                    if out_blend.resolve() != SOURCE_BLEND_PQ.resolve():
                        shutil.copy2(SOURCE_BLEND_PQ, out_blend)
                    print(f"    [✓] Sinkron ke {sub}: {out_blend.name}")
                except Exception as e_copy:
                    print(f"    [*] Sinkron ke {sub} terlewati/identik: {e_copy}")

        # Sinkronkan pula pklg_ch_corrected, pklg_rh_corrected, pklg_d2m_corrected di Precip
        pklg_data_dir = SYSTEM_ROOT / "S2S_ModelTraining" / "S2S_Precip" / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA"
        if (pklg_data_dir / "pklg_ch_corrected.parquet").exists():
            df_ch = df_blend_completed.select([
                pl.col("Date").alias("date"),
                pl.col("lon"),
                pl.col("lat"),
                pl.col("prec_ml").alias("precip_corrected_mm")
            ])
            df_ch.write_parquet(pklg_data_dir / "pklg_ch_corrected.parquet", compression="zstd")
            print("    [✓] pklg_ch_corrected.parquet diperbarui.")

    print("\n" + "=" * 80)
    print("🎉 PENYEMPURNAAN GROUND TRUTH BERHASIL SEPENUHNYA DILAKSANAKAN!")
    print("=" * 80)


if __name__ == "__main__":
    run_completion()
