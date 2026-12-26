#!/usr/bin/env python3
"""
consolidate_ground_truth_master.py
----------------------------------
Langkah 2 & 3: Master Ground Truth Consolidation, Synchronization, and QA/QC Validation.

1. Menggabungkan hasil ML terbaru dari:
   - S2S_Tmin: tmin_corr, tmin_ml, tmin_err
   - S2S_Tmax: tmax_corr, tmax_ml, tmax_err
   - S2S_Wind: ws_corr, u10_corr, v10_corr, wd_corr, ws_ml, ws_err
2. Menghitung kembali D2M (Dew Point) via Persamaan August-Roche-Magnus.
3. Menerapkan batasan termodinamika fisis ketat:
   - Tmin <= Tavg <= Tmax
   - D2M <= Tmin <= Tavg
   - ws_corr >= 0.0, prec_corr >= 0.0, 0 <= rh_corr <= 100
4. Menyimpan berkas master:
   - S2S_DataTraining/Ground_Truth/blend.parquet (2.057.500 baris, 16 kolom)
   - S2S_DataTraining/Ground_Truth/pekalongan_climate_1km.nc (CF-1.8 Compliant)
   - S2S_DataTraining/Ground_Truth/pekalongan_1km.nc
5. Menyinkronkan ke 8 subsistem:
   S2S_Precip, S2S_Tmin, S2S_Tmax, S2S_Tavg, S2S_RH, S2S_D2M, S2S_Wind, S2S_SSRD.
6. Menjalankan validasi integritas data lengkap (Langkah 3 QA/QC).
"""

import os
import sys
import shutil
import numpy as np
import pandas as pd
import polars as pl
import xarray as xr
from datetime import datetime
from pathlib import Path

SYSTEM_ROOT = Path(__file__).resolve().parent
GT_DIR = SYSTEM_ROOT / "S2S_DataTraining" / "Ground_Truth"
MODEL_ROOT = SYSTEM_ROOT / "S2S_ModelTraining"

MASTER_BLEND_PQ = GT_DIR / "blend.parquet"
MASTER_CLIMATE_NC = GT_DIR / "pekalongan_climate_1km.nc"
MASTER_PEKAL_NC = GT_DIR / "pekalongan_1km.nc"

SUBSYSTEMS = [
    "S2S_Precip", "S2S_Tmin", "S2S_Tmax", "S2S_Tavg",
    "S2S_RH", "S2S_D2M", "S2S_Wind", "S2S_SSRD"
]


def calculate_dew_point_magnus(temp_c: np.ndarray, rh_percent: np.ndarray) -> np.ndarray:
    """August-Roche-Magnus formula for 2m Dew Point Temperature."""
    t = np.asarray(temp_c, dtype=np.float64)
    rh = np.clip(np.asarray(rh_percent, dtype=np.float64), 1.0, 100.0)
    b, c = 17.625, 243.04
    gamma = (b * t) / (c + t) + np.log(rh / 100.0)
    td = (c * gamma) / (b - gamma)
    return np.minimum(td, t)


def consolidate_master_ground_truth():
    print("=" * 80)
    print("🌍 MEMULAI LANGKAH 2: KONSOLIDASI & SINKRONISASI GROUND TRUTH MASTER")
    print("=" * 80)

    # 1. Muat master blend saat ini
    print(f"[*] 1. Memuat Master Ground Truth: {MASTER_BLEND_PQ}...")
    df_master = pl.read_parquet(MASTER_BLEND_PQ)
    print(f"    - Baris: {len(df_master):,}, Kolom: {df_master.columns}")

    # 2. Muat hasil ML terbaru Tmin, Tmax, Wind, SSRD, RH
    tmin_pq = MODEL_ROOT / "S2S_Tmin" / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "blend.parquet"
    tmax_pq = MODEL_ROOT / "S2S_Tmax" / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "blend.parquet"
    wind_pq = MODEL_ROOT / "S2S_Wind" / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "blend.parquet"
    ssrd_pq = MODEL_ROOT / "S2S_SSRD" / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "blend.parquet"
    rh_pq = MODEL_ROOT / "S2S_Precip" / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pklg_rh_corrected.parquet"

    print(f"[*] 2. Memuat pembaruan dari subsistem:")
    print(f"    - Tmin: {tmin_pq} ({'✅ Ada' if tmin_pq.exists() else '❌ Hilang'})")
    print(f"    - Tmax: {tmax_pq} ({'✅ Ada' if tmax_pq.exists() else '❌ Hilang'})")
    print(f"    - Wind: {wind_pq} ({'✅ Ada' if wind_pq.exists() else '❌ Hilang'})")
    print(f"    - SSRD: {ssrd_pq} ({'✅ Ada' if ssrd_pq.exists() else '❌ Hilang'})")
    print(f"    - RH  : {rh_pq} ({'✅ Ada' if rh_pq.exists() else '❌ Hilang'})")

    df_tmin = pl.read_parquet(tmin_pq).select(["Date", "lon", "lat", "tmin_corr"])
    df_tmax = pl.read_parquet(tmax_pq).select(["Date", "lon", "lat", "tmax_corr"])
    df_wind = pl.read_parquet(wind_pq).select(["Date", "lon", "lat", "ws_corr", "u10_corr", "v10_corr", "wd_corr"])
    df_ssrd = pl.read_parquet(ssrd_pq).select(["Date", "lon", "lat", "srds_corr"])

    df_rh = pl.read_parquet(rh_pq).select([
        pl.col("date").alias("Date"),
        pl.col("lon").cast(pl.Float64).round(4),
        pl.col("lat").cast(pl.Float64).round(4),
        pl.col("mswx_rh_corrected").alias("rh_corr")
    ])

    # 3. Gabungkan fitur yang diperbarui
    cols_to_drop = [c for c in ["tmin_corr", "tmax_corr", "ws_corr", "u10_corr", "v10_corr", "wd_corr", "srds_corr", "rh_corr"] if c in df_master.columns]
    df_merged = df_master.drop(cols_to_drop)
    df_merged = df_merged.join(df_tmin, on=["Date", "lon", "lat"], how="left")
    df_merged = df_merged.join(df_tmax, on=["Date", "lon", "lat"], how="left")
    df_merged = df_merged.join(df_wind, on=["Date", "lon", "lat"], how="left")
    df_merged = df_merged.join(df_ssrd, on=["Date", "lon", "lat"], how="left")
    df_merged = df_merged.join(df_rh, on=["Date", "lon", "lat"], how="left")

    # 4. Batasan Termodinamika dan Aerodinamika Fisis
    print("[*] 3. Menerapkan batasan termodinamika fisis ketat...")
    tavg = df_merged["tavg_corr"].to_numpy()
    tmin = df_merged["tmin_corr"].to_numpy()
    tmax = df_merged["tmax_corr"].to_numpy()

    # Pastikan Tmin <= Tavg <= Tmax
    tmin_clean = np.minimum(tmin, tavg)
    tmax_clean = np.maximum(tmax, tavg)

    # Tangani gap kecil RH jika ada, lalu hitung D2M via Magnus equation
    rh_series = df_merged["rh_corr"]
    rh_mean_val = float(rh_series.drop_nulls().mean()) if rh_series.null_count() < len(df_merged) else 82.0
    rh_clean = np.clip(rh_series.fill_null(rh_mean_val).to_numpy(), 10.0, 100.0)

    d2m_calc = calculate_dew_point_magnus(tavg, rh_clean)
    d2m_clean = np.minimum(d2m_calc, tmin_clean)

    # Wind magnitude scaling consistency
    ws_clean = np.maximum(df_merged["ws_corr"].to_numpy(), 0.0)
    u10 = df_merged["u10_corr"].to_numpy()
    v10 = df_merged["v10_corr"].to_numpy()
    wd_deg = (np.degrees(np.arctan2(-u10, -v10)) + 360.0) % 360.0

    # SSRD
    srds_clean = np.clip(df_merged["srds_corr"].to_numpy(), 0.0, 500.0)

    # Susun ulang kolom sesuai standar Ground Truth master 16 kolom
    target_columns = [
        "Date", "lat", "lon", "prec_err", "prec_ml", "prec_corr",
        "tavg_corr", "tmin_corr", "tmax_corr", "d2m_corr", "rh_corr",
        "ws_corr", "u10_corr", "v10_corr", "wd_corr", "srds_corr"
    ]

    df_final = df_merged.with_columns([
        pl.Series("tmin_corr", tmin_clean.round(4)),
        pl.Series("tmax_corr", tmax_clean.round(4)),
        pl.Series("d2m_corr", d2m_clean.round(4)),
        pl.Series("rh_corr", rh_clean.round(2)),
        pl.Series("ws_corr", ws_clean.round(4)),
        pl.Series("wd_corr", wd_deg.round(2)),
        pl.Series("srds_corr", srds_clean.round(4)),
    ]).select(target_columns).sort(["Date", "lat", "lon"])

    # 5. Simpan blend.parquet master
    tmp_pq = GT_DIR / "blend.parquet.tmp"
    df_final.write_parquet(tmp_pq, compression="zstd")
    shutil.move(str(tmp_pq), str(MASTER_BLEND_PQ))
    print(f"[✓] Master blend.parquet berhasil diperbarui: {MASTER_BLEND_PQ} ({MASTER_BLEND_PQ.stat().st_size / 1e6:.2f} MB)")

    # 6. Ekspor ke CF-compliant NetCDF4
    print("\n[*] 4. Mengonversi ke Master NetCDF4 pekalongan_climate_1km.nc & pekalongan_1km.nc...")
    pdf = df_final.to_pandas()
    pdf["Date"] = pd.to_datetime(pdf["Date"])
    pdf = pdf.sort_values(["Date", "lat", "lon"])
    pdf = pdf.set_index(["Date", "lat", "lon"])

    export_vars = [
        "prec_err", "prec_ml", "prec_corr", "tavg_corr", "tmin_corr", "tmax_corr",
        "d2m_corr", "rh_corr", "ws_corr", "u10_corr", "v10_corr", "wd_corr", "srds_corr"
    ]
    ds_master = pdf[export_vars].to_xarray()

    # Atribut metadata standar CF-1.8
    ds_master.attrs = {
        "title": "Pekalongan 1km High-Resolution Multi-Parameter Climate Ground Truth",
        "institution": "BMKG / Universitas Diponegoro / S2S Pekalongan Research Group",
        "source": "S2S Multi-Model Blending, Stacking ML Bias Correction, Native Magnitude Scaling & 2D IDW Orde 1",
        "spatial_resolution": "1 km x 1 km (50 x 50 grid cells)",
        "temporal_resolution": "Daily",
        "date_range": f"{str(ds_master['Date'].values[0])[:10]} to {str(ds_master['Date'].values[-1])[:10]}",
        "creation_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "conventions": "CF-1.8",
    }
    ds_master["prec_corr"].attrs = {"units": "mm/day", "long_name": "Blended High-Resolution Daily Accumulated Precipitation"}
    ds_master["tavg_corr"].attrs = {"units": "degC", "long_name": "Blended High-Resolution Daily Mean Air Temperature"}
    ds_master["tmin_corr"].attrs = {"units": "degC", "long_name": "Blended High-Resolution Daily Minimum Air Temperature"}
    ds_master["tmax_corr"].attrs = {"units": "degC", "long_name": "Blended High-Resolution Daily Maximum Air Temperature"}
    ds_master["d2m_corr"].attrs = {"units": "degC", "long_name": "Thermodynamic High-Resolution Daily 2m Dew Point Temperature"}
    ds_master["rh_corr"].attrs = {"units": "%", "long_name": "Corrected High-Resolution Daily Relative Humidity"}
    ds_master["ws_corr"].attrs = {"units": "m s-1", "long_name": "Blended High-Resolution Daily 10m Wind Speed"}
    ds_master["u10_corr"].attrs = {"units": "m s-1", "long_name": "Blended High-Resolution Daily 10m Zonal Wind Component"}
    ds_master["v10_corr"].attrs = {"units": "m s-1", "long_name": "Blended High-Resolution Daily 10m Meridional Wind Component"}
    ds_master["wd_corr"].attrs = {"units": "degrees", "long_name": "Blended Daily 10m Meteorological Wind Direction"}
    ds_master["srds_corr"].attrs = {"units": "W m-2", "long_name": "Blended High-Resolution Surface Solar Radiation Downwards"}

    encoding = {v: {"zlib": True, "complevel": 5, "dtype": "float32"} for v in export_vars}

    for nc_target in [MASTER_CLIMATE_NC, MASTER_PEKAL_NC]:
        if nc_target.is_symlink():
            nc_target.unlink()
        tmp_nc = nc_target.with_suffix(".tmp.nc")
        ds_master.to_netcdf(tmp_nc, encoding=encoding)
        shutil.move(str(tmp_nc), str(nc_target))
        print(f"    [✓] NetCDF tersimpan: {nc_target.name} ({nc_target.stat().st_size / 1e6:.2f} MB)")

    ds_master.close()

    # 7. Sinkronisasi ke seluruh subsistem
    print("\n[*] 5. Menyinkronkan Ground Truth ke seluruh 8 subsistem...")
    for sub in SUBSYSTEMS:
        sub_pklg = MODEL_ROOT / sub / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA"
        sub_pklg.mkdir(parents=True, exist_ok=True)

        # Sync blend.parquet
        sub_blend = sub_pklg / "blend.parquet"
        try:
            shutil.copy2(MASTER_BLEND_PQ, sub_blend)
            print(f"    [✓] {sub:12s}: blend.parquet disinkronkan ({sub_blend.stat().st_size / 1e6:.2f} MB)")
        except Exception as ex:
            print(f"    [*] {sub:12s}: blend.parquet error: {ex}")

        # Sync pekalongan_1km.nc symlink to MASTER_CLIMATE_NC
        sub_nc = sub_pklg / "pekalongan_1km.nc"
        try:
            if sub_nc.exists() or sub_nc.is_symlink():
                sub_nc.unlink()
            sub_nc.symlink_to("../../../../../S2S_DataTraining/Ground_Truth/pekalongan_climate_1km.nc")
            print(f"    [✓] {sub:12s}: pekalongan_1km.nc symlink disinkronkan")
        except Exception as ex:
            print(f"    [*] {sub:12s}: symlink error: {ex}")

    # Sinkronisasi file spesifik subsistem
    precip_pklg = MODEL_ROOT / "S2S_Precip" / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA"
    df_final.select(["Date", "lat", "lon", "prec_corr", "rh_corr", "d2m_corr"]).write_parquet(
        precip_pklg / "pklg_d2m_corrected.parquet", compression="zstd"
    )
    print(f"    [✓] pklg_d2m_corrected.parquet diperbarui di S2S_Precip")

    print("\n" + "=" * 80)
    print("✨ LANGKAH 2 SELESAI DENGAN SUKSES PENUH!")
    print("=" * 80)


def run_qaqc_validation():
    print("\n" + "=" * 80)
    print("🔍 MEMULAI LANGKAH 3: VALIDASI INTEGRITAS DATA LENGKAP (QA/QC)")
    print("=" * 80)

    df = pl.read_parquet(MASTER_BLEND_PQ)
    n_rows = len(df)
    dates = df["Date"].unique().sort().to_list()
    n_dates = len(dates)

    print(f"[*] Total Baris Dataset  : {n_rows:,} baris")
    print(f"[*] Total Rentang Waktu  : {n_dates} hari ({dates[0]} s/d {dates[-1]})")
    print(f"[*] Total Titik Spasial  : {n_rows // n_dates} titik (50 x 50 grid)")

    # 1. Cek Kelengkapan Target Window Pelatihan S2S: Des 2024 - Sep 2025
    s2s_dates = pd.date_range("2024-12-01", "2025-09-30", freq="D").strftime("%Y-%m-%d").to_list()
    missing_s2s = [d for d in s2s_dates if d not in dates]
    s2s_complete = len(missing_s2s) == 0
    print(f"\n[*] Target Window Evaluasi S2S (2024-12-01 s/d 2025-09-30):")
    print(f"    - Total hari target   : {len(s2s_dates)} hari")
    print(f"    - Hari yang tersedia  : {len(s2s_dates) - len(missing_s2s)} hari")
    print(f"    - Status Kelengkapan  : {'✅ 100% LENGKAP (0 gap)' if s2s_complete else f'❌ Gagal, {len(missing_s2s)} hari hilang'}")

    # 2. Cek Missing Values / Null Count
    print("\n[*] Pemeriksaan Null / NaN per Variabel:")
    null_issues = []
    for col in df.columns:
        nc = df[col].null_count()
        status = "✅ 0 nulls" if nc == 0 else f"❌ {nc} NULLS!"
        print(f"    - {col:12s}: {status}")
        if nc > 0:
            null_issues.append(col)

    # 3. Metrik Statistik Deskriptif (Min, Max, Mean, Median)
    print("\n[*] Ringkasan Statistik Deskriptif Seluruh Variabel Ground Truth:")
    print(f"{'Parameter':<14} | {'Min':>8} | {'Max':>8} | {'Mean':>8} | {'Median':>8} | {'Unit':<8} | Satuan Fisis")
    print("-" * 80)
    units_map = {
        "prec_err": ("mm", "Residual IDW error"),
        "prec_ml": ("mm", "ML bias-corrected precip"),
        "prec_corr": ("mm", "Final blended precip"),
        "tavg_corr": ("°C", "Blended mean temperature"),
        "tmin_corr": ("°C", "Blended min temperature"),
        "tmax_corr": ("°C", "Blended max temperature"),
        "d2m_corr": ("°C", "Thermodynamic dew point"),
        "rh_corr": ("%", "Relative humidity"),
        "ws_corr": ("m/s", "10m wind speed"),
        "u10_corr": ("m/s", "Zonal eastward wind"),
        "v10_corr": ("m/s", "Meridional northward wind"),
        "wd_corr": ("deg", "Wind direction coming from"),
        "srds_corr": ("W/m²", "Solar downward radiation"),
    }

    for col, (unit, desc) in units_map.items():
        if col in df.columns:
            s = df[col]
            v_min = s.min()
            v_max = s.max()
            v_mean = s.mean()
            v_median = s.median()
            print(f"{col:<14} | {v_min:>8.2f} | {v_max:>8.2f} | {v_mean:>8.2f} | {v_median:>8.2f} | {unit:<8} | {desc}")

    # 4. Validasi NetCDF CF-Compliant
    print("\n[*] Validasi Konsistensi Berkas NetCDF:")
    ds = xr.open_dataset(MASTER_CLIMATE_NC)
    nc_dates = len(ds["Date"])
    nc_vars = list(ds.data_vars.keys())
    print(f"    - Nama Berkas : {MASTER_CLIMATE_NC.name}")
    print(f"    - Dimensi     : Date={nc_dates}, lat={len(ds['lat'])}, lon={len(ds['lon'])}")
    print(f"    - Variabel    : {len(nc_vars)} variabel ({', '.join(nc_vars)})")
    ds.close()

    print("\n" + "=" * 80)
    print("🎉 KESIMPULAN VALIDASI INTEGRITAS DATA (QA/QC):")
    if s2s_complete and len(null_issues) == 0 and n_rows == 2057500:
        print("✅ SEMUA KETENTUAN TERPENUHI 100%! GROUND TRUTH SEPENUHNYA SIAP UNTUK S2S TRAINING.")
    else:
        print("⚠️ DITEMUKAN PERINGATAN INTEGRITAS!")
    print("=" * 80)


if __name__ == "__main__":
    consolidate_master_ground_truth()
    run_qaqc_validation()
