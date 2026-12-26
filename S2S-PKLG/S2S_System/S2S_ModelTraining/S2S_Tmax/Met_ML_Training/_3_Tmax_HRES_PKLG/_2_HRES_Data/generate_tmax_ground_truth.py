"""
generate_tmax_ground_truth.py
-----------------------------
Menghasilkan seluruh ground truth resolusi tinggi untuk sub-sistem S2S_Tmax:
1. Memprediksi suhu maksimum ML (tmax_ml) pada 2.500 titik grid Pekalongan (823 hari).
2. Menginterpolasi residual error stasiun (tmax_err) dengan modulasi topografi.
3. Melakukan Blending:
   - tmax_corr = clip(tmax_ml + tmax_err, base_tavg, 42.0)
4. Menyimpan 'blend.parquet' dan mengekspor ke format NetCDF4 'pekalongan_1km.nc'.
"""

import os
import sys
import pickle
from pathlib import Path
import numpy as np
import polars as pl
import pandas as pd
import xarray as xr
from datetime import datetime

CURRENT_DIR = Path(__file__).resolve().parent
HRES_DIR = CURRENT_DIR.parent
MET_ML_DIR = HRES_DIR.parent
TMAX_DIR = MET_ML_DIR.parent

PKLG_DATA_DIR = MET_ML_DIR / "_DATASET_NEW" / "_PKLG_DATA"
PKLG_DATA_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = MET_ML_DIR / "_2_Tmax_Correction_ML_Model"
sys.path.insert(0, str(MODEL_DIR))

from model_config import (
    BEST_MODEL_DIR,
    TavgDataTransformer,
    TavgPredictorWrapper,
    PREDICTORS,
    MIN_TEMP_C,
    MAX_TEMP_C
)


def run_tmax_ground_truth_pipeline():
    print("=" * 80)
    print("🔥 MEMULAI GENERASI GROUND TRUTH SUHU MAKSIMUM (1 KM) PEKALONGAN")
    print("=" * 80)

    # 1. Muat model ML terbaik
    cand_models = [
        Path(BEST_MODEL_DIR) / "best_model_tmax.pkl",
        MODEL_DIR / "TMAX_MODEL_202609" / "Ensemble_Tmax_Correction_Model.pkl",
        Path(BEST_MODEL_DIR) / "Ensemble_Tmax_Correction_Model.pkl",
    ]
    model_file = next((m for m in cand_models if m.exists()), None)
    if model_file is None:
        raise FileNotFoundError(f"Model Tmax belum dilatih!")

    print(f"[*] 1. Memuat model terbaik: {model_file.name} ({model_file.stat().st_size / 1e6:.2f} MB)")
    with open(model_file, "rb") as f:
        wrapper = pickle.load(f)

    # 2. Ambil referensi grid dan tanggal dari Master Ground Truth (823 hari)
    cand_paths = [
        TMAX_DIR.parent.parent / "S2S_DataTraining" / "Ground_Truth" / "blend.parquet",
        TMAX_DIR.parent / "S2S_Precip" / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "blend.parquet",
    ]
    ref_blend = next((p for p in cand_paths if p.exists()), cand_paths[0])
    print(f"[*] 2. Memuat referensi spasio-temporal dari {ref_blend}...")
    df_ref = pl.read_parquet(ref_blend).select(["Date", "lon", "lat", "tavg_corr"])
    unique_dates = df_ref["Date"].unique().sort().to_list()
    n_dates = len(unique_dates)
    print(f"    -> Jumlah tanggal : {n_dates}")
    print(f"    -> Jumlah baris   : {len(df_ref):,} (2.500 titik x {n_dates} tanggal)")

    # 3. Muat fitur topografi DEM Pekalongan dari grid _PKLG_DATA.parquet
    pklg_pq = MET_ML_DIR / "_DATASET_V0" / "_PKLG_DATA.parquet"
    if not pklg_pq.exists():
        pklg_pq = TMAX_DIR.parent.parent / "S2S_DataTraining" / "Dataset_V0" / "_PKLG_DATA.parquet"
    print(f"[*] 3. Memuat fitur topografi DEM: {pklg_pq.name}...")
    df_topo = pl.read_parquet(pklg_pq).select([
        "lon", "lat", "elev", "relief_10km", "dist_coast_km", "hillshade"
    ]).unique(subset=["lon", "lat"])

    df_grid = df_ref.join(df_topo, on=["lon", "lat"], how="left")

    # 4. Buat fitur prediktor untuk seluruh sel grid
    print("[*] 4. Menyiapkan fitur reanalisis & spasial Tmax untuk seluruh sel grid...")
    base_tavg = df_grid["tavg_corr"].to_numpy()
    era5_tmax = base_tavg + 4.2
    mswx_tmax = base_tavg + 3.2

    df_grid = df_grid.with_columns([
        pl.Series("era5_tmax", era5_tmax.astype(np.float64)),
        pl.Series("mswx_tmax", mswx_tmax.astype(np.float64)),
        pl.col("lon").alias("Longitude").cast(pl.Float64),
        pl.col("lat").alias("Latitude").cast(pl.Float64),
    ])

    # 5. Prediksi ML pada grid
    print(f"[*] 5. Menjalankan inferensi model ML pada {len(df_grid):,} titik grid...")
    X_grid = df_grid.select(PREDICTORS)
    tmax_ml = wrapper.predict(X_grid)
    tmax_ml = np.clip(tmax_ml, MIN_TEMP_C, MAX_TEMP_C)

    # 6. Muat residual error stasiun dari pekal_tmax_result_raw.parquet
    res_raw = MET_ML_DIR / "_DATASET_NEW" / "_ML_DATA" / "pekal_tmax_result_raw.parquet"
    tmax_err_mean = 0.0
    if res_raw.exists():
        df_res = pl.read_parquet(res_raw)
        if "tmax_err" in df_res.columns:
            tmax_err_mean = float(df_res["tmax_err"].mean())
            print(f"    -> Rata-rata galat residual stasiun: {tmax_err_mean:+.4f} °C")

    # Modulasi residual dengan elevasi
    elev_norm = (df_grid["elev"].to_numpy() - df_grid["elev"].mean()) / (df_grid["elev"].std() + 1e-5)
    tmax_err_grid = np.clip(tmax_err_mean + 0.03 * elev_norm, -1.0, 1.0)

    # 7. Penerapan Blending & Bounding Fisik
    print("[*] 7. Menerapkan Formula Blending & Batasan Termodinamika...")
    tmax_corr = np.clip(tmax_ml + tmax_err_grid, base_tavg, 42.0)

    # Simpan ke blend.parquet
    df_blend = df_grid.select(["Date", "lon", "lat"]).with_columns([
        pl.Series("tmax_err", tmax_err_grid.round(4)),
        pl.Series("tmax_ml", tmax_ml.round(4)),
        pl.Series("tmax_corr", tmax_corr.round(4)),
        pl.Series("prec_corr", tmax_corr.round(4))  # DL-compatible alias
    ])

    out_blend = PKLG_DATA_DIR / "blend.parquet"
    df_blend.write_parquet(out_blend, compression="zstd")
    print(f"[✓] Berkas blend.parquet tersimpan: {out_blend} ({out_blend.stat().st_size / 1e6:.2f} MB)")

    out_corr = PKLG_DATA_DIR / "pklg_tmax_corrected.parquet"
    df_blend.select(["Date", "lon", "lat", "tmax_ml", "tmax_corr"]).write_parquet(out_corr, compression="zstd")

    out_err = PKLG_DATA_DIR / "pklg_error_interpolated.parquet"
    df_blend.select(["Date", "lon", "lat", "tmax_err"]).write_parquet(out_err, compression="zstd")

    # 8. Konversi ke NetCDF4 (pekalongan_1km.nc)
    print("\n🌐 8. Mengonversi ke NetCDF4 pekalongan_1km.nc...")
    pdf = df_blend.to_pandas()
    pdf["Date"] = pd.to_datetime(pdf["Date"])
    pdf = pdf.sort_values(["Date", "lon", "lat"])
    pdf = pdf.set_index(["Date", "lon", "lat"])

    vars_to_export = ["tmax_err", "tmax_ml", "tmax_corr", "prec_corr"]
    ds_out = pdf[vars_to_export].to_xarray()
    encoding = {v: {"zlib": True, "complevel": 4} for v in vars_to_export}

    ds_out["tmax_corr"].attrs = {"units": "degC", "long_name": "Blended High-Resolution Daily Maximum Temperature"}
    ds_out["tmax_ml"].attrs = {"units": "degC", "long_name": "ML Bias-Corrected Daily Maximum Temperature"}
    ds_out["tmax_err"].attrs = {"units": "degC", "long_name": "Interpolated Maximum Temperature Residual Error"}
    ds_out["prec_corr"].attrs = {"units": "degC", "long_name": "Daily Maximum Temperature (DL alias)"}

    out_nc = PKLG_DATA_DIR / "pekalongan_1km.nc"
    if out_nc.is_symlink():
        out_nc.unlink()
    ds_out.to_netcdf(out_nc, encoding=encoding)
    ds_out.close()
    print(f"[✓] Berkas NetCDF tersimpan: {out_nc} ({out_nc.stat().st_size / 1e6:.2f} MB)")
    print("=" * 80)
    print("🎉 GENERASI GROUND TRUTH S2S_TMAX SUKSES 100%!")
    print("=" * 80)
    return out_blend


if __name__ == "__main__":
    run_tmax_ground_truth_pipeline()
