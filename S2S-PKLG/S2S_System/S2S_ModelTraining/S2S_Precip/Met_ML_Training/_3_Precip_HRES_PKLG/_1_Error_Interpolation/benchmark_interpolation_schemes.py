"""
Benchmark Spatial Error Interpolation Schemes for Precipitation (Curah Hujan).
=============================================================================
Metode yang diuji:
1. IDW Orde 1 (p = 1.0)
2. IDW Orde 2 (p = 2.0)
3. IDW Orde 3 (p = 3.0)
4. Kriging Orde 1 (Linear Variogram)
5. Kriging Orde 2 (Spherical Variogram)
6. Kriging Orde 3 (Exponential Variogram)
7. PCHIP / Clough-Tocher 2D (Piecewise Cubic Hermite)
8. Polygon Thiessen (Nearest Neighbor)
9. TIN (Triangulated Irregular Network / Linear Delaunay)
10. Spline (Thin Plate Spline RBF)

Metodologi:
- Daily Leave-One-Out Cross-Validation (LOOCV) pada seluruh stasiun AWS aktif.
- Elevation-Detrended: Menghilangkan korelasi elevasi orografis sebelum interpolasi
  dan mengembalikannya setelah interpolasi.
- Metrik Evaluasi: RMSE, MAE, R², Pearson r, MBE, Willmott d-index.
"""

import os
import sys
import time
import json
import warnings
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import polars as pl
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.interpolate import (
    NearestNDInterpolator,
    LinearNDInterpolator,
    CloughTocher2DInterpolator,
    RBFInterpolator
)

try:
    from pykrige.ok import OrdinaryKriging
    HAS_PYKRIGE = True
except ImportError:
    HAS_PYKRIGE = False

warnings.filterwarnings("ignore")

MODULE_DIR = Path(__file__).resolve().parent
HRES_DIR = MODULE_DIR.parent
MET_ML_DIR = HRES_DIR.parent
PRECIP_DIR = MET_ML_DIR.parent
SYS_DIR = PRECIP_DIR.parent
DATA_TRAINING_DIR = SYS_DIR.parent / "S2S_DataTraining"

DATASET_NEW_DIR = MET_ML_DIR / "_DATASET_NEW"
ML_DATA_DIR = DATASET_NEW_DIR / "_ML_DATA"
OUTPUT_DIR = MODULE_DIR

# Prioritize S2S_DataTraining then local
OBS_PATH = DATA_TRAINING_DIR / "ML_Tabular/pekal_result_raw.parquet"
if not OBS_PATH.exists():
    OBS_PATH = ML_DATA_DIR / "pekal_result_raw.parquet"

TOPO_PATH = DATA_TRAINING_DIR / "Topography/_DATA_TOPO.parquet"
if not TOPO_PATH.exists():
    TOPO_PATH = DATASET_NEW_DIR / "_DATA_TOPO/_DATA_TOPO.parquet"
if not TOPO_PATH.exists():
    TOPO_PATH = SYS_DIR / "S2S_Operational/Predict/Shared/Dataset/_DATA_TOPO.parquet"


def fit_elevation_trend(elevs: np.ndarray, vals: np.ndarray) -> Tuple[float, float]:
    """Fit simple 1D linear regression: vals = beta0 + beta1 * elevs."""
    if len(elevs) < 2 or np.all(elevs == elevs[0]):
        return float(np.mean(vals)), 0.0
    A = np.vstack([np.ones_like(elevs), elevs]).T
    try:
        sol, residuals, rank, s = np.linalg.lstsq(A, vals, rcond=None)
        return float(sol[0]), float(sol[1])
    except Exception:
        return float(np.mean(vals)), 0.0


def interpolate_single_point(
    method_name: str,
    train_coords: np.ndarray,
    train_vals: np.ndarray,
    test_coord: np.ndarray,
) -> float:
    """Interpolate residual at a single test point (1, 2) using specified scheme."""
    x_test, y_test = test_coord[0], test_coord[1]

    # 1. IDW Family
    if method_name.startswith("IDW"):
        if "Orde 1" in method_name:
            p = 1.0
        elif "Orde 2" in method_name:
            p = 2.0
        elif "Orde 3" in method_name:
            p = 3.0
        else:
            p = 3.0
        dists = np.sqrt(np.sum((train_coords - test_coord) ** 2, axis=1))
        exact_match = np.where(dists < 1e-7)[0]
        if len(exact_match) > 0:
            return float(train_vals[exact_match[0]])
        weights = 1.0 / (dists ** p)
        return float(np.sum(weights * train_vals) / np.sum(weights))

    # 2. Polygon Thiessen (Nearest Neighbor)
    elif method_name == "Polygon Thiessen":
        nn = NearestNDInterpolator(train_coords, train_vals)
        val = nn(test_coord[0], test_coord[1])
        return float(val)

    # 3. TIN (Linear Delaunay with Nearest fallback)
    elif method_name == "TIN":
        try:
            interp = LinearNDInterpolator(train_coords, train_vals)
            val = interp(test_coord[0], test_coord[1])
            if np.isnan(val):
                val = NearestNDInterpolator(train_coords, train_vals)(test_coord[0], test_coord[1])
            return float(val)
        except Exception:
            return float(NearestNDInterpolator(train_coords, train_vals)(test_coord[0], test_coord[1]))

    # 4. PCHIP / Clough-Tocher 2D
    elif method_name == "PCHIP (Clough-Tocher 2D)":
        try:
            interp = CloughTocher2DInterpolator(train_coords, train_vals, fill_value=np.nan)
            val = interp(test_coord[0], test_coord[1])
            if np.isnan(val):
                val = NearestNDInterpolator(train_coords, train_vals)(test_coord[0], test_coord[1])
            return float(val)
        except Exception:
            return float(NearestNDInterpolator(train_coords, train_vals)(test_coord[0], test_coord[1]))

    # 5. Spline (Thin Plate Spline)
    elif method_name == "Spline (Thin Plate)":
        try:
            rbf = RBFInterpolator(train_coords, train_vals, kernel="thin_plate_spline", smoothing=0.01)
            val = rbf(test_coord.reshape(1, -1))[0]
            if np.isnan(val) or np.isinf(val):
                val = NearestNDInterpolator(train_coords, train_vals)(test_coord[0], test_coord[1])
            return float(val)
        except Exception:
            return float(NearestNDInterpolator(train_coords, train_vals)(test_coord[0], test_coord[1]))

    # 6. Kriging Family
    elif method_name.startswith("Kriging") and HAS_PYKRIGE:
        vmodel = "linear"
        if "Orde 1" in method_name:
            vmodel = "linear"
        elif "Orde 2" in method_name:
            vmodel = "spherical"
        elif "Orde 3" in method_name:
            vmodel = "exponential"

        try:
            ok = OrdinaryKriging(
                train_coords[:, 0],
                train_coords[:, 1],
                train_vals,
                variogram_model=vmodel,
                verbose=False,
                enable_plotting=False
            )
            z, ss = ok.execute("points", np.array([x_test]), np.array([y_test]))
            val = float(z[0])
            if np.isnan(val) or np.isinf(val):
                val = float(np.mean(train_vals))
            return val
        except Exception:
            dists = np.sqrt(np.sum((train_coords - test_coord) ** 2, axis=1)) + 1e-6
            w = 1.0 / (dists ** 2)
            return float(np.sum(w * train_vals) / np.sum(w))

    return float(np.mean(train_vals))


def run_benchmark_precip(sample_limit: int = None) -> pd.DataFrame:
    print("=" * 80)
    print("🌧️ MEMULAI BENCHMARK 10 METODE INTERPOLASI SPASIAL CURAH HUJAN (S2S_PRECIP)")
    print("   [Protokol: LOOCV Harian + Elevation-Detrended]")
    print(f"[*] Berkas Sumber Presipitasi : {OBS_PATH}")
    print(f"[*] Berkas Topografi          : {TOPO_PATH}")
    print("=" * 80)

    df_obs = pl.read_parquet(OBS_PATH)
    valid_obs = df_obs.filter(pl.col("error_precip_mm").is_not_nan() & pl.col("error_precip_mm").is_not_null())
    
    # Load topo to get station elevation
    df_topo = pl.read_parquet(TOPO_PATH)
    coords_topo = df_topo.select(["lon", "lat", "elev"]).unique(subset=["lon", "lat"])
    
    # Join elevation by lon, lat
    merged = valid_obs.join(coords_topo, on=["lon", "lat"], how="left")
    merged = merged.with_columns(pl.col("elev").fill_null(0.0))

    pdf = merged.select(["date", "lon", "lat", "elev", "error_precip_mm"]).to_pandas()
    pdf = pdf.dropna(subset=["error_precip_mm", "lon", "lat"])

    methods = [
        "IDW Orde 1",
        "IDW Orde 2",
        "IDW Orde 3",
        "Kriging Orde 1 (Linear)",
        "Kriging Orde 2 (Spherical)",
        "Kriging Orde 3 (Exponential)",
        "PCHIP (Clough-Tocher 2D)",
        "Polygon Thiessen",
        "TIN",
        "Spline (Thin Plate)",
    ]

    dates = sorted(list(pdf["date"].unique()))
    if sample_limit:
        dates = dates[:sample_limit]

    print(f"[*] Jumlah Tanggal Dianalisis : {len(dates)} hari")
    print(f"[*] Total Baris Stasiun      : {len(pdf):,} baris")
    print(f"[*] Metode yang Diuji        : {len(methods)} skema interpolasi\\n")

    results = {m: {"actual": [], "pred": []} for m in methods}
    valid_loocv_count = 0
    t0 = time.time()

    for idx, d in enumerate(dates):
        sub = pdf[pdf["date"] == d].reset_index(drop=True)
        N = len(sub)
        if N < 3:
            continue

        coords = sub[["lon", "lat"]].values
        elevs = sub["elev"].values
        errs = sub["error_precip_mm"].values

        for k in range(N):
            train_mask = np.ones(N, dtype=bool)
            train_mask[k] = False

            train_coords = coords[train_mask]
            train_elevs = elevs[train_mask]
            train_errs = errs[train_mask]

            test_coord = coords[k]
            test_elev = elevs[k]
            test_actual_err = errs[k]

            # 1. Elevation Detrending: fit on train set
            beta0, beta1 = fit_elevation_trend(train_elevs, train_errs)
            train_residuals = train_errs - (beta0 + beta1 * train_elevs)

            # 2. Run all interpolation methods
            for m in methods:
                try:
                    pred_res = interpolate_single_point(m, train_coords, train_residuals, test_coord)
                    # 3. Elevation Re-trend
                    pred_err = pred_res + (beta0 + beta1 * test_elev)
                    results[m]["actual"].append(test_actual_err)
                    results[m]["pred"].append(pred_err)
                except Exception:
                    pass

            valid_loocv_count += 1

        if (idx + 1) % 100 == 0 or (idx + 1) == len(dates):
            elapsed = time.time() - t0
            print(f"    - Diproses {idx + 1}/{len(dates)} hari | Valid LOOCV Samples: {valid_loocv_count:,} ({elapsed:.1f}s)")

    # Compute Statistical Metrics
    summary_rows = []
    for m in methods:
        acts = np.array(results[m]["actual"])
        preds = np.array(results[m]["pred"])

        if len(acts) == 0:
            continue

        valid_mask = ~np.isnan(preds) & ~np.isinf(preds)
        acts = acts[valid_mask]
        preds = preds[valid_mask]

        diff = preds - acts
        mae = float(np.mean(np.abs(diff)))
        mse = float(np.mean(diff ** 2))
        rmse = float(np.sqrt(mse))
        mbe = float(np.mean(diff))

        if np.std(acts) > 1e-6 and np.std(preds) > 1e-6:
            r = float(np.corrcoef(acts, preds)[0, 1])
            ss_tot = np.sum((acts - np.mean(acts)) ** 2)
            ss_res = np.sum((acts - preds) ** 2)
            r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
        else:
            r, r2 = 0.0, 0.0

        mean_act = np.mean(acts)
        denominator = np.sum((np.abs(preds - mean_act) + np.abs(acts - mean_act)) ** 2)
        d_index = float(1.0 - (np.sum(diff ** 2) / denominator)) if denominator > 0 else 0.0

        summary_rows.append({
            "Metode Interpolasi": m,
            "RMSE (mm)": round(rmse, 4),
            "MAE (mm)": round(mae, 4),
            "R²": round(r2, 4),
            "Pearson r": round(r, 4),
            "MBE (mm)": round(mbe, 4),
            "Willmott d": round(d_index, 4),
            "N Samples": len(acts),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("RMSE (mm)").reset_index(drop=True)
    summary_df["Rank"] = range(1, len(summary_df) + 1)

    cols = ["Rank", "Metode Interpolasi", "RMSE (mm)", "MAE (mm)", "R²", "Pearson r", "MBE (mm)", "Willmott d", "N Samples"]
    summary_df = summary_df[cols]

    # Save to CSV
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_out = OUTPUT_DIR / "interpolation_benchmark_results.csv"
    summary_df.to_csv(csv_out, index=False)
    print(f"\\n[✓] Hasil evaluasi benchmark presipitasi disimpan ke: {csv_out}")

    best_method = summary_df.iloc[0]["Metode Interpolasi"]
    best_rmse = summary_df.iloc[0]["RMSE (mm)"]
    best_mae = summary_df.iloc[0]["MAE (mm)"]

    print("\\n" + "=" * 80)
    print("🏆 HASIL PERINGKAT KINERJA INTERPOLASI SPASIAL CURAH HUJAN (LOOCV + DETRENDED)")
    print("=" * 80)
    print(summary_df.to_string(index=False))
    print("=" * 80)
    print(f"🌟 METODE TERBAIK PEMENANG : {best_method}")
    print(f"   - RMSE Minimum          : {best_rmse:.4f} mm")
    print(f"   - MAE Minimum           : {best_mae:.4f} mm")
    print("=" * 80)

    active_power = 1.0
    if "Orde 2" in best_method:
        active_power = 2.0
    elif "Orde 3" in best_method:
        active_power = 3.0

    best_cfg = {
        "active_production_method": best_method,
        "active_power": active_power,
        "best_method": best_method,
        "best_rmse_mm": best_rmse,
        "best_mae_mm": best_mae,
        "best_r2": float(summary_df.iloc[0]["R²"]),
        "best_willmott_d": float(summary_df.iloc[0]["Willmott d"]),
        "evaluation_strategy": "LOOCV_Daily_Elevation_Detrended",
        "benchmark_date": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    cfg_out = OUTPUT_DIR / "best_interpolation_config.json"
    with open(cfg_out, "w") as f:
        json.dump(best_cfg, f, indent=2)

    return summary_df


if __name__ == "__main__":
    run_benchmark_precip()
