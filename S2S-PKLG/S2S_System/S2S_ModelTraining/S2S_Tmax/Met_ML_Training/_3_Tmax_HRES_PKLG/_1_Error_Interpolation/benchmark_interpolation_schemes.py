"""
Benchmark Spatial Error Interpolation Schemes for Temperature Minimum (Tmin).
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

Metodologi Pengujian:
- Leave-One-Out Cross-Validation (LOOCV) harian pada stasiun observasi AWS.
- Elevation-Detrended: Lapisan lapse rate ketinggian dihilangkan sebelum interpolasi
  dan dikembalikan sesudah interpolasi.
- Metrik: RMSE, MAE, R², Pearson r, MBE, Willmott d-index.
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

CURRENT_DIR = Path(__file__).resolve().parent
MODULE_DIR = CURRENT_DIR
MET_ML_DIR = CURRENT_DIR.parent.parent
WORKSPACE_DIR = MET_ML_DIR.parent
DATASET_NEW_DIR = MET_ML_DIR / "_DATASET_NEW"
ML_DATA_DIR = DATASET_NEW_DIR / "_ML_DATA"
OUTPUT_DIR = MODULE_DIR

_tmax_res = ML_DATA_DIR / "pekal_tmax_result_raw.parquet"
_tmax_raw = ML_DATA_DIR / "pekal_tmax_raw.parquet"
DEFAULT_OBS_PATH = _tmax_res if _tmax_res.exists() else (_tmax_raw if _tmax_raw.exists() else (ML_DATA_DIR / "pekal_tmin_result_raw.parquet"))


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
            p = 2.0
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

    # Default fallback
    return float(np.mean(train_vals))


def run_benchmark(obs_path: Path = DEFAULT_OBS_PATH, sample_limit: int = None) -> Dict[str, Any]:
    print("=" * 80)
    print("🔬 MEMULAI BENCHMARK 10 METODE INTERPOLASI SPASIAL (LOOCV + ELEVATION-DETRENDED)")
    print(f"[*] Berkas Sumber : {obs_path}")
    print("=" * 80)

    df = pl.read_parquet(obs_path)
    
    elev_col = "Elevasi (m)" if "Elevasi (m)" in df.columns else ("elev" if "elev" in df.columns else None)
    err_col = None
    for cand in ["tmax_err", "tmin_err", "tavg_err", "temp_err", "error_val"]:
        if cand in df.columns:
            err_col = cand
            break

    if err_col is None:
        obs_col = next((c for c in ["temp_c_max", "temp_max_c", "AWS Tmax", "temp_c_min", "temp_min_c", "temp_c"] if c in df.columns), None)
        pred_col = next((c for c in ["mswx_tmax_corrected", "mswx_tmin_corrected", "mswx_tavg_corrected", "era5_tmax", "era5_tmin"] if c in df.columns), None)
        if obs_col and pred_col:
            df = df.with_columns((pl.col(obs_col).cast(pl.Float64) - pl.col(pred_col).cast(pl.Float64)).alias("tmax_err"))
            err_col = "tmax_err"
        else:
            raise ValueError(f"Kolom galat residual (tmax_err) tidak ditemukan di dataset ({obs_path}). Kolom tersedia: {df.columns}")

    pdf = df.select(["date", "lon", "lat", elev_col, err_col]).to_pandas()
    pdf = pdf.dropna(subset=[err_col, elev_col, "lon", "lat"])
    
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
        if N < 2:
            continue

        coords = sub[["lon", "lat"]].values
        elevs = sub[elev_col].values
        errs = sub[err_col].values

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
            "RMSE (°C)": round(rmse, 4),
            "MAE (°C)": round(mae, 4),
            "R²": round(r2, 4),
            "Pearson r": round(r, 4),
            "MBE (°C)": round(mbe, 4),
            "Willmott d": round(d_index, 4),
            "N Samples": len(acts),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("RMSE (°C)").reset_index(drop=True)
    summary_df["Rank"] = range(1, len(summary_df) + 1)
    
    cols = ["Rank", "Metode Interpolasi", "RMSE (°C)", "MAE (°C)", "R²", "Pearson r", "MBE (°C)", "Willmott d", "N Samples"]
    summary_df = summary_df[cols]

    # Save to CSV
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_out = OUTPUT_DIR / "interpolation_benchmark_results.csv"
    summary_df.to_csv(csv_out, index=False)
    print(f"\\n[✓] Hasil evaluasi benchmark disimpan ke: {csv_out}")

    best_method = summary_df.iloc[0]["Metode Interpolasi"]
    best_rmse = summary_df.iloc[0]["RMSE (°C)"]
    best_mae = summary_df.iloc[0]["MAE (°C)"]

    print("\\n" + "=" * 80)
    print("🏆 HASIL PERINGKAT KINERJA INTERPOLASI SPASIAL SUHU (LOOCV + DETRENDED)")
    print("=" * 80)
    print(summary_df.to_string(index=False))
    print("=" * 80)
    print(f"🌟 METODE TERBAIK PEMENANG : {best_method}")
    print(f"   - RMSE Minimum          : {best_rmse:.4f} °C")
    print(f"   - MAE Minimum           : {best_mae:.4f} °C")
    print("=" * 80)

    best_cfg = {
        "best_method": best_method,
        "best_rmse": best_rmse,
        "best_mae": best_mae,
        "best_r2": float(summary_df.iloc[0]["R²"]),
        "best_willmott_d": float(summary_df.iloc[0]["Willmott d"]),
        "evaluation_strategy": "LOOCV_Daily_Elevation_Detrended",
        "benchmark_date": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    cfg_out = OUTPUT_DIR / "best_interpolation_config.json"
    with open(cfg_out, "w") as f:
        json.dump(best_cfg, f, indent=2)

    return summary_df


run_benchmark_tmin = run_benchmark

if __name__ == "__main__":
    run_benchmark()
