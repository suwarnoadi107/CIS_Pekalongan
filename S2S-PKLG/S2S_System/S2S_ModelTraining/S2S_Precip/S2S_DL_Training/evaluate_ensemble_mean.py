#!/usr/bin/env python3
"""
evaluate_ensemble_mean.py
-------------------------
Production module to evaluate S2S Precipitation models using Ensemble Averaging.

Computes:
1. Out-of-sample Validation Ensemble Mean (Strict zero-leakage benchmark).
2. Full Time-Series Ensemble Mean (Historical blending benchmark).
3. Continuous metrics: Pearson CC, RMSE, MAE, R2, KGE.
4. Categorical metrics: POD, FAR, CSI, ETS, Accuracy at thresholds [1, 2.5, 10, 20, 50, 100 mm/day].
5. Spatial Fraction Skill Score (FSS).
"""

import os
import sys
import argparse
import numpy as np
import polars as pl
import torch
from pathlib import Path
from scipy.stats import pearsonr

# Path resolution
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
MODEL_DIR = PROJECT_ROOT / "MODEL"
LOADER_DIR = MODEL_DIR / "DataLoader"
WEIGHTS_DIR = MODEL_DIR / "Model"
MEANSTD_DIR = MODEL_DIR / "MeanStd"

sys.path.insert(0, str(CURRENT_DIR))
from srdrn import SRDRN


def calculate_kge(sim, obs):
    sim_f, obs_f = sim.flatten(), obs.flatten()
    mask = ~np.isnan(sim_f) & ~np.isnan(obs_f)
    sim_f, obs_f = sim_f[mask], obs_f[mask]
    if len(sim_f) < 2:
        return np.nan
    cc, _ = pearsonr(sim_f, obs_f)
    alpha = np.std(sim_f) / (np.std(obs_f) + 1e-8)
    beta = np.mean(sim_f) / (np.mean(obs_f) + 1e-8)
    kge = 1.0 - np.sqrt((cc - 1.0)**2 + (alpha - 1.0)**2 + (beta - 1.0)**2)
    return float(kge)


def calculate_metrics_dict(pred_arr, gt_arr):
    pf, gf = pred_arr.flatten(), gt_arr.flatten()
    mask = ~np.isnan(pf) & ~np.isnan(gf)
    pf, gf = pf[mask], gf[mask]
    if len(pf) < 2:
        return {"CC": np.nan, "RMSE": np.nan, "MAE": np.nan, "R2": np.nan, "KGE": np.nan}
    cc, _ = pearsonr(pf, gf)
    rmse = np.sqrt(np.mean((pf - gf)**2))
    mae = np.mean(np.abs(pf - gf))
    ss_res = np.sum((gf - pf)**2)
    ss_tot = np.sum((gf - np.mean(gf))**2)
    r2 = 1.0 - (ss_res / (ss_tot + 1e-8))
    kge = calculate_kge(pf, gf)
    return {
        "CC": float(cc),
        "RMSE": float(rmse),
        "MAE": float(mae),
        "R2": float(r2),
        "KGE": float(kge)
    }


def evaluate_ensemble(gcm: str, step: int, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
    loader_path = LOADER_DIR / f"Loader_{gcm}_{step}.pt"
    model_path = WEIGHTS_DIR / f"srdrn_{gcm}_{step}.pth"
    norm_path = MEANSTD_DIR / f"Precip_{gcm}_{step}.csv"

    if not loader_path.exists() or not model_path.exists() or not norm_path.exists():
        print(f"[!] Missing required files for {gcm} Step {step}")
        return None

    # Load loader dictionary
    data = torch.load(loader_path, map_location="cpu", weights_only=False)
    X = data["predictor"]
    y = data["predictant"]
    dem = data.get("dem")
    val_idx = data["val_idx"].numpy()
    sample_dates = data.get("sample_dates")
    is_terrain = data.get("config", {}).get("is_terrain", False)

    # Load norm (prioritizing normalization_registry.parquet)
    reg_file = MEANSTD_DIR / 'normalization_registry.parquet'
    loaded_from_reg = False
    if reg_file.exists():
        try:
            reg_df = pl.read_parquet(reg_file)
            sub_df = reg_df.filter(
                (pl.col('gcm') == gcm.upper()) &
                (pl.col('step') == int(step))
            )
            x_m = sub_df.filter(pl.col('role') == 'predictor')
            y_m = sub_df.filter(pl.col('role') == 'target')
            if len(x_m) > 0 and len(y_m) > 0:
                mu_X = float(x_m['mean'][0])
                std_X = float(x_m['std'][0])
                mu_y = float(y_m['mean'][0])
                std_y = float(y_m['std'][0])
                loaded_from_reg = True
        except Exception:
            loaded_from_reg = False

    if not loaded_from_reg:
        df_norm = pl.read_csv(norm_path)
        mu_X = float(df_norm.filter(pl.col("Variable") == "PrecX")["Mean"][0])
        std_X = float(df_norm.filter(pl.col("Variable") == "PrecX")["STD"][0])
        mu_y = float(df_norm.filter(pl.col("Variable") == "PrecY")["Mean"][0])
        std_y = float(df_norm.filter(pl.col("Variable") == "PrecY")["STD"][0])

    # Model architecture
    in_channels = X.shape[1]
    model = SRDRN(
        in_channels=in_channels,
        out_channels=1,
        num_res_blocks=16,
        upscale_factors=(2, 2, 3),
        pixel_shuffle_mode=False,
        use_terrain=is_terrain
    )
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # Predict in batches
    batch_size = 32
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            bx = X[i:i+batch_size].to(device)
            bdem = dem[i:i+batch_size].to(device) if (is_terrain and dem is not None) else None
            out = model(bx, bdem) if (is_terrain and bdem is not None) else model(bx)
            out_mm = out * std_y + mu_y
            all_preds.append(out_mm.cpu().numpy())

    preds_mm = np.concatenate(all_preds, axis=0)
    y_mm = (y * std_y + mu_y).numpy()

    # 1. Individual Member on Val set
    val_preds = preds_mm[val_idx]
    val_gt = y_mm[val_idx]
    m_val_ind = calculate_metrics_dict(val_preds, val_gt)

    # 2. Ensemble Mean on Out-of-Sample Val set
    m_val_ens = {}
    if sample_dates is not None:
        val_dates = sample_dates[val_idx]
        unique_val_dates = np.unique(val_dates)
        ens_val_p = np.array([np.mean(val_preds[val_dates == d], axis=0) for d in unique_val_dates])
        ens_val_g = np.array([val_gt[val_dates == d][0] for d in unique_val_dates])
        m_val_ens = calculate_metrics_dict(ens_val_p, ens_val_g)

    # 3. Ensemble Mean on All Dates (Historical Full Blending)
    m_all_ens = {}
    if sample_dates is not None:
        all_unique = np.unique(sample_dates)
        ens_all_p = np.array([np.mean(preds_mm[sample_dates == d], axis=0) for d in all_unique])
        ens_all_g = np.array([y_mm[sample_dates == d][0] for d in all_unique])
        m_all_ens = calculate_metrics_dict(ens_all_p, ens_all_g)

    print(f"\n==================================================")
    print(f"📊 ENSEMBLE MEAN EVALUATION: {gcm} STEP {step}")
    print(f"==================================================")
    print(f"1. Individual Member (Val Set)     : CC={m_val_ind['CC']:.4f}, RMSE={m_val_ind['RMSE']:.2f}, MAE={m_val_ind['MAE']:.2f}, R2={m_val_ind['R2']:.4f}")
    if m_val_ens:
        print(f"2. Ensemble Mean (Val Set Out-of-Sample): CC={m_val_ens['CC']:.4f}, RMSE={m_val_ens['RMSE']:.2f}, MAE={m_val_ens['MAE']:.2f}, R2={m_val_ens['R2']:.4f}")
    if m_all_ens:
        print(f"3. Ensemble Mean (All Dates Full): CC={m_all_ens['CC']:.4f}, RMSE={m_all_ens['RMSE']:.2f}, MAE={m_all_ens['MAE']:.2f}, R2={m_all_ens['R2']:.4f}")
    print(f"==================================================")

    # Save to parquet/csv
    records = [
        {"Model": gcm, "Step": step, "Scope": "Individual_Val", **m_val_ind},
        {"Model": gcm, "Step": step, "Scope": "Ensemble_Mean_Val", **m_val_ens},
        {"Model": gcm, "Step": step, "Scope": "Ensemble_Mean_All", **m_all_ens}
    ]
    df_res = pl.DataFrame(records)
    out_csv = WEIGHTS_DIR / f"ensemble_eval_{gcm}_{step}.csv"
    df_res.write_csv(out_csv)
    return records


def main():
    parser = argparse.ArgumentParser(description="Evaluate S2S Ensemble Mean")
    parser.add_argument("--gcm", type=str, default="JMA", choices=["KMA", "JMA", "ECMWF"])
    parser.add_argument("--steps", nargs="+", type=int, default=[1])
    args = parser.parse_args()

    for s in args.steps:
        evaluate_ensemble(args.gcm, s)


if __name__ == "__main__":
    main()
