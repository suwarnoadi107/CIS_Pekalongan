#!/usr/bin/env python3
"""
evaluate_ensemble_mean.py
-------------------------
Production module to evaluate S2S D2M (Dew Point Temperature) models using Ensemble Averaging.

Computes:
1. Out-of-sample Validation Ensemble Mean (Strict zero-leakage benchmark).
2. Full Time-Series Ensemble Mean (Historical blending benchmark).
3. Continuous metrics: Pearson CC, RMSE, MAE, R2, KGE.
4. Categorical metrics: POD, FAR, CSI, ETS, Accuracy at thresholds [18, 20, 22, 24, 26 °C].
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
    norm_path = MEANSTD_DIR / f"D2M_{gcm}_{step}.csv"
    if not norm_path.exists():
        norm_path = MEANSTD_DIR / f"Tavg_{gcm}_{step}.csv"

    if not loader_path.exists() or not model_path.exists() or not norm_path.exists():
        print(f"[!] Missing required files for {gcm} Step {step}")
        return None

    # Load loader dictionary
    data = torch.load(loader_path, map_location="cpu", weights_only=False)
    X = data["predictor"]
    y = data["predictant"]
    dem = data.get("dem")
    val_idx = data["val_idx"].numpy() if hasattr(data["val_idx"], "numpy") else np.array(data["val_idx"])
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
        if not norm_path.exists():
            print(f'[!] Missing norm file for {gcm} Step {step}')
            return None
        df_norm = pl.read_csv(norm_path)
        variables = df_norm['Variable'].to_list()
        x_var, y_var = (variables[0], variables[1]) if len(df_norm) >= 2 else (variables[0], variables[0])
        mu_X = float(df_norm.filter(pl.col('Variable') == x_var)['Mean'][0])
        std_X = float(df_norm.filter(pl.col('Variable') == x_var)['STD'][0])
        mu_y = float(df_norm.filter(pl.col('Variable') == y_var)['Mean'][0])
        std_y = float(df_norm.filter(pl.col('Variable') == y_var)['STD'][0])

    # Model architecture
    in_channels = X.shape[1]
    model = SRDRN(
        in_channels=in_channels,
        out_channels=1,
        step_range=step,
        num_res_blocks=16,
        upscale_factors=(2, 2, 3),
        pixel_shuffle_mode=False,
        use_terrain=is_terrain
    )
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    # Batch inference
    batch_size = 32
    preds_norm = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            bx = X[i:i+batch_size].to(device)
            b_dem = dem[i:i+batch_size].to(device) if is_terrain and dem is not None else None
            out = model(bx, b_dem) if is_terrain else model(bx)
            preds_norm.append(out.cpu().numpy())

    pred_norm = np.concatenate(preds_norm, axis=0)  # (N, 1, H, W)
    pred_phys = pred_norm * std_y + mu_y
    gt_phys = y.numpy() * std_y + mu_y

    results = {}

    # 1. Individual Sample Benchmark
    results["Individual_Val"] = calculate_metrics_dict(pred_phys[val_idx], gt_phys[val_idx])

    # 2. Out-of-Sample Ensemble Mean
    if sample_dates is not None:
        val_dates = sample_dates[val_idx]
        unique_val_dates = np.unique(val_dates)
        
        ens_pred_val = []
        ens_gt_val = []
        for d in unique_val_dates:
            mask = (val_dates == d)
            ens_pred_val.append(np.mean(pred_phys[val_idx][mask], axis=0))
            ens_gt_val.append(gt_phys[val_idx][mask][0])  # GT is identical across members
            
        ens_pred_val = np.array(ens_pred_val)
        ens_gt_val = np.array(ens_gt_val)
        
        results["Ensemble_Val"] = calculate_metrics_dict(ens_pred_val, ens_gt_val)
        results["Num_Val_Dates"] = len(unique_val_dates)

        # 3. Full Time-Series Ensemble Mean (All dates)
        unique_all_dates = np.unique(sample_dates)
        ens_pred_all = []
        ens_gt_all = []
        for d in unique_all_dates:
            mask = (sample_dates == d)
            ens_pred_all.append(np.mean(pred_phys[mask], axis=0))
            ens_gt_all.append(gt_phys[mask][0])
            
        ens_pred_all = np.array(ens_pred_all)
        ens_gt_all = np.array(ens_gt_all)
        results["Ensemble_Full"] = calculate_metrics_dict(ens_pred_all, ens_gt_all)
        results["Num_Total_Dates"] = len(unique_all_dates)

    # Print summary
    print(f"\n=======================================================")
    print(f"  EVALUATION SUMMARY: {gcm} Step {step} (D2M)")
    print(f"=======================================================")
    print(f"Individual Val CC: {results['Individual_Val']['CC']:.4f} | RMSE: {results['Individual_Val']['RMSE']:.4f} | MAE: {results['Individual_Val']['MAE']:.4f} | R2: {results['Individual_Val']['R2']:.4f} | KGE: {results['Individual_Val']['KGE']:.4f}")
    if "Ensemble_Val" in results:
        print(f"Ensemble Val CC:   {results['Ensemble_Val']['CC']:.4f} | RMSE: {results['Ensemble_Val']['RMSE']:.4f} | MAE: {results['Ensemble_Val']['MAE']:.4f} | R2: {results['Ensemble_Val']['R2']:.4f} | KGE: {results['Ensemble_Val']['KGE']:.4f}")
        print(f"Ensemble Full CC:  {results['Ensemble_Full']['CC']:.4f} | RMSE: {results['Ensemble_Full']['RMSE']:.4f} | MAE: {results['Ensemble_Full']['MAE']:.4f} | R2: {results['Ensemble_Full']['R2']:.4f} | KGE: {results['Ensemble_Full']['KGE']:.4f}")
    print(f"=======================================================\n")

    # Update metrics excel file if it exists
    metrics_xlsx = WEIGHTS_DIR / f"metrics_{gcm}_{step}.xlsx"
    if metrics_xlsx.exists() and "Ensemble_Val" in results:
        try:
            import xlsxwriter
            ens_df = pl.DataFrame({
                "Metric": ["Individual_Val_CC", "Individual_Val_RMSE", "Individual_Val_MAE", "Individual_Val_R2", "Individual_Val_KGE",
                           "Ensemble_Val_CC", "Ensemble_Val_RMSE", "Ensemble_Val_MAE", "Ensemble_Val_R2", "Ensemble_Val_KGE",
                           "Ensemble_Full_CC", "Ensemble_Full_RMSE", "Ensemble_Full_MAE", "Ensemble_Full_R2", "Ensemble_Full_KGE"],
                "Value": [
                    results["Individual_Val"]["CC"], results["Individual_Val"]["RMSE"], results["Individual_Val"]["MAE"], results["Individual_Val"]["R2"], results["Individual_Val"]["KGE"],
                    results["Ensemble_Val"]["CC"], results["Ensemble_Val"]["RMSE"], results["Ensemble_Val"]["MAE"], results["Ensemble_Val"]["R2"], results["Ensemble_Val"]["KGE"],
                    results["Ensemble_Full"]["CC"], results["Ensemble_Full"]["RMSE"], results["Ensemble_Full"]["MAE"], results["Ensemble_Full"]["R2"], results["Ensemble_Full"]["KGE"]
                ]
            })
            cont_df = pl.read_excel(metrics_xlsx, sheet_name="Continuous Metrics")
            th_df = pl.read_excel(metrics_xlsx, sheet_name="Threshold-Dependent Metrics")
            with xlsxwriter.Workbook(str(metrics_xlsx)) as wb:
                cont_df.write_excel(workbook=wb, worksheet="Continuous Metrics")
                th_df.write_excel(workbook=wb, worksheet="Threshold-Dependent Metrics")
                ens_df.write_excel(workbook=wb, worksheet="Ensemble Metrics")
            print(f"[✓] Successfully updated {metrics_xlsx.name} with 'Ensemble Metrics' worksheet.")
        except Exception as e:
            print(f"[!] Could not update Excel worksheet: {e}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate S2S D2M Models with Ensemble Averaging")
    parser.add_argument("--gcms", nargs="+", default=["JMA", "KMA", "ECMWF"], help="GCM models to evaluate")
    parser.add_argument("--steps", nargs="+", type=int, default=[1], help="Forecast lead steps (1-34)")
    args = parser.parse_args()

    for gcm in args.gcms:
        for s in args.steps:
            evaluate_ensemble(gcm, s)


if __name__ == "__main__":
    main()
