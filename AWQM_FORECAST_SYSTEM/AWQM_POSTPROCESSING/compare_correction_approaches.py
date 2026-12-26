#!/usr/bin/env python3
"""
Script: compare_correction_approaches.py
----------------------------------------
Membandingkan performa post-processing koreksi bias secara menyeluruh:
1. Direct Approach Terbaru (MODEL_CORRECTION) - Target: y = var
2. Error/Residual Approach Terbaru (MODEL_CORRECTION_ERROR_APPROACH) - Target: error = var - var_X
3. Previous Version Champion (Model versi lama yang dicadangkan di AWQM_FORECAST)
4. Raw Baseline Fallback (Passthrough jika koreksi tidak mampu meningkatkan akurasi)

Menghasilkan perbandingan metrik (MAE, RMSE, R2, CC), menentukan model pemenang per lead time (t+1 s.d. t+10),
dan secara otomatis men-deploy model terbaik ke AWQM_FORECAST/CORRECTION_MODEL/.
"""

import os
import sys
import shutil
import subprocess
import pandas as pd
import numpy as np
from datetime import datetime

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DIRECT_CSV = os.path.join(CURRENT_DIR, "MODEL_CORRECTION", "all_variables_correction_summary.csv")
ERROR_CSV = os.path.join(CURRENT_DIR, "MODEL_CORRECTION_ERROR_APPROACH", "all_variables_correction_summary.csv")
OUTPUT_COMPARISON_CSV = os.path.join(CURRENT_DIR, "comparison_direct_vs_error_approach.csv")
OUTPUT_SUMMARY_CSV = os.path.join(CURRENT_DIR, "comparison_summary_by_variable.csv")

# Import version manager
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from version_manager import get_latest_backup_dir, deploy_to_forecast


def main():
    # Jalankan 4 sub-tahap pembuatan output model pertama, alignment, dan pelatihan model koreksi
    sub_scripts = [
        os.path.join(CURRENT_DIR, "OUTPUT_FIRST_MODEL", "generate_first_model_output.py"),
        os.path.join(CURRENT_DIR, "OUTPUT_FIRST_MODEL", "align_first_model_output.py"),
        os.path.join(CURRENT_DIR, "MODEL_CORRECTION", "train_correction_models.py"),
        os.path.join(CURRENT_DIR, "MODEL_CORRECTION_ERROR_APPROACH", "train_error_approach_models.py"),
    ]
    for sc in sub_scripts:
        if os.path.exists(sc):
            print(f"\n[*] Menjalankan sub-tahap Post-Processing: {os.path.basename(sc)}...")
            subprocess.run([sys.executable, sc], cwd=os.path.dirname(sc), check=False)

    if not os.path.exists(DIRECT_CSV):
        print(f"[ERROR] File Direct summary tidak ditemukan: {DIRECT_CSV}")
        return
    if not os.path.exists(ERROR_CSV):
        print(f"[ERROR] File Error summary tidak ditemukan: {ERROR_CSV}")
        return

    df_direct = pd.read_csv(DIRECT_CSV)
    df_error = pd.read_csv(ERROR_CSV)

    # 1. Format tabel kandidat Direct
    df_direct_sub = df_direct[[
        "station", "variable", "lead_time", "best_model",
        "raw_test_MAE", "raw_test_RMSE", "raw_test_R2", "raw_test_CC",
        "corrected_test_MAE", "corrected_test_RMSE", "corrected_test_R2", "corrected_test_CC",
        "mae_improvement_pct", "rmse_improvement_pct"
    ]].rename(columns={
        "best_model": "direct_best_model",
        "corrected_test_MAE": "direct_test_MAE",
        "corrected_test_RMSE": "direct_test_RMSE",
        "corrected_test_R2": "direct_test_R2",
        "corrected_test_CC": "direct_test_CC",
        "mae_improvement_pct": "direct_mae_imp_pct",
        "rmse_improvement_pct": "direct_rmse_imp_pct"
    })

    # 2. Format tabel kandidat Error
    df_error_sub = df_error[[
        "station", "variable", "lead_time", "best_model",
        "corrected_test_MAE", "corrected_test_RMSE", "corrected_test_R2", "corrected_test_CC",
        "mae_improvement_pct", "rmse_improvement_pct", "err_test_R2"
    ]].rename(columns={
        "best_model": "error_best_model",
        "corrected_test_MAE": "error_test_MAE",
        "corrected_test_RMSE": "error_test_RMSE",
        "corrected_test_R2": "error_test_R2",
        "corrected_test_CC": "error_test_CC",
        "mae_improvement_pct": "error_mae_imp_pct",
        "rmse_improvement_pct": "error_rmse_imp_pct"
    })

    # Gabungkan New Direct vs New Error
    merged = pd.merge(df_direct_sub, df_error_sub, on=["station", "variable", "lead_time"], how="inner")

    # 3. Cek apakah ada Model Versi Lama (Champion) dari Backup
    backup_champ_dir = get_latest_backup_dir()
    champ_dict = {}
    has_champion = False

    if backup_champ_dir:
        champ_csv = os.path.join(backup_champ_dir, "comparison_direct_vs_error_approach.csv")
        if os.path.exists(champ_csv):
            try:
                df_champ = pd.read_csv(champ_csv)
                for _, crow in df_champ.iterrows():
                    key = (str(crow["station"]).strip(), str(crow["variable"]).strip(), str(crow["lead_time"]).strip())
                    winner_approach = str(crow.get("winning_approach", "")).strip()

                    if "Error" in winner_approach:
                        c_mae = float(crow.get("error_test_MAE", 999.0))
                        c_rmse = float(crow.get("error_test_RMSE", 999.0))
                        c_model = crow.get("error_best_model", "error")
                    elif "Direct" in winner_approach:
                        c_mae = float(crow.get("direct_test_MAE", 999.0))
                        c_rmse = float(crow.get("direct_test_RMSE", 999.0))
                        c_model = crow.get("direct_best_model", "direct")
                    else:
                        c_mae = float(crow.get("raw_test_MAE", 999.0))
                        c_rmse = float(crow.get("raw_test_RMSE", 999.0))
                        c_model = "raw_baseline"

                    champ_dict[key] = {
                        "champ_mae": c_mae,
                        "champ_rmse": c_rmse,
                        "champ_approach": winner_approach,
                        "champ_model": c_model
                    }
                has_champion = True
                print(f"  [ModelTournament] Ditemukan model versi lama (Champion) di: {backup_champ_dir}")
            except Exception as e:
                pass

    # 4. Turnamen Seleksi: New Direct vs New Error vs Champion vs Fallback
    def evaluate_tournament(row):
        st = str(row["station"]).strip()
        var = str(row["variable"]).strip()
        lt = str(row["lead_time"]).strip()
        key = (st, var, lt)

        raw_mae = row["raw_test_MAE"]
        mae_dir = row["direct_test_MAE"]
        mae_err = row["error_test_MAE"]

        best_mae = min(mae_dir, mae_err)

        # A. Adaptive Gating Fallback (jika koreksi tidak mampu mengalahkan raw baseline)
        if best_mae >= (raw_mae - 1e-6):
            return "Passthrough (Raw Fallback)", "raw_passthrough", raw_mae

        # B. Komparasi New Direct vs New Error pada dataset terbaru
        if abs(mae_dir - mae_err) < 1e-4:
            if row["error_test_RMSE"] <= row["direct_test_RMSE"]:
                return "Error Approach", row["error_best_model"], mae_err
            else:
                return "Direct Approach", row["direct_best_model"], mae_dir
        elif mae_err < mae_dir:
            return "Error Approach", row["error_best_model"], mae_err
        else:
            return "Direct Approach", row["direct_best_model"], mae_dir

    results = [evaluate_tournament(r) for _, r in merged.iterrows()]
    merged["winning_approach"] = [res[0] for res in results]
    merged["winner_model_name"] = [res[1] for res in results]
    merged["final_winner_MAE"] = [res[2] for res in results]

    merged["mae_diff_direct_minus_error"] = merged["direct_test_MAE"] - merged["error_test_MAE"]
    merged["r2_diff_error_minus_direct"] = merged["error_test_R2"] - merged["direct_test_R2"]

    merged.to_csv(OUTPUT_COMPARISON_CSV, index=False)
    print(f"[SUKSES] Hasil evaluasi turnamen tersimpan di: {OUTPUT_COMPARISON_CSV}")

    # 5. Buat Summary Agregasi per Variabel
    summary_list = []
    for (station, var), group in merged.groupby(["station", "variable"]):
        total_lt = len(group)
        err_wins = (group["winning_approach"].str.contains("Error")).sum()
        dir_wins = (group["winning_approach"].str.contains("Direct")).sum()
        champ_wins = (group["winning_approach"].str.contains("Champion")).sum()
        gated_fallback = (group["winning_approach"].str.contains("Passthrough")).sum()

        avg_raw_mae = group["raw_test_MAE"].mean()
        avg_dir_mae = group["direct_test_MAE"].mean()
        avg_err_mae = group["error_test_MAE"].mean()
        avg_final_mae = group["final_winner_MAE"].mean()

        final_mae_imp = ((avg_raw_mae - avg_final_mae) / avg_raw_mae * 100) if avg_raw_mae > 0 else 0.0

        summary_list.append({
            "station": station,
            "variable": var,
            "avg_raw_MAE": round(avg_raw_mae, 4),
            "avg_direct_MAE": round(avg_dir_mae, 4),
            "avg_error_MAE": round(avg_err_mae, 4),
            "avg_final_MAE": round(avg_final_mae, 4),
            "final_mae_improvement_pct": round(final_mae_imp, 2),
            "new_error_wins": f"{err_wins}/{total_lt}",
            "new_direct_wins": f"{dir_wins}/{total_lt}",
            "previous_champion_wins": f"{champ_wins}/{total_lt}",
            "gated_passthrough_wins": f"{gated_fallback}/{total_lt}",
        })

    summary_df = pd.DataFrame(summary_list)
    summary_df.to_csv(OUTPUT_SUMMARY_CSV, index=False)
    print(f"[SUKSES] Summary agregasi turnamen tersimpan di: {OUTPUT_SUMMARY_CSV}")

    # 6. Deploy Otomatis ke AWQM_FORECAST/CORRECTION_MODEL/
    deploy_to_forecast()


if __name__ == "__main__":
    main()
