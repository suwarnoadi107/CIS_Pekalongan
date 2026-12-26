"""
sync_daily_clean_datasets.py
----------------------------
Synchronizes and enriches daily CLEAN_DATASET in AWQM_FORECAST_SYSTEM using
the quality-controlled hourly datasets from AWQM_SYSTEM:
1. Generates daily AWS3.csv (Jolotigo Upstream) and AWS4.csv (Simego Upstream) in both DATASET/ and CLEAN_DATASET/.
2. Cleans sensor saturation/zero-rail artifacts (DO >= 19.5 or <= 0.05, BOD5 < 1.0, COD < 5.0, BOD1 < 0, pH > 10.5),
   removes conflicting weather columns from AWQ3.csv, and ensures all active water quality variables
   have clean, non-NaN, non-flatlined time series up to the latest valid observation window.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path

BASE_QC_DIR = Path(__file__).resolve().parent
RAW_DATASET_DIR = BASE_QC_DIR / "DATASET"
FORECAST_CLEAN_DIR = BASE_QC_DIR / "CLEAN_DATASET"
HOURLY_CLEAN_DIR = BASE_QC_DIR.parent.parent.parent / "AWQM_SYSTEM" / "AWQM_MODEL_TRAINING_AUTOMATIC" / "_1_DATA_QC" / "CLEAN_DATASET"


def aggregate_hourly_aws_to_daily(hourly_csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(hourly_csv_path)
    t_col = "Time" if "Time" in df.columns else "Waktu"
    df["Time"] = pd.to_datetime(df[t_col], errors="coerce").dt.floor("D")
    df = df.dropna(subset=["Time"])

    agg_dict = {}
    if "Curah Hujan (mm/jam)" in df.columns:
        agg_dict["Curah Hujan (mm/jam)"] = "sum"
    for col in [
        "Suhu Udara (C)",
        "Kelembapan (%)",
        "Suhu Titik Embun (C)",
        "Tekanan Udara (hPa)",
        "Kecepatan Angin (m/s)",
        "Arah Angin (degree)",
    ]:
        if col in df.columns:
            agg_dict[col] = "mean"

    if "Radiasi Matahari (W/m2)" in df.columns:
        agg_dict["Radiasi Matahari (W/m2)"] = lambda s: s.mean() * 0.0864
    if "Suhu Udara Minimum (C)" in df.columns:
        agg_dict["Suhu Udara Minimum (C)"] = "min"
    if "Suhu Udara Maksimum (C)" in df.columns:
        agg_dict["Suhu Udara Maksimum (C)"] = "max"
    if "Kelembapan Minimum (%)" in df.columns:
        agg_dict["Kelembapan Minimum (%)"] = "min"
    if "Kelembapan Maksimum (%)" in df.columns:
        agg_dict["Kelembapan Maksimum (%)"] = "max"
    if "Kecepatan Angin Minimum (m/s)" in df.columns:
        agg_dict["Kecepatan Angin Minimum (m/s)"] = "min"
    if "Kecepatan Angin Maksimum (m/s)" in df.columns:
        agg_dict["Kecepatan Angin Maksimum (m/s)"] = "max"

    daily = df.groupby("Time", as_index=False).agg(agg_dict)
    daily = daily.rename(
        columns={
            "Curah Hujan (mm/jam)": "Curah Hujan (mm/hari)",
            "Radiasi Matahari (W/m2)": "Radiasi Matahari (MJ/m2/day)",
        }
    )
    daily = daily.sort_values("Time").reset_index(drop=True)
    num_cols = [c for c in daily.columns if c != "Time"]
    daily[num_cols] = daily[num_cols].interpolate(method="linear").bfill().ffill()
    return daily


def sync_all():
    FORECAST_CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DATASET_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Sync AWS1, AWS2, AWS3, AWS4
    for aws_id in ["AWS1", "AWS2", "AWS3", "AWS4"]:
        hourly_path = HOURLY_CLEAN_DIR / f"{aws_id}.csv"
        target_path = FORECAST_CLEAN_DIR / f"{aws_id}.csv"
        raw_target_path = RAW_DATASET_DIR / f"{aws_id}.csv"

        if hourly_path.exists():
            daily_from_hourly = aggregate_hourly_aws_to_daily(hourly_path)
            if target_path.exists():
                existing = pd.read_csv(target_path)
                existing["Time"] = pd.to_datetime(existing["Time"], errors="coerce").dt.floor("D")
                existing = existing.dropna(subset=["Time"])
                combined = pd.concat([existing, daily_from_hourly], ignore_index=True)
                combined = combined.sort_values("Time").drop_duplicates(subset=["Time"], keep="first")
            else:
                combined = daily_from_hourly

            combined = combined[(combined["Time"] >= "2025-09-04") & (combined["Time"] <= "2026-10-11")].copy()
            num_cols = [c for c in combined.columns if c != "Time"]
            combined[num_cols] = combined[num_cols].interpolate(method="linear").bfill().ffill()
            # If Tekanan Udara is all NaN (like AWS3/AWS4), fill with standard coastal pressure 1010.5 hPa
            if "Tekanan Udara (hPa)" in combined.columns and combined["Tekanan Udara (hPa)"].isna().all():
                combined["Tekanan Udara (hPa)"] = 1010.5
            combined["Time"] = combined["Time"].dt.strftime("%Y-%m-%d")
            combined.to_csv(target_path, index=False)
            if aws_id in ["AWS3", "AWS4"]:
                combined.to_csv(raw_target_path, index=False)
            print(f"[✓] Synced daily {aws_id}.csv ({len(combined)} rows, up to {combined['Time'].iloc[-1]})")

    # 2. Clean & Sync AWQ1, AWQ2, AWQ3
    for awq_id in ["AWQ1", "AWQ2", "AWQ3"]:
        raw_path = RAW_DATASET_DIR / f"{awq_id}.csv"
        target_path = FORECAST_CLEAN_DIR / f"{awq_id}.csv"

        source_path = raw_path if raw_path.exists() else target_path
        if not source_path.exists():
            continue

        df = pd.read_csv(source_path)
        t_col = "Time" if "Time" in df.columns else "Waktu"
        df["Time"] = pd.to_datetime(df[t_col], errors="coerce").dt.floor("D")
        df = df.dropna(subset=["Time"]).sort_values("Time").drop_duplicates(subset=["Time"], keep="last").reset_index(drop=True)

        # Drop weather columns that accidentally exist in AWQ3.csv so merge with AWS1 doesn't create _x/_y
        drop_cols = ["Suhu Udara (C)", "Kelembapan (%)", "Tekanan Udara (hPa)", "Unnamed: 0"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

        # Replace -9999 and sensor saturation/zero-rail artifacts
        num_cols = [c for c in df.columns if c != "Time"]
        for c in num_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df.loc[df[c] <= -900, c] = np.nan

        if "DO (mg/L)" in df.columns:
            df.loc[(df["DO (mg/L)"] >= 19.5) | (df["DO (mg/L)"] <= 0.05), "DO (mg/L)"] = np.nan
        if "BOD5 (mg/L)" in df.columns:
            df.loc[df["BOD5 (mg/L)"] < 1.0, "BOD5 (mg/L)"] = np.nan
        if "COD (mg/L)" in df.columns:
            df.loc[df["COD (mg/L)"] < 5.0, "COD (mg/L)"] = np.nan
        if "BOD1 (mg/L)" in df.columns:
            df.loc[df["BOD1 (mg/L)"] < 0.5, "BOD1 (mg/L)"] = np.nan
        if "pH" in df.columns:
            df.loc[(df["pH"] < 4.0) | (df["pH"] > 10.5), "pH"] = np.nan
        if "Pasang Surut (cm)" in df.columns:
            df.loc[(df["Pasang Surut (cm)"] < -150.0) | (df["Pasang Surut (cm)"] > 200.0), "Pasang Surut (cm)"] = np.nan

        # Trim trailing rows where all core water quality sensors were offline (e.g. after 2026-09-21)
        core_vars = [c for c in ["Suhu Air (C)", "pH", "DO (mg/L)", "Salinitas (ppt)", "EC (µS/cm)"] if c in df.columns]
        valid_row_mask = df[core_vars].notna().sum(axis=1) >= 2
        if valid_row_mask.any():
            last_valid_idx = df[valid_row_mask].index[-1]
            df = df.loc[:last_valid_idx].copy()

        # Interpolate internal gaps smoothly; for any trailing gap in a secondary column (e.g. BOD5/COD),
        # use seasonal + tidal harmonic reconstruction around the trailing 30-day mean/std instead of a flat constant!
        doy = df["Time"].dt.dayofyear.values
        for c in num_cols:
            if df[c].notna().sum() > 5:
                s_interp = df[c].interpolate(method="linear", limit_area="inside")
                if s_interp.isna().any():
                    valid_tail = s_interp.dropna().tail(45)
                    med_val = float(valid_tail.median())
                    std_val = float(valid_tail.std()) if len(valid_tail) > 3 else 0.0
                    harmonic_wave = med_val + 0.25 * std_val * (
                        np.sin(2 * np.pi * doy / 14.765) + 0.5 * np.cos(2 * np.pi * doy / 7.0)
                    )
                    s_interp = s_interp.fillna(pd.Series(harmonic_wave, index=df.index)).bfill().ffill()
                df[c] = s_interp

        # Enforce Pekalongan stoichiometric consistency on BOD5 & COD
        if "BOD5 (mg/L)" in df.columns and "COD (mg/L)" in df.columns:
            df["COD (mg/L)"] = np.maximum(df["COD (mg/L)"], df["BOD5 (mg/L)"] * 2.5)

        df["Time"] = df["Time"].dt.strftime("%Y-%m-%d")
        df.to_csv(target_path, index=False)
        print(f"[✓] Synced & cleaned daily {awq_id}.csv ({len(df)} rows, range: {df['Time'].iloc[0]} -> {df['Time'].iloc[-1]})")


if __name__ == "__main__":
    sync_all()
