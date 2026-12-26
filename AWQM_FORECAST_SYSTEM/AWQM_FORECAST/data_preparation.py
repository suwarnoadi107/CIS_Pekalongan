"""
data_preparation.py
-------------------
Data preparation module for AWQM_FORECAST.
Loads clean station datasets (AWQ/AWS) and Copernicus Marine daily models,
formats time index, and prepares the operational input matrix.
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple

try:
    from config import clean_dataset_dir, STATION_PAIRS
except ImportError:
    from .config import clean_dataset_dir, STATION_PAIRS


class DataPreparation:
    """
    Menyiapkan dataset observasi bersih dan model laut untuk keperluan inferensi harian.
    """
    def __init__(self, clean_dir: Optional[str] = None):
        self.clean_dir = Path(clean_dir) if clean_dir else Path(clean_dataset_dir)

    def load_station_data(self, awq_station: str) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
        """
        Memuat DataFrame AWQ, AWS pasangan, dan Copernicus Marine untuk stasiun terkait.
        """
        stn_cfg = STATION_PAIRS.get(awq_station)
        if not stn_cfg:
            raise ValueError(f"Stasiun tidak dikenal: {awq_station}")

        aws_station = stn_cfg["aws"]
        marine_filename = stn_cfg["marine"]

        awq_file = self.clean_dir / f"{awq_station}.csv"
        aws_file = self.clean_dir / f"{aws_station}.csv"
        marine_file = self.clean_dir / marine_filename

        df_awq = pd.read_csv(awq_file) if awq_file.exists() else None
        df_aws = pd.read_csv(aws_file) if aws_file.exists() else None
        df_marine = pd.read_csv(marine_file) if marine_file.exists() else None

        for df in [df_awq, df_aws, df_marine]:
            if df is not None:
                date_col = None
                for candidate in ["Waktu", "waktu", "Time", "time", "Date", "date", "tanggal"]:
                    if candidate in df.columns:
                        date_col = candidate
                        break
                if date_col:
                    df[date_col] = pd.to_datetime(df[date_col])
                    if date_col != "Waktu":
                        df.rename(columns={date_col: "Waktu"}, inplace=True)

        return df_awq, df_aws, df_marine

    def prepare_merged_dataset(self, awq_station: str) -> pd.DataFrame:
        """
        Menggabungkan dataset AWQ, AWS, dan Marine berdasarkan kolom waktu 'Waktu' harian.
        """
        df_awq, df_aws, df_marine = self.load_station_data(awq_station)
        if df_awq is None:
            raise FileNotFoundError(f"Dataset AWQ untuk {awq_station} tidak ditemukan di {self.clean_dir}")

        merged = df_awq.copy()

        if df_aws is not None:
            aws_cols = [c for c in df_aws.columns if c != "Waktu"]
            merged = pd.merge(merged, df_aws[["Waktu"] + aws_cols], on="Waktu", how="left")

        if df_marine is not None:
            marine_cols = [c for c in df_marine.columns if c not in ["Waktu", "lat", "lon", "time"]]
            rename_map = {c: f"copernicus_{c}" if not c.startswith("copernicus_") else c for c in marine_cols}
            df_marine_renamed = df_marine[["Waktu"] + marine_cols].rename(columns=rename_map)
            merged = pd.merge(merged, df_marine_renamed, on="Waktu", how="left")

        # Merge Multi-AWS Watershed Daily Rainfall (AWS1, AWS2, AWS3, AWS4)
        for stn_id in ["AWS1", "AWS2", "AWS3", "AWS4"]:
            stn_path = self.clean_dir / f"{stn_id}.csv"
            if stn_path.exists():
                try:
                    s_df = pd.read_csv(stn_path)
                    t_c = "Time" if "Time" in s_df.columns else ("Waktu" if "Waktu" in s_df.columns else None)
                    r_c = "Curah Hujan (mm/hari)" if "Curah Hujan (mm/hari)" in s_df.columns else (
                        "Curah Hujan (mm/jam)" if "Curah Hujan (mm/jam)" in s_df.columns else None
                    )
                    if t_c and r_c:
                        s_df["Waktu"] = pd.to_datetime(s_df[t_c], errors="coerce").dt.floor("D")
                        s_sub = s_df[["Waktu", r_c]].dropna(subset=["Waktu"]).drop_duplicates(subset=["Waktu"])
                        s_sub = s_sub.rename(columns={r_c: f"{stn_id}_rain_mm_d"})
                        merged = pd.merge(merged, s_sub, on="Waktu", how="left")
                except Exception:
                    pass

        # Merge Cross-Station AWQ Estuarine Coupling (AWQ1 <-> AWQ2 <-> AWQ3)
        for peer_awq in ["AWQ1", "AWQ2", "AWQ3"]:
            if peer_awq == awq_station:
                continue
            peer_path = self.clean_dir / f"{peer_awq}.csv"
            if peer_path.exists():
                try:
                    p_df = pd.read_csv(peer_path)
                    t_c = "Time" if "Time" in p_df.columns else ("Waktu" if "Waktu" in p_df.columns else None)
                    if t_c:
                        p_df["Waktu"] = pd.to_datetime(p_df[t_c], errors="coerce").dt.floor("D")
                        peer_cols = [c for c in ["Pasang Surut (cm)", "DO (mg/L)", "BOD5 (mg/L)", "COD (mg/L)", "Salinitas (ppt)", "EC (µS/cm)", "pH"] if c in p_df.columns]
                        if peer_cols:
                            p_sub = p_df[["Waktu"] + peer_cols].dropna(subset=["Waktu"]).drop_duplicates(subset=["Waktu"])
                            rename_peer = {c: f"peer_{peer_awq}_{c}" for c in peer_cols}
                            merged = pd.merge(merged, p_sub.rename(columns=rename_peer), on="Waktu", how="left")
                except Exception:
                    pass

        merged.sort_values("Waktu", inplace=True)
        merged.reset_index(drop=True, inplace=True)
        return merged
