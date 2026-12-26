"""
obs_history_connector.py
------------------------
Read-only loader for historical daily clean datasets (AWQ1-3, AWS1-4, MARINE)
from AWQM_FORECAST_SYSTEM/.../CLEAN_DATASET.

Standardizes AWS column names to the exact S2S climate naming schema
(Jeruksari_Precip, Krapyak_Tavg, etc.) so historical training features and
operational S2S inference features share one unified contract.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd

from config_s2s import (
    CLEAN_DATASET_DIR,
    AWS_TO_S2S_LOC,
    STATION_CONFIG,
    WATERSHED_WEIGHTS_WEST,
    WATERSHED_WEIGHTS_EAST,
)


AWS_COL_MAP = {
    "Curah Hujan (mm/hari)": "Precip",
    "Suhu Udara (C)": "Tavg",
    "Suhu Udara Minimum (C)": "Tmin",
    "Suhu Udara Maksimum (C)": "Tmax",
    "Suhu Titik Embun (C)": "D2M",
    "Kelembapan (%)": "RH",
    "Radiasi Matahari (MJ/m2/day)": "SSRD",
    "Kecepatan Angin (m/s)": "Wind",
}


class ObsHistoryConnector:
    def __init__(self, clean_dir: Optional[Path] = None):
        self.clean_dir = Path(clean_dir) if clean_dir else CLEAN_DATASET_DIR

    @staticmethod
    def _load_csv_dated(path: Path) -> Optional[pd.DataFrame]:
        if not path.exists():
            return None
        df = pd.read_csv(path)
        tcol = None
        for cand in ["Waktu", "Time", "time", "Date", "date", "tanggal"]:
            if cand in df.columns:
                tcol = cand
                break
        if tcol is None:
            return None
        df["Waktu"] = pd.to_datetime(df[tcol], errors="coerce").dt.floor("D")
        df = df.dropna(subset=["Waktu"]).drop_duplicates(subset=["Waktu"]).sort_values("Waktu").reset_index(drop=True)
        if tcol != "Waktu" and tcol in df.columns:
            df = df.drop(columns=[tcol])
        return df

    def load_all_aws_standardized(self) -> pd.DataFrame:
        """Loads AWS1-4 and merges them onto a continuous daily calendar using S2S location names."""
        merged: Optional[pd.DataFrame] = None
        for aws_id, loc_name in AWS_TO_S2S_LOC.items():
            df = self._load_csv_dated(self.clean_dir / f"{aws_id}.csv")
            if df is None:
                continue
            rename_dict = {}
            keep_cols = ["Waktu"]
            for src_col, short_name in AWS_COL_MAP.items():
                if src_col in df.columns:
                    rename_dict[src_col] = f"{loc_name}_{short_name}"
                    keep_cols.append(src_col)
            sub = df[keep_cols].rename(columns=rename_dict)
            if merged is None:
                merged = sub
            else:
                merged = merged.merge(sub, on="Waktu", how="outer")

        if merged is None or merged.empty:
            raise FileNotFoundError(f"Dataset AWS tidak ditemukan di {self.clean_dir}")

        merged = merged.sort_values("Waktu").reset_index(drop=True)
        # Reindex to continuous daily grid so rolling windows (3d/7d/14d) are exact
        full_dates = pd.date_range(merged["Waktu"].min(), merged["Waktu"].max(), freq="D")
        merged = merged.set_index("Waktu").reindex(full_dates).rename_axis("Waktu").reset_index()

        # Fill isolated missing weather readings conservatively
        for c in merged.columns:
            if c == "Waktu":
                continue
            if c.endswith("_Precip"):
                merged[c] = pd.to_numeric(merged[c], errors="coerce").fillna(0.0).clip(lower=0.0)
            else:
                s = pd.to_numeric(merged[c], errors="coerce")
                merged[c] = s.interpolate(limit=3).ffill().bfill()

        # Append identical watershed aggregates as S2SClimateConnector
        r_jrk = merged.get("Jeruksari_Precip", pd.Series(0.0, index=merged.index))
        r_krp = merged.get("Krapyak_Precip", pd.Series(0.0, index=merged.index))
        r_jlt = merged.get("Jolotigo_Precip", pd.Series(0.0, index=merged.index))
        r_smg = merged.get("Simego_Precip", pd.Series(0.0, index=merged.index))

        l_west = (
            WATERSHED_WEIGHTS_WEST["Jeruksari"] * r_jrk
            + WATERSHED_WEIGHTS_WEST["Jolotigo"] * r_jlt
            + WATERSHED_WEIGHTS_WEST["Simego"] * r_smg
            + WATERSHED_WEIGHTS_WEST["Krapyak"] * r_krp
        )
        l_east = (
            WATERSHED_WEIGHTS_EAST["Krapyak"] * r_krp
            + WATERSHED_WEIGHTS_EAST["Simego"] * r_smg
            + WATERSHED_WEIGHTS_EAST["Jolotigo"] * r_jlt
            + WATERSHED_WEIGHTS_EAST["Jeruksari"] * r_jrk
        )
        coastal_active = (r_krp >= 10.0) | (r_jrk >= 10.0)
        upstream_active = (r_jlt >= 12.0) | (r_smg >= 12.0)
        n_active = (
            (r_krp >= 8.0).astype(int)
            + (r_jrk >= 8.0).astype(int)
            + (r_jlt >= 8.0).astype(int)
            + (r_smg >= 8.0).astype(int)
        )
        phi = np.where(coastal_active & upstream_active, 1.35, np.where(n_active >= 3, 1.20, 1.00))

        merged["L_watershed_west_mm"] = l_west
        merged["L_watershed_east_mm"] = l_east
        merged["Phi_multi"] = phi
        merged["effective_rain_west_mm"] = l_west * phi
        merged["effective_rain_east_mm"] = l_east * phi
        merged["upstream_rain_mm"] = 0.5 * (r_jlt + r_smg)

        # Synthetic heavy-rain indicator proxies matching S2S probability columns
        for thresh, tag in [(10.0, "prob_ge10"), (20.0, "prob_ge20"), (50.0, "prob_ge50")]:
            p_w = (
                WATERSHED_WEIGHTS_WEST["Jeruksari"] * (r_jrk >= thresh).astype(float)
                + WATERSHED_WEIGHTS_WEST["Jolotigo"] * (r_jlt >= thresh).astype(float)
                + WATERSHED_WEIGHTS_WEST["Simego"] * (r_smg >= thresh).astype(float)
                + WATERSHED_WEIGHTS_WEST["Krapyak"] * (r_krp >= thresh).astype(float)
            )
            merged[f"watershed_west_{tag}"] = p_w
            merged[f"watershed_max_{tag}"] = np.maximum.reduce([
                (r_jrk >= thresh).astype(float).values,
                (r_krp >= thresh).astype(float).values,
                (r_jlt >= thresh).astype(float).values,
                (r_smg >= thresh).astype(float).values,
            ])

        t_coastal = merged.get("Jeruksari_Tmax", merged.get("Jeruksari_Tavg", pd.Series(31.0, index=merged.index)))
        rh_coastal = merged.get("Jeruksari_RH", pd.Series(78.0, index=merged.index))
        merged["thi_coastal"] = (1.8 * t_coastal + 32.0) - ((0.55 - 0.0055 * rh_coastal) * (1.8 * t_coastal - 26.8))
        return merged

    def load_awq_station(self, station: str) -> pd.DataFrame:
        df = self._load_csv_dated(self.clean_dir / f"{station}.csv")
        if df is None:
            raise FileNotFoundError(f"Dataset AWQ untuk {station} tidak ditemukan di {self.clean_dir}")
        return df

    def load_marine_for_station(self, station: str) -> Optional[pd.DataFrame]:
        fname = STATION_CONFIG[station]["marine"]
        return self._load_csv_dated(self.clean_dir / fname)

    def build_station_training_frame(self, station: str, aws_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Merges AWQ target observations with standardized watershed AWS features and marine history."""
        df_awq = self.load_awq_station(station)
        df_aws = aws_df if aws_df is not None else self.load_all_aws_standardized()
        df_mar = self.load_marine_for_station(station)

        merged = df_awq.merge(df_aws, on="Waktu", how="left")
        if df_mar is not None:
            mcols = [c for c in df_mar.columns if c not in ["Waktu", "lon", "lat"]]
            merged = merged.merge(
                df_mar[["Waktu"] + mcols].rename(columns={c: f"marine_{c}" for c in mcols}),
                on="Waktu",
                how="left",
            )
        return merged.sort_values("Waktu").reset_index(drop=True)

    @staticmethod
    def compute_climatology(df_awq: pd.DataFrame, variable: str) -> Dict[str, object]:
        """
        Computes smooth seasonal climatology (monthly means with global shrinkage
        for sparse months) and tercile bounds (P33, P67) for anomaly classification.
        """
        if variable not in df_awq.columns:
            return {"global_mean": 0.0, "global_std": 1.0, "p33": 0.0, "p67": 0.0, "monthly": {}, "n_obs": 0}

        sub = df_awq[["Waktu", variable]].dropna().copy()
        sub[variable] = pd.to_numeric(sub[variable], errors="coerce")
        sub = sub.dropna()
        if sub.empty:
            return {"global_mean": 0.0, "global_std": 1.0, "p33": 0.0, "p67": 0.0, "monthly": {}, "n_obs": 0}

        g_mean = float(sub[variable].mean())
        g_std = float(max(sub[variable].std(ddof=1), 1e-4)) if len(sub) > 1 else 1.0
        p33 = float(np.percentile(sub[variable], 33.33))
        p67 = float(np.percentile(sub[variable], 66.67))

        sub["month"] = sub["Waktu"].dt.month
        monthly: Dict[int, float] = {}
        for m in range(1, 13):
            m_vals = sub.loc[sub["month"] == m, variable]
            if len(m_vals) >= 10:
                # Empirical Bayes shrinkage toward global mean when sample is small
                w = len(m_vals) / (len(m_vals) + 10.0)
                monthly[m] = float(w * m_vals.mean() + (1.0 - w) * g_mean)
            elif len(m_vals) > 0:
                w = len(m_vals) / (len(m_vals) + 20.0)
                monthly[m] = float(w * m_vals.mean() + (1.0 - w) * g_mean)
            else:
                monthly[m] = g_mean

        return {
            "global_mean": g_mean,
            "global_std": g_std,
            "p33": p33,
            "p67": p67,
            "monthly": monthly,
            "n_obs": int(len(sub)),
            "last_obs_date": str(sub["Waktu"].max().date()),
            "last_obs_value": float(sub.sort_values("Waktu")[variable].iloc[-1]),
        }
