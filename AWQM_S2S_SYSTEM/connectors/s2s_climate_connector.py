"""
s2s_climate_connector.py
------------------------
Read-only adapter loading 8 operational S2S climate station CSVs (Step 1..34,
4 watershed locations, 3 GCMs + ALL) from CIS_Pekalongan/Output/Weather_S2S/.

Handles:
- Explicit unit harmonization (SSRD W/m2 -> MJ/m2/day via * 0.0864).
- Multi-GCM preservation (ECMWF, JMA, KMA, ALL) + atmospheric driver scenarios
  (low, central, high) derived from ensemble Min/Median/Max & Std.
- Watershed rainfall superposition (West/East weights, bimodal Phi_multi,
  3d/7d/14d cumulative rainfall, rain streak days, BMKG heavy-rain probabilities).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from config_s2s import (
    S2S_CLIMATE_OUTPUT_DIR,
    S2S_CLIMATE_VARS,
    WATERSHED_WEIGHTS_WEST,
    WATERSHED_WEIGHTS_EAST,
    GCM_MODELS,
)


class S2SClimateConnector:
    def __init__(self, s2s_output_dir: Optional[Path] = None):
        self.s2s_output_dir = Path(s2s_output_dir) if s2s_output_dir else S2S_CLIMATE_OUTPUT_DIR

    def check_availability(self) -> Dict[str, bool]:
        status: Dict[str, bool] = {}
        for var_name, spec in S2S_CLIMATE_VARS.items():
            p = self.s2s_output_dir / spec["folder"] / spec["csv"]
            status[var_name] = p.exists()
        return status

    def load_raw_station_tables(self) -> Dict[str, pd.DataFrame]:
        """Loads all 8 S2S station CSVs with unit conversion and sanity clipping."""
        tables: Dict[str, pd.DataFrame] = {}
        for var_name, spec in S2S_CLIMATE_VARS.items():
            csv_path = self.s2s_output_dir / spec["folder"] / spec["csv"]
            if not csv_path.exists():
                continue
            df = pd.read_csv(csv_path)
            df["Valid_Date"] = pd.to_datetime(df["Valid_Date"], errors="coerce")
            df = df.dropna(subset=["Valid_Date"]).copy()
            df["Step"] = pd.to_numeric(df["Step"], errors="coerce").astype(int)

            scale = float(spec["scale"])
            lo, hi = spec["clip"]
            for stat_col in ["Mean", "Median", "Min", "Max"]:
                if stat_col in df.columns:
                    vals = pd.to_numeric(df[stat_col], errors="coerce") * scale
                    df[stat_col] = vals.clip(lo, hi)
            if "Std" in df.columns:
                df["Std"] = (pd.to_numeric(df["Std"], errors="coerce").fillna(0.0) * scale).clip(lower=0.0)

            tables[var_name] = df
        return tables

    def get_init_date(self, tables: Optional[Dict[str, pd.DataFrame]] = None) -> pd.Timestamp:
        """Infers S2S initialization date from Step 1 Valid_Date - 1 day."""
        tbls = tables if tables is not None else self.load_raw_station_tables()
        for key in ["Precip", "Tavg", *tbls.keys()]:
            if key in tbls and not tbls[key].empty:
                df = tbls[key]
                step1 = df[df["Step"] == 1]
                if not step1.empty:
                    return pd.Timestamp(step1["Valid_Date"].min()) - pd.Timedelta(days=1)
                min_step = int(df["Step"].min())
                return pd.Timestamp(df["Valid_Date"].min()) - pd.Timedelta(days=min_step)
        return pd.Timestamp.now().normalize()

    @staticmethod
    def _extract_scenario_value(df: pd.DataFrame, scenario: str) -> pd.Series:
        """
        Extracts atmospheric forcing level for scenario in {'low', 'central', 'high'}.
        Uses median/mean for central and quantile-like bounds from Min/Max/Std for low/high.
        """
        mean_v = df["Mean"]
        med_v = df["Median"] if "Median" in df.columns else mean_v
        std_v = df["Std"] if "Std" in df.columns else pd.Series(0.0, index=df.index)
        min_v = df["Min"] if "Min" in df.columns else (mean_v - 1.28 * std_v)
        max_v = df["Max"] if "Max" in df.columns else (mean_v + 1.28 * std_v)

        if scenario == "low":
            # Conservative P10-like driver between Min and Median - 1.28*Std
            return np.minimum(med_v, 0.5 * min_v + 0.5 * (med_v - 1.28 * std_v))
        if scenario == "high":
            # Conservative P90-like driver between Max and Median + 1.28*Std
            return np.maximum(med_v, 0.5 * max_v + 0.5 * (med_v + 1.28 * std_v))
        return 0.5 * mean_v + 0.5 * med_v

    def build_gcm_scenario_drivers(
        self,
        gcms: Optional[List[str]] = None,
        scenarios: Tuple[str, ...] = ("low", "central", "high"),
    ) -> Tuple[pd.Timestamp, Dict[Tuple[str, str], pd.DataFrame]]:
        """
        Constructs aligned daily climate driver tables (Step 1..34) for every
        (GCM, scenario) pair across all 4 watershed locations + aggregated watershed features.
        """
        raw_tables = self.load_raw_station_tables()
        if not raw_tables:
            raise FileNotFoundError(
                f"Tidak ada file S2S climate CSV ditemukan di {self.s2s_output_dir}"
            )

        init_date = self.get_init_date(raw_tables)
        precip_df = raw_tables.get("Precip")
        avail_gcms = sorted(precip_df["GCM"].unique().tolist()) if precip_df is not None else GCM_MODELS
        target_gcms = gcms if gcms is not None else [g for g in GCM_MODELS if g in avail_gcms]
        if not target_gcms:
            target_gcms = avail_gcms

        driver_map: Dict[Tuple[str, str], pd.DataFrame] = {}

        for gcm in target_gcms:
            for scen in scenarios:
                # Base timeline from Precip (or first available var)
                ref_var = "Precip" if "Precip" in raw_tables else next(iter(raw_tables.keys()))
                ref_sub = raw_tables[ref_var]
                ref_gcm = ref_sub[ref_sub["GCM"] == gcm]
                if ref_gcm.empty:
                    continue

                base = (
                    ref_gcm[["Step", "Valid_Date"]]
                    .drop_duplicates()
                    .sort_values("Step")
                    .reset_index(drop=True)
                )
                base["Init_Date"] = init_date
                base["GCM"] = gcm
                base["Scenario"] = scen

                # Pivot each climate variable x 4 locations
                for var_name, vdf in raw_tables.items():
                    sub = vdf[vdf["GCM"] == gcm].copy()
                    if sub.empty:
                        continue
                    lo, hi = S2S_CLIMATE_VARS[var_name]["clip"]
                    sub["_val"] = self._extract_scenario_value(sub, scen).clip(lo, hi)

                    piv = sub.pivot_table(index="Step", columns="Lokasi", values="_val", aggfunc="mean")
                    piv.columns = [f"{loc}_{var_name}" for loc in piv.columns]
                    base = base.merge(piv.reset_index(), on="Step", how="left")

                    # Also preserve BMKG rainfall probabilities for Precip
                    if var_name == "Precip":
                        prob_cols = [c for c in sub.columns if c.startswith("prob_")]
                        if prob_cols:
                            sub["prob_ge10"] = (
                                sub.get("prob_10_20", 0.0)
                                + sub.get("prob_20_50", 0.0)
                                + sub.get("prob_50_100", 0.0)
                                + sub.get("prob_100", 0.0)
                            ).clip(0.0, 1.0)
                            sub["prob_ge20"] = (
                                sub.get("prob_20_50", 0.0)
                                + sub.get("prob_50_100", 0.0)
                                + sub.get("prob_100", 0.0)
                            ).clip(0.0, 1.0)
                            sub["prob_ge50"] = (
                                sub.get("prob_50_100", 0.0)
                                + sub.get("prob_100", 0.0)
                            ).clip(0.0, 1.0)

                            for pcol in ["prob_ge10", "prob_ge20", "prob_ge50"]:
                                ppiv = sub.pivot_table(index="Step", columns="Lokasi", values=pcol, aggfunc="mean")
                                ppiv.columns = [f"{loc}_{pcol}" for loc in ppiv.columns]
                                base = base.merge(ppiv.reset_index(), on="Step", how="left")

                base = self._append_watershed_aggregates(base)
                driver_map[(gcm, scen)] = base

        return init_date, driver_map

    @staticmethod
    def _append_watershed_aggregates(df: pd.DataFrame) -> pd.DataFrame:
        """Computes watershed-weighted rain, bimodal Phi factor, cumulative sums, and THI."""
        out = df.copy()

        r_jrk = out.get("Jeruksari_Precip", pd.Series(0.0, index=out.index)).fillna(0.0)
        r_krp = out.get("Krapyak_Precip", pd.Series(0.0, index=out.index)).fillna(0.0)
        r_jlt = out.get("Jolotigo_Precip", pd.Series(0.0, index=out.index)).fillna(0.0)
        r_smg = out.get("Simego_Precip", pd.Series(0.0, index=out.index)).fillna(0.0)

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
        out["L_watershed_west_mm"] = l_west
        out["L_watershed_east_mm"] = l_east
        out["Phi_multi"] = phi
        out["effective_rain_west_mm"] = l_west * phi
        out["effective_rain_east_mm"] = l_east * phi

        # Upstream combined rain (Jolotigo + Simego)
        out["upstream_rain_mm"] = 0.5 * (r_jlt + r_smg)

        # Watershed heavy rain probabilities (weighted)
        for pcol in ["prob_ge10", "prob_ge20", "prob_ge50"]:
            p_west = (
                WATERSHED_WEIGHTS_WEST["Jeruksari"] * out.get(f"Jeruksari_{pcol}", 0.0)
                + WATERSHED_WEIGHTS_WEST["Jolotigo"] * out.get(f"Jolotigo_{pcol}", 0.0)
                + WATERSHED_WEIGHTS_WEST["Simego"] * out.get(f"Simego_{pcol}", 0.0)
                + WATERSHED_WEIGHTS_WEST["Krapyak"] * out.get(f"Krapyak_{pcol}", 0.0)
            )
            out[f"watershed_west_{pcol}"] = pd.Series(p_west, index=out.index).fillna(0.0).clip(0.0, 1.0)
            out[f"watershed_max_{pcol}"] = np.maximum.reduce([
                pd.Series(out.get(f"{loc}_{pcol}", 0.0), index=out.index).fillna(0.0).values
                for loc in ["Jeruksari", "Krapyak", "Jolotigo", "Simego"]
            ])

        # Coastal THI (Temperature-Humidity Index)
        t_coastal = out.get("Jeruksari_Tmax", out.get("Jeruksari_Tavg", pd.Series(31.0, index=out.index))).fillna(31.0)
        rh_coastal = out.get("Jeruksari_RH", pd.Series(78.0, index=out.index)).fillna(78.0)
        out["thi_coastal"] = (1.8 * t_coastal + 32.0) - ((0.55 - 0.0055 * rh_coastal) * (1.8 * t_coastal - 26.8))

        return out
