"""
forecast10d_connector.py
------------------------
Read-only loader for AWQM_FORECAST_SYSTEM 10-day operational outputs
(FORECAST_<STATION>_<VAR>_latest.csv) and calibrated MAE summary, enabling
seamless Valid_Date blending for Lead Days 1-10.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple
import pandas as pd

from config_s2s import FORECAST10D_OUTPUT_DIR, FORECAST10D_CORRECTION_SUMMARY, STATION_VARIABLES


class Forecast10DConnector:
    def __init__(
        self,
        forecast_output_dir: Optional[Path] = None,
        correction_summary_path: Optional[Path] = None,
    ):
        self.forecast_output_dir = Path(forecast_output_dir) if forecast_output_dir else FORECAST10D_OUTPUT_DIR
        self.correction_summary_path = (
            Path(correction_summary_path) if correction_summary_path else FORECAST10D_CORRECTION_SUMMARY
        )

    @staticmethod
    def _candidate_filenames(station: str, variable: str) -> list:
        clean1 = variable.replace("/", "-").replace(" ", "_").replace("(", "").replace(")", "")
        clean2 = variable.replace("/", "-").replace(" ", "_")
        cands = [
            f"FORECAST_{station}_{clean1}_latest.csv",
            f"FORECAST_{station}_{clean1.replace('µ', 'u')}_latest.csv",
            f"FORECAST_{station}_{clean2}_latest.csv",
            f"FORECAST_{station}_{clean2.replace('µ', 'u')}_latest.csv",
        ]
        return list(dict.fromkeys(cands))

    def load_station_variable_forecast(self, station: str, variable: str) -> Optional[pd.DataFrame]:
        if not self.forecast_output_dir.exists():
            return None
        for fname in self._candidate_filenames(station, variable):
            fpath = self.forecast_output_dir / fname
            if fpath.exists():
                try:
                    df = pd.read_csv(fpath)
                    if df.empty or "Predicted_Value" not in df.columns:
                        continue
                    dcol = "Forecast_Date" if "Forecast_Date" in df.columns else "Target_Date"
                    if dcol not in df.columns:
                        continue
                    df["Valid_Date"] = pd.to_datetime(df[dcol], errors="coerce").dt.floor("D")
                    df["Predicted_Value"] = pd.to_numeric(df["Predicted_Value"], errors="coerce")
                    df = df.dropna(subset=["Valid_Date", "Predicted_Value"]).sort_values("Valid_Date")
                    return df
                except Exception:
                    continue
        return None

    def load_all_10d_forecasts(self) -> Tuple[Optional[pd.Timestamp], Dict[Tuple[str, str], pd.DataFrame]]:
        """Loads all available 10-day forecast CSVs keyed by (station, variable)."""
        forecasts: Dict[Tuple[str, str], pd.DataFrame] = {}
        base_dates = []
        for stn, var_list in STATION_VARIABLES.items():
            for var in var_list:
                df = self.load_station_variable_forecast(stn, var)
                if df is not None and not df.empty:
                    forecasts[(stn, var)] = df
                    if "Base_Date" in df.columns:
                        bd = pd.to_datetime(df["Base_Date"].iloc[0], errors="coerce")
                        if pd.notna(bd):
                            base_dates.append(bd)
        latest_base = max(base_dates) if base_dates else None
        return latest_base, forecasts

    def load_calibrated_mae_lookup(self) -> Dict[Tuple[str, str], float]:
        """Reads avg_final_MAE per (station, variable) to estimate conformal bands on Lead 1-10."""
        mae_map: Dict[Tuple[str, str], float] = {}
        if not self.correction_summary_path.exists():
            return mae_map
        try:
            df = pd.read_csv(self.correction_summary_path)
            for _, row in df.iterrows():
                stn = str(row["station"]).strip()
                raw_var = str(row["variable"]).strip()
                mae_val = float(row.get("avg_final_MAE", row.get("avg_raw_MAE", 0.0)))
                # Normalize variable name to match STATION_VARIABLES
                norm = raw_var.replace("_", " ").replace("-", "/")
                matched = None
                for v in STATION_VARIABLES.get(stn, []):
                    if (
                        v == norm
                        or v.replace("µ", "u") == norm.replace("µ", "u")
                        or v.replace("/", "-").replace(" ", "_") == raw_var
                    ):
                        matched = v
                        break
                if matched:
                    mae_map[(stn, matched)] = max(mae_val, 1e-3)
        except Exception:
            pass
        return mae_map
