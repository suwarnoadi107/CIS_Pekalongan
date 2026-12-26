"""
Module: ews_strategic_engine.py
-------------------------------
Stage 7: 10-Day Strategic Multi-Sector Early Warning System (EWS) & Logistics Planner
for AWQM_FORECAST_SYSTEM (Horizon t+1 to t+10 Days, Schema v2.0.0).

Architecture (Decoupled from weak 10-Day AWQ ML Forecasts by default):
- Default `use_awq_ml=False`: Evaluates all 9 coastal multi-sector scenarios from:
  1. 10-day multi-station watershed weather forecasts (`WundergroundDailyConnector` / IPEKAL5-8):
     effective rainfall (West/East), 3-day rolling rain, consecutive rain streak, sunshine/solar,
     coastal THI & DHL, and lunar `moon_phase_day` for exact astronomical spring-neap tides.
  2. QA/QC-audited real-time Day-0 anchor from `Output/WaterQuality_RealTime/AWQ1..3.csv`
     (with staleness, sentinel `-9999`, physical range, and flatline protection — falling back
     transparently to coastal climatological baselines when probes are faulty/offline).
  3. Validated physical-empirical response rules (Model C daily oxygen balance, salinity dilution,
     rain-streak alkalinity/pH depression, H2S/NH3 equilibrium, dry-spell + spring-tide paddy EC
     intrusion, hydrological first-flush batik plume proxy, and compound flooding).
- Optional legacy `--use-awq-ml` flag preserved for comparison/benchmarking.

Evaluates 9 scenarios across 4 coastal sectors:
  - Sektor A: Akuakultur Tambak Udang & Ikan Pesisir (S1, S2, S3, S4, S8)
  - Sektor B: Pertanian Padi Pesisir / Sawah Irigasi (S5, S6)
  - Sektor C: Peternakan Sapi Perah/Potong & Unggas Tropis (S7)
  - Sektor D: Hidrologi Estuari & Banjir Majemuk / Compound Flooding (S9)

Outputs (100% backward-compatible 27-column CSV & JSON schema):
- `Output/WaterQuality_Forecast/EWS_10DAY_STRATEGIC_MATRIX_latest.csv`
- `Output/WaterQuality_Forecast/EWS_10DAY_STRATEGIC_ALERT_latest.json`
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from config import archive_forecast_output, forecast_output, root_forecast_output
except ImportError:
    from .config import archive_forecast_output, forecast_output, root_forecast_output

try:
    from wunderground_daily_connector import WundergroundDailyConnector
except ImportError:
    try:
        from .wunderground_daily_connector import WundergroundDailyConnector
    except ImportError:
        WundergroundDailyConnector = None


FILE_DIR = Path(__file__).resolve().parent
CIS_ROOT = FILE_DIR.parent.parent

STATUS_RANK: Dict[str, int] = {
    "NORMAL": 0,
    "WASPADA": 1,
    "SIAGA": 2,
    "AWAS / KRITIS": 3,
}

STATUS_COLOR: Dict[str, str] = {
    "NORMAL": "HIJAU",
    "WASPADA": "KUNING",
    "SIAGA": "ORANYE",
    "AWAS / KRITIS": "MERAH",
}

QA_BOUNDS: Dict[str, Tuple[float, float]] = {
    "DO": (0.0, 14.5),
    "pH": (3.0, 11.0),
    "Salinitas": (0.0, 45.0),
    "EC": (0.0, 70000.0),
    "Pasang_Surut": (-100.0, 150.0),
    "COD": (0.0, 250.0),
    "BOD5": (0.0, 40.0),
    "Suhu_Air": (15.0, 40.0),
    "TDS": (0.0, 50000.0),
}

OBS_COL_ALIASES: Dict[str, List[str]] = {
    "DO": ["DO (mg/L)"],
    "pH": ["pH"],
    "Salinitas": ["Salinitas (ppt)"],
    "EC": ["EC (µS/cm)", "EC (uS/cm)"],
    "Pasang_Surut": ["Pasang Surut (cm)"],
    "COD": ["COD (mg/L)"],
    "BOD5": ["BOD5 (mg/L)"],
    "Suhu_Air": ["Suhu Air (°C)", "Suhu Air (C)"],
    "TDS": ["TDS (ppm)"],
}

TIME_COL_ALIASES = ["Waktu (WIB)", "Time", "Waktu", "timestamp"]


def _find_col(df: pd.DataFrame, aliases: List[str]) -> Optional[str]:
    for col in aliases:
        if col in df.columns:
            return col
    return None


def _max_status(statuses: List[str]) -> str:
    valid = [s for s in statuses if s in STATUS_RANK]
    if not valid:
        return "NORMAL"
    return max(valid, key=lambda s: STATUS_RANK[s])


class StrategicEWSEngine:
    """
    Mesin EWS Strategis 10-Hari & Kalkulator Logistik Multi-Sektor Pekalongan.
    Default `use_awq_ml=False`: berbasis prakiraan cuaca DAS + pasang astronomis +
    jangkar real-time tervalidasi QA/QC + model fisika empiris.
    """

    def __init__(
        self,
        local_output_dir: Optional[str] = None,
        root_output_dir: Optional[str] = None,
        realtime_awq_dir: Optional[str] = None,
        use_awq_ml: bool = False,
        max_obs_staleness_hours: float = 12.0,
    ):
        self.local_output_dir = Path(local_output_dir or forecast_output)
        self.root_output_dir = Path(root_output_dir or root_forecast_output)
        self.realtime_awq_dir = (
            Path(realtime_awq_dir)
            if realtime_awq_dir
            else (CIS_ROOT / "Output" / "WaterQuality_RealTime")
        )
        self.use_awq_ml = bool(use_awq_ml)
        self.max_obs_staleness_hours = float(max_obs_staleness_hours)
        self.local_output_dir.mkdir(parents=True, exist_ok=True)
        self.root_output_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # QA/QC REAL-TIME DAY-0 ANCHOR LOADER
    # -------------------------------------------------------------------------
    def _load_realtime_anchor(self, now_dt: datetime) -> Dict[str, Any]:
        """
        Reads `Output/WaterQuality_RealTime/AWQ1..3.csv`, validates freshness, physical
        bounds, and flatlines, and extracts reliable Day-0 baseline values.
        """
        anchors: Dict[str, Any] = {}
        for stn in ["AWQ1", "AWQ2", "AWQ3"]:
            fpath = self.realtime_awq_dir / f"{stn}.csv"
            stn_info: Dict[str, Any] = {
                "health": "MISSING",
                "latest_timestamp": None,
                "age_hours": None,
                "valid_values": {},
                "faulty_variables": [],
            }
            if not fpath.exists():
                anchors[stn] = stn_info
                continue

            try:
                df = pd.read_csv(fpath)
                tcol = _find_col(df, TIME_COL_ALIASES)
                if df.empty or tcol is None:
                    anchors[stn] = stn_info
                    continue

                df["_dt"] = pd.to_datetime(df[tcol], errors="coerce")
                df = df.dropna(subset=["_dt"]).sort_values("_dt")
                if df.empty:
                    anchors[stn] = stn_info
                    continue

                latest_ts = pd.Timestamp(df["_dt"].iloc[-1])
                age_h = (pd.Timestamp(now_dt) - latest_ts).total_seconds() / 3600.0
                stn_info["latest_timestamp"] = latest_ts.strftime("%Y-%m-%d %H:%M:%S")
                stn_info["age_hours"] = round(age_h, 2)

                if age_h > self.max_obs_staleness_hours:
                    stn_info["health"] = "STALE_OFFLINE"
                    stn_info["faulty_variables"] = list(OBS_COL_ALIASES.keys())
                    anchors[stn] = stn_info
                    continue

                for var_key, aliases in OBS_COL_ALIASES.items():
                    col = _find_col(df, aliases)
                    if col is None:
                        stn_info["faulty_variables"].append(var_key)
                        continue
                    s = pd.to_numeric(df[col], errors="coerce").mask(lambda x: x <= -900.0)
                    tmp = pd.DataFrame({"_dt": df["_dt"], "val": s}).dropna(subset=["val"])
                    if tmp.empty:
                        stn_info["faulty_variables"].append(var_key)
                        continue
                    hourly = tmp.set_index("_dt")["val"].resample("1h").median().dropna().tail(24)
                    if hourly.empty:
                        stn_info["faulty_variables"].append(var_key)
                        continue
                    lo, hi = QA_BOUNDS[var_key]
                    latest_v = float(hourly.iloc[-1])
                    in_rng = hourly[(hourly >= lo) & (hourly <= hi)]
                    if not (lo <= latest_v <= hi) or in_rng.empty:
                        stn_info["faulty_variables"].append(var_key)
                        continue

                    tail6 = in_rng.tail(min(6, len(in_rng)))
                    span6 = float(tail6.max() - tail6.min()) if len(tail6) >= 4 else 1.0
                    is_clamped = (
                        (var_key == "TDS" and float((tail6 >= 999.9).mean()) >= 0.8)
                        or (var_key != "Pasang_Surut" and len(tail6) >= 4 and span6 <= 1e-4)
                        or (var_key in {"BOD5", "COD"} and len(tail6) >= 4 and float(tail6.max()) <= 0.15 and span6 <= 0.05)
                        or (var_key == "Salinitas" and stn in {"AWQ1", "AWQ2"} and len(tail6) >= 4 and float(tail6.max()) <= 0.20 and span6 <= 0.02)
                    )
                    if is_clamped:
                        stn_info["faulty_variables"].append(var_key)
                        continue

                    stn_info["valid_values"][var_key] = round(float(in_rng.median()), 3)

                n_ok = len(stn_info["valid_values"])
                stn_info["health"] = (
                    "ONLINE" if n_ok >= 7 else ("DEGRADED" if n_ok >= 1 else "SENSOR_FAULT")
                )
            except Exception:
                stn_info["health"] = "READ_ERROR"

            anchors[stn] = stn_info

        return anchors

    # -------------------------------------------------------------------------
    # OPTIONAL LEGACY AWQ ML FORECAST LOADER (DISABLED BY DEFAULT)
    # -------------------------------------------------------------------------
    def _load_station_forecasts(self) -> Dict[str, Dict[str, pd.DataFrame]]:
        data: Dict[str, Dict[str, pd.DataFrame]] = {"AWQ1": {}, "AWQ2": {}, "AWQ3": {}}
        if not self.use_awq_ml:
            return data

        search_dir = (
            self.root_output_dir
            if list(self.root_output_dir.glob("FORECAST_*_latest.csv"))
            else self.local_output_dir
        )
        for csv_path in sorted(search_dir.glob("FORECAST_*_latest.csv")):
            fname = csv_path.name
            for stn in ["AWQ1", "AWQ2", "AWQ3"]:
                prefix = f"FORECAST_{stn}_"
                if fname.startswith(prefix) and fname.endswith("_latest.csv"):
                    var_part = fname[len(prefix) : -len("_latest.csv")]
                    try:
                        df = pd.read_csv(csv_path)
                        if not df.empty and "Predicted_Value" in df.columns:
                            data[stn][var_part] = df
                    except Exception:
                        pass
        return data

    @staticmethod
    def _get_var_series(
        stn_dict: Dict[str, pd.DataFrame], key_substr: str, default_val: float
    ) -> np.ndarray:
        for k, df in stn_dict.items():
            if key_substr.lower() in k.lower():
                vals = pd.to_numeric(df["Predicted_Value"], errors="coerce").fillna(default_val).values
                if len(vals) >= 10:
                    return vals[:10]
                return np.pad(vals, (0, max(0, 10 - len(vals))), mode="edge")
        return np.full(10, default_val, dtype=float)

    # -------------------------------------------------------------------------
    # MAIN 10-DAY EVALUATION PIPELINE
    # -------------------------------------------------------------------------
    def evaluate_10day_scenarios(
        self, reference_time: Optional[datetime] = None
    ) -> Dict[str, Any]:
        """
        Mengevaluasi 9 skenario risiko selama 10 hari ke depan (t+1 s.d. t+10),
        menghitung kebutuhan logistik 10 hari, dan menyimpan matriks CSV serta JSON.
        """
        now_dt = reference_time if reference_time is not None else datetime.now()
        rt_anchors = self._load_realtime_anchor(now_dt)
        forecasts = self._load_station_forecasts()

        # Muat prakiraan cuaca 10 hari Wunderground (IPEKAL5 - IPEKAL8)
        wu_df = pd.DataFrame()
        if WundergroundDailyConnector is not None:
            try:
                conn = WundergroundDailyConnector()
                wu_df = conn.get_10day_watershed_trajectory()
            except Exception:
                wu_df = pd.DataFrame()

        # Prioritaskan tanggal target dari prakiraan cuaca 10 hari (selalu segar)
        target_dates: List[str] = []
        if not wu_df.empty and "date" in wu_df.columns:
            target_dates = wu_df["date"].astype(str).tolist()[:10]
        if len(target_dates) < 10:
            target_dates = [
                (now_dt + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, 11)
            ]

        # Tentukan jangkar baseline Day-0 dari observasi QA-valid (atau klimatologi pesisir aman)
        awq1_rt = rt_anchors["AWQ1"]["valid_values"]
        awq2_rt = rt_anchors["AWQ2"]["valid_values"]
        awq3_rt = rt_anchors["AWQ3"]["valid_values"]

        if "DO" in awq2_rt:
            do_anchor = float(np.clip(awq2_rt["DO"], 2.0, 6.5))
            do_anchor_src = "AWQ2_realtime_qa_valid"
        elif "DO" in awq1_rt:
            # Transmisi hidrodinamika tervalidasi AWQ1 -> AWQ2, dibatasi pada ceiling harian tambak 6.2 mg/L
            do_anchor = float(np.clip(1.12 * awq1_rt["DO"] - 1.35, 2.0, 6.2))
            do_anchor_src = "AWQ1_hydrodynamic_proxy"
        else:
            do_anchor = 5.2
            do_anchor_src = "climatology_baseline"

        if "pH" in awq2_rt:
            ph_anchor = float(np.clip(awq2_rt["pH"], 7.0, 8.3))
        elif "pH" in awq1_rt:
            ph_anchor = float(np.clip(awq1_rt["pH"], 7.2, 8.3))
        else:
            ph_anchor = 7.8

        ec_paddy_anchor_mscm: Optional[float] = (
            round(float(awq2_rt["EC"]) / 1000.0, 2) if "EC" in awq2_rt else None
        )
        tide_anchor_m: Optional[float] = (
            round(float(awq1_rt["Pasang_Surut"]) / 100.0, 2) if "Pasang_Surut" in awq1_rt else None
        )

        # Optional legacy ML series (only populated if use_awq_ml=True)
        if self.use_awq_ml:
            do_ml_min = np.minimum(
                np.minimum(
                    self._get_var_series(forecasts["AWQ1"], "DO_", 5.5),
                    self._get_var_series(forecasts["AWQ2"], "DO_", 5.5),
                ),
                self._get_var_series(forecasts["AWQ3"], "DO_", 5.2),
            )
            ph_ml_min = np.minimum(
                self._get_var_series(forecasts["AWQ1"], "pH", 7.8),
                self._get_var_series(forecasts["AWQ3"], "pH", 7.6),
            )
            tw_ml = self._get_var_series(forecasts["AWQ1"], "Suhu_Air", 29.0)
            ec_ml_awq2_mscm = self._get_var_series(forecasts["AWQ2"], "EC_", 2000.0) / 1000.0
            tds_ml_awq2 = self._get_var_series(forecasts["AWQ2"], "TDS", 600.0)
            cod_ml_max = np.maximum(
                self._get_var_series(forecasts["AWQ1"], "COD", 45.0),
                self._get_var_series(forecasts["AWQ3"], "COD", 65.0),
            )
            bod_ml_max = np.maximum(
                self._get_var_series(forecasts["AWQ1"], "BOD5", 9.0),
                self._get_var_series(forecasts["AWQ3"], "BOD5", 13.0),
            )
        else:
            do_ml_min = ph_ml_min = tw_ml = ec_ml_awq2_mscm = tds_ml_awq2 = cod_ml_max = bod_ml_max = None

        daily_rows: List[Dict[str, Any]] = []
        total_solar_liter_per_ha = 0.0
        total_dolomite_kg_per_ha = 0.0
        rain_streak = 0
        dry_streak = 0

        for idx in range(10):
            lt = idx + 1
            dt_str = target_dates[idx]
            doy = pd.to_datetime(dt_str).day_of_year

            # Baca kolom aktual dari WundergroundDailyConnector (perbaikan bug pemetaan kolom!)
            if not wu_df.empty and idx < len(wu_df):
                w_row = wu_df.iloc[idx]
                l_west = float(w_row.get("L_watershed_west_mm", 0.0))
                l_east = float(w_row.get("L_watershed_east_mm", l_west))
                phi_multi = float(w_row.get("Phi_multi", 1.0))
                eff_rain_west = float(w_row.get("effective_rain_west_mm", l_west * phi_multi))
                eff_rain_east = float(w_row.get("effective_rain_east_mm", l_east * phi_multi))
                rain_roll3d_west = float(w_row.get("rain_west_roll3d", eff_rain_west))
                rain_roll3d_east = float(w_row.get("rain_east_roll3d", eff_rain_east))
                sun_hours = float(w_row.get("sunshine_hours_coastal", 6.5))
                solar_mj = float(w_row.get("solar_rad_mj_m2_d", 16.0))
                thi_val = float(w_row.get("thi_max_coastal", 78.0))
                dhl_val = float(w_row.get("dhl_coastal", 0.0))
                temp_air = float(w_row.get("temp_avg_coastal_c", 28.5))
                moon_day = int(w_row.get("moon_phase_day", doy % 30))
                bimodal = bool(w_row.get("bimodal_superposition", False))
            else:
                l_west = l_east = eff_rain_west = eff_rain_east = 0.0
                rain_roll3d_west = rain_roll3d_east = 0.0
                phi_multi, sun_hours, solar_mj, thi_val, dhl_val, temp_air = 1.0, 7.0, 17.0, 78.0, 0.0, 28.5
                moon_day = int(doy % 30)
                bimodal = False

            eff_rain = max(eff_rain_west, eff_rain_east)
            if eff_rain_west >= 5.0:
                rain_streak += 1
                dry_streak = 0
            else:
                rain_streak = 0
                dry_streak += 1

            # Indeks pasang purnama/bulan baru astronomis dari `moon_phase_day` (siklus 14,765 hari)
            # moon_day ~ 0/29.5 (New Moon) & ~ 14.8 (Full Moon) => cos = +1.0 (Spring Tide)
            spring_tide_idx = float(np.cos(2.0 * np.pi * moon_day / 14.765))
            tide_base_m = 0.78 + 0.32 * max(0.0, spring_tide_idx)
            if idx == 0 and tide_anchor_m is not None:
                tide_base_m = max(tide_base_m, min(1.25, tide_anchor_m))
            wl_est = round(tide_base_m + 0.0045 * eff_rain, 2)

            # 1. Skenario 1: Deplesi DO & Hipoksia (Model C Harian Berbasis Cuaca + Jangkar Observasi)
            if self.use_awq_ml and do_ml_min is not None:
                do_val = float(do_ml_min[idx])
            else:
                do_penalty_rain = 0.032 * eff_rain_west + (0.30 if bimodal else 0.0)
                do_penalty_streak = 0.22 * max(0, rain_streak - 1)
                do_penalty_sun = 0.14 * max(0.0, 6.0 - sun_hours)
                do_penalty_cum = 0.008 * max(0.0, rain_roll3d_west - 25.0)
                do_val = float(
                    np.clip(
                        do_anchor - do_penalty_rain - do_penalty_streak - do_penalty_sun - do_penalty_cum,
                        0.6,
                        8.5,
                    )
                )

            if do_val < 2.5 or (do_val < 3.5 and eff_rain_west >= 65.0):
                s1_status = "AWAS / KRITIS"
            elif do_val < 3.5 or (do_val < 4.2 and eff_rain_west >= 40.0):
                s1_status = "SIAGA"
            elif do_val < 4.5 or eff_rain_west >= 25.0:
                s1_status = "WASPADA"
            else:
                s1_status = "NORMAL"

            # 2. Skenario 2: Syok Salinitas & Stratifikasi Haloklin (Akuakultur)
            sal_drop_est = min(
                12.0,
                0.095 * eff_rain_west + 0.020 * max(0.0, rain_roll3d_west - eff_rain_west),
            )
            if sal_drop_est >= 5.0 or eff_rain_west >= 70.0:
                s2_status = "AWAS / KRITIS"
            elif sal_drop_est >= 3.0 or eff_rain_west >= 42.0:
                s2_status = "SIAGA"
            elif sal_drop_est >= 1.5 or eff_rain_west >= 20.0:
                s2_status = "WASPADA"
            else:
                s2_status = "NORMAL"

            # 3. Skenario 3: Crash Alkalinitas & Asidifikasi pH Hujan Beruntun (Akuakultur)
            if self.use_awq_ml and ph_ml_min is not None:
                ph_val = float(ph_ml_min[idx])
            else:
                ph_val = float(
                    np.clip(
                        ph_anchor
                        - 0.009 * eff_rain_west
                        - 0.14 * max(0, rain_streak - 1)
                        - 0.004 * max(0.0, rain_roll3d_west - 30.0),
                        6.1,
                        8.5,
                    )
                )

            if ph_val < 6.8 or (rain_streak >= 4 and eff_rain_west >= 45.0):
                s3_status = "AWAS / KRITIS"
            elif ph_val < 7.2 or (rain_streak >= 3 and eff_rain_west >= 25.0):
                s3_status = "SIAGA"
            elif ph_val < 7.5 or rain_streak >= 2:
                s3_status = "WASPADA"
            else:
                s3_status = "NORMAL"

            # 4. Skenario 4: Toksisitas H2S & NH3 Tak Terionisasi (Equilibrium Suhu + pH + Hipoksia)
            tw_est = (
                float(tw_ml[idx])
                if (self.use_awq_ml and tw_ml is not None)
                else float(np.clip(0.85 * temp_air + 4.5, 24.0, 34.0))
            )
            pka_h2s = 7.0 - 0.014 * (tw_est - 25.0)
            f_h2s = 1.0 / (1.0 + 10.0 ** (ph_val - pka_h2s))
            low_do_boost = 1.0 + 0.45 * max(0.0, 3.5 - do_val)
            h2s_unionized = 0.012 * f_h2s * (1.0 + 0.010 * eff_rain_west) * low_do_boost
            if h2s_unionized >= 0.020 or (do_val < 2.2 and ph_val < 7.1):
                s4_status = "AWAS / KRITIS"
            elif h2s_unionized >= 0.010 or (do_val < 3.2 and ph_val < 7.3):
                s4_status = "SIAGA"
            elif h2s_unionized >= 0.005 or do_val < 3.8:
                s4_status = "WASPADA"
            else:
                s4_status = "NORMAL"

            # 5. Skenario 5: Intrusi Salinitas Irigasi Sawah Pesisir (Pasang Purnama + Minim Hujan)
            if self.use_awq_ml and ec_ml_awq2_mscm is not None and tds_ml_awq2 is not None:
                ec_paddy = float(ec_ml_awq2_mscm[idx])
                tds_paddy = float(tds_ml_awq2[idx])
            else:
                # Model fisika intrusi estuari: naik saat spring tide & kering, turun saat hujan deras
                flushing_factor = float(np.exp(-rain_roll3d_west / 22.0))
                ec_phys = 0.95 + (1.55 * max(0.0, spring_tide_idx) + 0.75 * min(1.0, dry_streak / 4.0)) * flushing_factor
                if idx == 0 and ec_paddy_anchor_mscm is not None:
                    ec_paddy = round(0.5 * ec_phys + 0.5 * ec_paddy_anchor_mscm, 2)
                else:
                    ec_paddy = round(ec_phys, 2)
                tds_paddy = round(ec_paddy * 520.0, 1)

            if ec_paddy > 4.0 or tds_paddy > 2000.0:
                s5_status = "AWAS / KRITIS"
            elif ec_paddy > 2.5 or tds_paddy > 1300.0:
                s5_status = "SIAGA"
            elif ec_paddy > 1.5 or tds_paddy > 850.0:
                s5_status = "WASPADA"
            else:
                s5_status = "NORMAL"

            # 6. Skenario 6: Genangan Sawah & Pencucian Pupuk / Leaching (Pertanian Padi)
            if eff_rain_west >= 75.0 or (eff_rain_west >= 45.0 and wl_est >= 1.12) or rain_roll3d_west >= 120.0:
                s6_status = "AWAS / KRITIS"
            elif eff_rain_west >= 40.0 or rain_roll3d_west >= 75.0:
                s6_status = "SIAGA"
            elif eff_rain_west >= 20.0 or rain_roll3d_west >= 40.0:
                s6_status = "WASPADA"
            else:
                s6_status = "NORMAL"

            # 7. Skenario 7: Stres Panas Ternak (THI Puncak Harian Pesisir Tropis Pekalongan)
            # Catatan: thi_max_coastal memakai suhu puncak siang (32-35 C) dan dhl_coastal
            # memakai formula harian 14-jam (bobot 8*excess_max + 6*excess_avg), sehingga
            # ambang tropis pesisir dikalibrasi agar hari cerah normal tidak selalu MERAH.
            if thi_val >= 88.5 or dhl_val >= 115.0:
                s7_status = "AWAS / KRITIS"
            elif thi_val >= 86.0 or dhl_val >= 90.0:
                s7_status = "SIAGA"
            elif thi_val >= 82.0 or dhl_val >= 55.0:
                s7_status = "WASPADA"
            else:
                s7_status = "NORMAL"

            # 8. Skenario 8: Gelombang Limbah Kimia/Batik Pekalongan (Proksi Hidrologi First-Flush)
            if self.use_awq_ml and cod_ml_max is not None and bod_ml_max is not None:
                cod_max = float(cod_ml_max[idx])
                bod_max = float(bod_ml_max[idx])
                cod_bod_ratio = cod_max / max(bod_max, 0.5)
            else:
                # Proksi fisika-hidrologi: penggelontoran (first-flush) saat hujan lebat DAS Timur
                # atau stagnasi backwater saat kering + pasang purnama
                stagnation_add = 18.0 if (rain_roll3d_east < 5.0 and spring_tide_idx > 0.65) else 0.0
                cod_max = round(38.0 + 1.15 * eff_rain_east + 0.18 * max(0.0, rain_roll3d_east - eff_rain_east) + stagnation_add, 2)
                cod_bod_ratio = round(3.8 + 0.025 * eff_rain_east + (0.6 if stagnation_add > 0 else 0.0), 2)

            if (cod_bod_ratio >= 5.2 and cod_max >= 95.0) or cod_max >= 120.0:
                s8_status = "AWAS / KRITIS"
            elif (cod_bod_ratio >= 4.5 and cod_max >= 72.0) or cod_max >= 90.0:
                s8_status = "SIAGA"
            elif (cod_bod_ratio >= 4.0 and cod_max >= 55.0) or cod_max >= 65.0:
                s8_status = "WASPADA"
            else:
                s8_status = "NORMAL"

            # 9. Skenario 9: Banjir Majemuk (Compound Flooding: Kiriman Hulu + Rob Pasang Purnama)
            compound_score = (eff_rain / 50.0) * max(0.5, wl_est) * (1.0 + 0.35 * max(0.0, spring_tide_idx))
            if (eff_rain >= 60.0 and wl_est >= 1.08) or compound_score >= 2.0:
                s9_status = "AWAS / KRITIS"
            elif (eff_rain >= 35.0 and wl_est >= 0.98) or compound_score >= 1.25 or wl_est >= 1.12:
                s9_status = "SIAGA"
            elif eff_rain >= 20.0 or wl_est >= 1.02:
                s9_status = "WASPADA"
            else:
                s9_status = "NORMAL"

            scenario_statuses = [
                s1_status, s2_status, s3_status, s4_status,
                s5_status, s6_status, s7_status, s8_status, s9_status,
            ]
            overall_status = _max_status(scenario_statuses)

            # Estimasi Logistik Harian per Hektar Tambak
            extra_paddlewheel_hours = 0.0
            if s1_status == "AWAS / KRITIS" or s2_status == "AWAS / KRITIS":
                extra_paddlewheel_hours = 14.0
            elif s1_status == "SIAGA" or s2_status == "SIAGA":
                extra_paddlewheel_hours = 8.0
            elif s1_status == "WASPADA" or s2_status == "WASPADA":
                extra_paddlewheel_hours = 4.0
            solar_liter_day = round(extra_paddlewheel_hours * 1.25, 2)
            total_solar_liter_per_ha += solar_liter_day

            if s3_status == "AWAS / KRITIS" or eff_rain_west >= 65.0:
                dolomite_kg_day = 150.0
            elif s3_status == "SIAGA" or eff_rain_west >= 35.0:
                dolomite_kg_day = 100.0
            elif s3_status == "WASPADA" or eff_rain_west >= 15.0:
                dolomite_kg_day = 50.0
            else:
                dolomite_kg_day = 0.0
            total_dolomite_kg_per_ha += dolomite_kg_day

            if s8_status in ["SIAGA", "AWAS / KRITIS"] or s9_status in ["SIAGA", "AWAS / KRITIS"]:
                sluice_action = "TUTUP TOTAL PINTU INTAKE TAMBAK & IRIGASI (Isolasi Limbah/Banjir Majemuk)"
            elif s2_status in ["SIAGA", "AWAS / KRITIS"]:
                sluice_action = "BUKA LIMPASAN PERMUKAAN (Skimming Air Hujan Tawar) & Hidupkan Kincir"
            elif s5_status in ["SIAGA", "AWAS / KRITIS"]:
                sluice_action = "TUTUP INTAKE SAWAH SAAT PASANG, Buka Drainase Saat Surut Terendah"
            else:
                sluice_action = "OPERASI NORMAL (Pertukaran Air Terjadwal Saat Pasang Bersih)"

            daily_rows.append({
                "Lead_Day": f"t+{lt}",
                "Target_Date": dt_str,
                "Overall_Status": overall_status,
                "Color_Code": STATUS_COLOR[overall_status],
                "Watershed_Rain_L_multi_mm": round(l_west, 2),
                "Watershed_Phi_Factor": round(phi_multi, 2),
                "Effective_Rain_West_mm": round(eff_rain_west, 2),
                "Rain_Streak_Days": rain_streak,
                "Forecast_Min_DO_mgL": round(do_val, 2),
                "Forecast_Min_pH": round(ph_val, 2),
                "Forecast_EC_Paddy_mScm": round(ec_paddy, 2),
                "Forecast_Max_COD_mgL": round(cod_max, 2),
                "Forecast_COD_BOD_Ratio": round(cod_bod_ratio, 2),
                "Forecast_Water_Level_m": round(wl_est, 2),
                "Livestock_THI": round(thi_val, 1),
                "S1_DO_Hypoxia": s1_status,
                "S2_Salinity_Halocline": s2_status,
                "S3_Alkalinity_pH_Crash": s3_status,
                "S4_H2S_NH3_Toxicity": s4_status,
                "S5_Paddy_Salinity": s5_status,
                "S6_Paddy_Flood_Leaching": s6_status,
                "S7_Livestock_Heat_THI": s7_status,
                "S8_Batik_Chemical_Plume": s8_status,
                "S9_Compound_Flooding": s9_status,
                "Extra_Solar_Fuel_L_per_Ha": solar_liter_day,
                "Dolomite_Lime_kg_per_Ha": dolomite_kg_day,
                "Sluice_Gate_Action": sluice_action,
            })

        df_matrix = pd.DataFrame(daily_rows)

        # Analisis Strategis 10 Hari: Early Harvest Window & Puncak Risiko
        # Rekomendasi panen dini tambak dievaluasi khusus dari skenario akuakultur (S1, S2, S3, S4, S8, S9),
        # bukan dari stres panas kandang ternak (S7).
        aqua_keys = [
            "S1_DO_Hypoxia",
            "S2_Salinity_Halocline",
            "S3_Alkalinity_pH_Crash",
            "S4_H2S_NH3_Toxicity",
            "S8_Batik_Chemical_Plume",
            "S9_Compound_Flooding",
        ]
        critical_days = [r["Target_Date"] for r in daily_rows if r["Overall_Status"] == "AWAS / KRITIS"]
        siaga_days = [r["Target_Date"] for r in daily_rows if r["Overall_Status"] == "SIAGA"]
        aqua_critical_days = [
            r["Target_Date"]
            for r in daily_rows
            if _max_status([r[k] for k in aqua_keys]) == "AWAS / KRITIS"
        ]
        aqua_siaga_days = [
            r["Target_Date"]
            for r in daily_rows
            if _max_status([r[k] for k in aqua_keys]) == "SIAGA"
        ]
        peak_status = _max_status([r["Overall_Status"] for r in daily_rows])

        safe_early_window = [
            f"{r['Lead_Day']} ({r['Target_Date']})"
            for r in daily_rows[:4]
            if _max_status([r[k] for k in aqua_keys]) in ["NORMAL", "WASPADA"]
        ]

        if aqua_critical_days:
            first_crit_date = aqua_critical_days[0]
            harvest_advisory = (
                f"REKOMENDASI PANEN DINI / PARSIAL: Terdeteksi puncak risiko akuakultur AWAS/KRITIS mulai {first_crit_date}. "
                f"Jendela waktu optimal panen dini / pengurangan padat tebar: "
                f"{', '.join(safe_early_window) if safe_early_window else 'Segera pada H+1'}."
            )
        elif aqua_siaga_days:
            harvest_advisory = (
                f"SIAGA OPERASIONAL 10 HARI: Terdeteksi status SIAGA akuakultur pada {', '.join(aqua_siaga_days[:3])}. "
                f"Siapkan stok solar & kapur dolomit sebelum H+3."
            )
        else:
            harvest_advisory = (
                "KONDISI AKUAKULTUR 10 HARI STABIL: Tidak diperlukan panen dini darurat; jalankan SOP budidaya rutin."
            )

        summary_payload = {
            "schema_version": "2.0.0",
            "ews_mode": (
                "LEGACY_AWQ_ML_AND_WEATHER"
                if self.use_awq_ml
                else "WEATHER_PHYSICS_AND_REALTIME_ANCHOR"
            ),
            "awq_ml_used_for_alerts": self.use_awq_ml,
            "do_anchor_source": do_anchor_src,
            "realtime_anchor_health": rt_anchors,
            "generated_at": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "horizon_days": 10,
            "overall_10day_peak_status": peak_status,
            "critical_dates": critical_days,
            "siaga_dates": siaga_days,
            "strategic_early_harvest_window": safe_early_window,
            "strategic_harvest_advisory": harvest_advisory,
            "logistics_10day_procurement_per_ha": {
                "total_extra_solar_fuel_liters_per_ha": round(total_solar_liter_per_ha, 2),
                "total_dolomite_lime_kg_per_ha": round(total_dolomite_kg_per_ha, 2),
                "recommended_probiotic_molasses_kg_per_ha": round(total_dolomite_kg_per_ha * 0.25, 2),
            },
            "daily_strategic_matrix": daily_rows,
        }

        ts_str = now_dt.strftime("%Y%m%d_%H%M%S")
        self.root_output_dir.mkdir(parents=True, exist_ok=True)
        csv_latest = self.root_output_dir / "EWS_10DAY_STRATEGIC_MATRIX_latest.csv"
        json_latest = self.root_output_dir / "EWS_10DAY_STRATEGIC_ALERT_latest.json"
        df_matrix.to_csv(csv_latest, index=False)
        with open(json_latest, "w", encoding="utf-8") as jf:
            json.dump(summary_payload, jf, indent=2, ensure_ascii=False)

        archive_dir = Path(archive_forecast_output)
        archive_dir.mkdir(parents=True, exist_ok=True)
        df_matrix.to_csv(archive_dir / f"EWS_10DAY_STRATEGIC_MATRIX_{ts_str}.csv", index=False)
        with open(archive_dir / f"EWS_10DAY_STRATEGIC_ALERT_{ts_str}.json", "w", encoding="utf-8") as jf:
            json.dump(summary_payload, jf, indent=2, ensure_ascii=False)

        print(f"  [✓] EWS Strategis 10-Hari ({summary_payload['ews_mode']}) diekspor ke: {csv_latest}")
        print(f"      • Status Puncak 10 Hari : {summary_payload['overall_10day_peak_status']}")
        print(f"      • Kebutuhan Solar 10 Hr : {total_solar_liter_per_ha:.1f} Liter/Ha")
        print(f"      • Kebutuhan Dolomit 10Hr: {total_dolomite_kg_per_ha:.1f} kg/Ha")
        return summary_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CIS Pekalongan 10-Day Strategic EWS Engine")
    parser.add_argument(
        "--use-awq-ml",
        action="store_true",
        help="Re-enable legacy 10-day AWQ ML forecast inputs (disabled by default)",
    )
    parser.add_argument(
        "--ref-time",
        type=str,
        default=None,
        help="Optional reference timestamp 'YYYY-MM-DD HH:MM:SS' for offline replay/testing",
    )
    args = parser.parse_args()

    ref_dt = datetime.strptime(args.ref_time, "%Y-%m-%d %H:%M:%S") if args.ref_time else None
    engine = StrategicEWSEngine(use_awq_ml=args.use_awq_ml)
    engine.evaluate_10day_scenarios(reference_time=ref_dt)
