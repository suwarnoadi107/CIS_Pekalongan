#!/usr/bin/env python3
"""
================================================================================
🌊 AWQM S2S SYSTEM (SUBSISTEM 7) - MASTER PRODUCTION PIPELINE ORCHESTRATOR
================================================================================
Sub-Seasonal Water Quality Outlook & Probabilistic Early Warning System
(Horizon: 1-34 Days | Weekly W1-W5 & Dasarian D1-D3 | Per-Station AWQ1-AWQ3).

Arsitektur 5 Tahap:
  Stage 1 : Ingestion, Unit Harmonization, Climatology & S2S-AWS Calibration
  Stage 2 : Astronomical Tidal Harmonics & Unified Exogenous Feature Matrix
  Stage 3 : Quantile Response Model Training (+ Pooled Transfer AWQ3) & Backtest
  Stage 4 : Operational Ensemble Inference, Seamless Blending (10D -> 34D),
            Weekly (W1-W5) & Dasarian (D1-D3) Probabilistic Aggregation
  Stage 5 : Sub-Seasonal Multi-Sector EWS (9 Skenario) & Cycle/Logistics Planner

Mode CLI:
  --train        : Jalankan Stage 1 -> 2 -> 3 (melatih model, harmonik pasut, kalibrator)
  --backtest     : Jalankan evaluasi retrospektif & perbarui model_skill_registry.json
  --daily-run    : Jalankan operasional harian (Stage 1 -> 2 -> 4 -> 5)
  --stage all    : Jalankan seluruh Stage 1..5 termasuk training + backtest + inferensi
  --station AWQ1 : Filter satu stasiun tertentu
  --check-health : Cek kesiapan upstream, artefak model, dan output terbaru
  --dry-run      : Simulasi alur tanpa menulis file output
================================================================================
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config_s2s import (
    STATION_CONFIG,
    STATION_VARIABLES,
    OUTPUT_DIR,
    LOGS_DIR,
    MODELS_DIR,
    SKILL_REGISTRY_PATH,
    GCM_MODELS,
)
from connectors.s2s_climate_connector import S2SClimateConnector
from connectors.obs_history_connector import ObsHistoryConnector
from connectors.forecast10d_connector import Forecast10DConnector
from core.tidal_harmonics import TidalHarmonicModel
from core.s2s_calibrator import S2SClimateCalibrator
from core.feature_engineering import ExogenousFeatureBuilder
from core.response_model import QuantileWQResponseModel
from core.seamless_blender import SeamlessBlender
from core.period_aggregator import PeriodAggregator
from core.backtest_evaluator import S2SBacktestEvaluator
from ews.ews_s2s_engine import SubSeasonalEWSEngine


class AWQMS2SOrchestrator:
    def __init__(
        self,
        target_station: Optional[str] = None,
        dry_run: bool = False,
    ):
        self.target_station = target_station
        self.stations = [target_station] if target_station else list(STATION_CONFIG.keys())
        self.dry_run = dry_run
        self._setup_logging()

        self.obs_conn = ObsHistoryConnector()
        self.s2s_conn = S2SClimateConnector()
        self.f10_conn = Forecast10DConnector()

    def _setup_logging(self):
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        self.log_file = LOGS_DIR / f"awqm_s2s_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[
                logging.FileHandler(self.log_file, encoding="utf-8"),
                logging.StreamHandler(sys.stdout),
            ],
            force=True,
        )
        self.logger = logging.getLogger("AWQM_S2S_Orchestrator")

    def check_health(self) -> Dict[str, Any]:
        """Diagnostics checking upstream CSVs, trained models, and latest outputs."""
        s2s_avail = self.s2s_conn.check_availability()
        obs_avail = {
            f: (self.obs_conn.clean_dir / f"{f}.csv").exists()
            for f in ["AWQ1", "AWQ2", "AWQ3", "AWS1", "AWS2", "AWS3", "AWS4"]
        }
        f10_base, f10_map = self.f10_conn.load_all_10d_forecasts()
        cal_ok = S2SClimateCalibrator.load() is not None
        skill_reg = S2SBacktestEvaluator.load_registry()

        n_expected_models = sum(len(STATION_VARIABLES[s]) for s in STATION_CONFIG)
        n_loaded_models = sum(
            1
            for s in STATION_CONFIG
            for v in STATION_VARIABLES[s]
            if QuantileWQResponseModel.load(s, v) is not None
        )
        outputs_present = {
            name: (OUTPUT_DIR / name).exists()
            for name in [
                "AWQ_S2S_WEEKLY_OUTLOOK_latest.csv",
                "AWQ_S2S_DASARIAN_OUTLOOK_latest.csv",
                "AWQ_S2S_DAILY_ALL_latest.parquet",
                "AWQ_S2S_DAILY_AWQ1_latest.csv",
                "AWQ_S2S_DAILY_AWQ2_latest.csv",
                "AWQ_S2S_DAILY_AWQ3_latest.csv",
                "EWS_S2S_OUTLOOK_latest.json",
                "EWS_S2S_WEEKLY_MATRIX_latest.csv",
                "EWS_S2S_DASARIAN_MATRIX_latest.csv",
            ]
        }

        report = {
            "checked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "upstream_s2s_climate_csvs": s2s_avail,
            "upstream_obs_clean_csvs": obs_avail,
            "upstream_10d_forecasts_loaded": len(f10_map),
            "upstream_10d_base_date": str(f10_base.date()) if f10_base is not None else None,
            "calibrator_ready": cal_ok,
            "models_ready": f"{n_loaded_models}/{n_expected_models}",
            "skill_registry_entries": len(skill_reg),
            "outputs_present": outputs_present,
            "healthy": all(s2s_avail.values()) and all(obs_avail.values()) and (n_loaded_models == n_expected_models),
        }
        print(json.dumps(report, indent=2))
        return report

    def _prepare_training_context(self) -> Tuple[
        pd.DataFrame,
        Dict[str, pd.DataFrame],
        Dict[str, TidalHarmonicModel],
        Dict[str, pd.DataFrame],
        List[str],
    ]:
        aws_df = self.obs_conn.load_all_aws_standardized()
        station_raw: Dict[str, pd.DataFrame] = {}
        tidal_models: Dict[str, TidalHarmonicModel] = {}
        station_feats: Dict[str, pd.DataFrame] = {}
        feat_cols: List[str] = []

        for stn in STATION_CONFIG.keys():
            df_merged = self.obs_conn.build_station_training_frame(stn, aws_df=aws_df)
            station_raw[stn] = df_merged

            tm = TidalHarmonicModel(stn)
            if "Pasang Surut (cm)" in df_merged.columns and df_merged["Pasang Surut (cm)"].notna().sum() >= 20:
                tm.fit(df_merged["Waktu"], df_merged["Pasang Surut (cm)"])
            elif "marine_tide_avg" in df_merged.columns and df_merged["marine_tide_avg"].notna().sum() >= 20:
                tm.fit(df_merged["Waktu"], df_merged["marine_tide_avg"])
            else:
                tm.fit(df_merged["Waktu"], pd.Series(0.0, index=df_merged.index))
            tidal_models[stn] = tm

            fb = ExogenousFeatureBuilder(stn, tidal_model=tm)
            X_stn = fb.build_features(df_merged, date_col="Waktu")
            station_feats[stn] = X_stn
            if not feat_cols:
                feat_cols = ExogenousFeatureBuilder.get_feature_columns(X_stn)

        return aws_df, station_raw, tidal_models, station_feats, feat_cols

    def run_training(self, run_backtest: bool = True) -> Dict[str, Any]:
        """Stages 1-3: Fits tidal harmonics, S2S calibrator, quantile response models, and optional backtest."""
        t0 = time.time()
        self.logger.info("Memulai Training Pipeline AWQM_S2S_SYSTEM (Stages 1-3)...")
        aws_df, station_raw, tidal_models, station_feats, feat_cols = self._prepare_training_context()

        # Fit S2S-to-AWS climate distribution calibrator
        init_date, driver_map = self.s2s_conn.build_gcm_scenario_drivers(scenarios=("central",))
        central_frames = [df for (_gcm, scen), df in driver_map.items() if scen == "central"]
        s2s_central_ref = pd.concat(central_frames, ignore_index=True)
        calibrator = S2SClimateCalibrator().fit(aws_df, s2s_central_ref)

        if not self.dry_run:
            calibrator.save()
            for stn, tm in tidal_models.items():
                tm.save()

        # Train per-(Station, Variable) Quantile Response Models (+ Pooled Transfer when n_obs < 240)
        trained_count = 0
        skill_registry: Dict[str, Dict[str, object]] = S2SBacktestEvaluator.load_registry()
        evaluator = S2SBacktestEvaluator()

        for stn in self.stations:
            df_stn = station_raw[stn]
            X_stn = station_feats[stn]
            for var in STATION_VARIABLES[stn]:
                if var not in df_stn.columns:
                    continue
                y_ser = pd.to_numeric(df_stn[var], errors="coerce")
                n_obs = int(y_ser.notna().sum())

                # Build pooled list if needed for short-history stations (e.g., AWQ3)
                pooled_frames = None
                if n_obs < 240:
                    pooled_frames = []
                    for peer_stn in STATION_CONFIG.keys():
                        if var in station_raw[peer_stn].columns:
                            pooled_frames.append(
                                (peer_stn, station_feats[peer_stn], pd.to_numeric(station_raw[peer_stn][var], errors="coerce"))
                            )

                model = QuantileWQResponseModel(stn, var)
                if pooled_frames is not None and len(pooled_frames) >= 2:
                    model.fit_pooled_transfer(pooled_frames, target_station=stn, feature_cols=feat_cols)
                else:
                    model.fit(X_stn, y_ser, feature_cols=feat_cols)

                if not self.dry_run:
                    model.save()
                trained_count += 1

                if run_backtest:
                    metrics = evaluator.evaluate_station_variable(
                        stn, var, X_stn, y_ser, feat_cols, pooled_frames=pooled_frames
                    )
                    skill_registry[f"{stn}|{var}"] = metrics
                    self.logger.info(
                        f"  [Train+Eval] {stn} | {var:<18} | n={n_obs:3d} | "
                        f"W-SS={metrics['weekly_mae_skill']:+.3f} | D-SS={metrics['dasarian_mae_skill']:+.3f} | "
                        f"Cov={metrics['coverage_p10_p90']:.2f} | Conf={metrics['skill_confidence']}"
                    )

        if run_backtest and not self.dry_run:
            S2SBacktestEvaluator.save_registry(skill_registry)

        elapsed = round(time.time() - t0, 2)
        self.logger.info(f"Training selesai: {trained_count} model terlatih dalam {elapsed}s.")
        return {"status": "SUCCESS", "trained_models": trained_count, "duration_sec": elapsed}

    def run_daily_operational(self) -> Dict[str, Any]:
        """Stages 1, 2, 4, 5: Operational 34-day S2S inference, seamless blending, Weekly+Dasarian & EWS."""
        t0 = time.time()
        self.logger.info("Memulai Operational Inference Pipeline AWQM_S2S_SYSTEM (Horizon 1-34 Hari)...")

        # 1. Load historical AWS context + AWQ climatologies
        aws_df = self.obs_conn.load_all_aws_standardized()
        climatology_map: Dict[Tuple[str, str], Dict[str, object]] = {}
        for stn in self.stations:
            df_awq = self.obs_conn.load_awq_station(stn)
            for var in STATION_VARIABLES[stn]:
                climatology_map[(stn, var)] = self.obs_conn.compute_climatology(df_awq, var)

        # 2. Load S2S climate drivers (3 GCMs x 3 scenarios) & apply calibrator
        init_date, raw_driver_map = self.s2s_conn.build_gcm_scenario_drivers(
            gcms=GCM_MODELS, scenarios=("low", "central", "high")
        )
        calibrator = S2SClimateCalibrator.load()
        if calibrator is None:
            central_frames = [df for (_g, sc), df in raw_driver_map.items() if sc == "central"]
            calibrator = S2SClimateCalibrator().fit(aws_df, pd.concat(central_frames, ignore_index=True))
            if not self.dry_run:
                calibrator.save()

        cal_driver_map = {k: calibrator.transform(df) for k, df in raw_driver_map.items()}

        # 3. Load 10-day forecasts for seamless Valid_Date blending
        f10_base_date, f10_forecasts = self.f10_conn.load_all_10d_forecasts()
        f10_mae_lookup = self.f10_conn.load_calibrated_mae_lookup()
        blender = SeamlessBlender(forecasts_10d=f10_forecasts, mae_lookup_10d=f10_mae_lookup)

        # 4. Run ensemble inference per station & variable
        daily_tables: List[pd.DataFrame] = []
        alignment_modes = set()
        tidal_daily_ref: Optional[pd.DataFrame] = None

        for stn in self.stations:
            tm = TidalHarmonicModel.load(stn)
            if tm is None:
                df_m = self.obs_conn.build_station_training_frame(stn, aws_df=aws_df)
                tm = TidalHarmonicModel(stn)
                if "Pasang Surut (cm)" in df_m.columns and df_m["Pasang Surut (cm)"].notna().sum() >= 20:
                    tm.fit(df_m["Waktu"], df_m["Pasang Surut (cm)"])
                else:
                    tm.fit(df_m["Waktu"], pd.Series(0.0, index=df_m.index))

            fb = ExogenousFeatureBuilder(stn, tidal_model=tm)

            # Precompute exogenous feature matrix for each (GCM, scenario)
            feat_by_key: Dict[Tuple[str, str], pd.DataFrame] = {}
            ref_driver = None
            for key, drv_df in cal_driver_map.items():
                feat_by_key[key] = fb.build_features(drv_df, date_col="Valid_Date", history_context_df=aws_df)
                if ref_driver is None and key[1] == "central":
                    ref_driver = drv_df

            if ref_driver is None:
                ref_driver = next(iter(cal_driver_map.values()))

            if tidal_daily_ref is None and stn == "AWQ1":
                td = tm.predict(ref_driver["Valid_Date"])
                td["Step"] = ref_driver["Step"].to_numpy()
                td["Valid_Date"] = pd.to_datetime(ref_driver["Valid_Date"]).dt.strftime("%Y-%m-%d").to_numpy()
                tidal_daily_ref = td

            valid_dates = ref_driver["Valid_Date"]
            steps = ref_driver["Step"]
            first_valid_dt = pd.to_datetime(valid_dates.iloc[0])

            for var in STATION_VARIABLES[stn]:
                model = QuantileWQResponseModel.load(stn, var)
                if model is None:
                    raise FileNotFoundError(
                        f"Model belum terlatih untuk {stn} | {var}. Jalankan --train terlebih dahulu."
                    )

                # Initial-state anomaly decay only if latest obs is within 14 days of Step 1
                clim = climatology_map[(stn, var)]
                init_anom = 0.0
                if "last_obs_date" in clim and "last_obs_value" in clim:
                    gap_days = (first_valid_dt - pd.Timestamp(clim["last_obs_date"])).days
                    if 0 <= gap_days <= 14:
                        m_clim = float(clim["monthly"].get(first_valid_dt.month, clim["global_mean"]))
                        init_anom = float(clim["last_obs_value"]) - m_clim

                gcm_scen_preds: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
                for key, X_sc in feat_by_key.items():
                    gcm_scen_preds[key] = model.predict_quantiles(
                        X_sc,
                        lead_days=steps.to_numpy(dtype=float),
                        initial_anomaly=init_anom,
                    )

                tbl, align_mode = blender.build_daily_station_variable_table(
                    init_date=init_date,
                    station=stn,
                    variable=var,
                    valid_dates=valid_dates,
                    steps=steps,
                    gcm_scenario_preds=gcm_scen_preds,
                    climatology=clim,
                )
                alignment_modes.add(align_mode)
                daily_tables.append(tbl)

        daily_all = pd.concat(daily_tables, ignore_index=True)
        daily_all = blender.enforce_cross_variable_consistency(daily_all)
        final_align_mode = "valid_date_seamless" if "valid_date_seamless" in alignment_modes else "s2s_only_fallback"

        # 5. Aggregate BOTH Weekly (W1-W5) and Dasarian (D1-D3) outlooks
        skill_registry = S2SBacktestEvaluator.load_registry()
        aggregator = PeriodAggregator(climatology_map=climatology_map, skill_registry=skill_registry)
        weekly_df = aggregator.aggregate_weekly(daily_all)
        dasarian_df = aggregator.aggregate_dasarian(daily_all)

        # Build central multi-GCM mean climate frame for EWS engine
        central_dfs = [df for (_g, sc), df in cal_driver_map.items() if sc == "central"]
        clim_cat = pd.concat(central_dfs, ignore_index=True)
        num_cols = [c for c in clim_cat.columns if c not in ["Init_Date", "Valid_Date", "GCM", "Scenario", "Step"]]
        climate_central_mean = (
            clim_cat.groupby(["Step", "Valid_Date"], as_index=False)[num_cols].mean().sort_values("Step")
        )

        if tidal_daily_ref is None:
            tm0 = TidalHarmonicModel("AWQ1")
            tidal_daily_ref = tm0.predict(climate_central_mean["Valid_Date"])
            tidal_daily_ref["Step"] = climate_central_mean["Step"].to_numpy()
            tidal_daily_ref["Valid_Date"] = pd.to_datetime(climate_central_mean["Valid_Date"]).dt.strftime("%Y-%m-%d").to_numpy()

        # 6. Export Layer 1, Layer 2, and Layer 3 outputs (clean latest in Output/WaterQuality_S2S, timestamped in _archive)
        from config_s2s import ARCHIVE_DIR
        ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        ews_payload: Dict[str, Any] = {}
        if not self.dry_run:
            # Layer 1: Weekly & Dasarian Outlooks
            weekly_df.to_csv(OUTPUT_DIR / "AWQ_S2S_WEEKLY_OUTLOOK_latest.csv", index=False)
            weekly_df.to_csv(ARCHIVE_DIR / f"AWQ_S2S_WEEKLY_OUTLOOK_{ts_str}.csv", index=False)
            dasarian_df.to_csv(OUTPUT_DIR / "AWQ_S2S_DASARIAN_OUTLOOK_latest.csv", index=False)
            dasarian_df.to_csv(ARCHIVE_DIR / f"AWQ_S2S_DASARIAN_OUTLOOK_{ts_str}.csv", index=False)

            # Layer 2: Daily Seamless Trajectories (Per-station CSV + Unified Parquet)
            for stn in self.stations:
                stn_daily = daily_all[(daily_all["Station"] == stn) & (daily_all["GCM"] == "ALL")]
                stn_daily.to_csv(OUTPUT_DIR / f"AWQ_S2S_DAILY_{stn}_latest.csv", index=False)
            try:
                daily_all.to_parquet(OUTPUT_DIR / "AWQ_S2S_DAILY_ALL_latest.parquet", index=False)
            except Exception as e:
                self.logger.warning(f"Parquet export dilewati ({e}); CSV per stasiun tetap tersedia.")

            # Layer 3: Sub-Seasonal EWS & Cycle Planner
            ews_engine = SubSeasonalEWSEngine(output_dir=OUTPUT_DIR)
            ews_payload = ews_engine.build_and_export(
                init_date=init_date,
                forecast_10d_base_date=f10_base_date,
                alignment_mode=final_align_mode,
                weekly_df=weekly_df,
                dasarian_df=dasarian_df,
                climate_central_df=climate_central_mean,
                tidal_daily_df=tidal_daily_ref,
            )

        elapsed = round(time.time() - t0, 2)
        self.logger.info(
            f"Operational S2S Selesai dalam {elapsed}s | Init={init_date.date()} | "
            f"Mode={final_align_mode} | Weekly rows={len(weekly_df)} | Dasarian rows={len(dasarian_df)} | "
            f"Overall EWS={ews_payload.get('overall_s2s_outlook_status', 'DRY_RUN')}"
        )
        return {
            "status": "SUCCESS",
            "s2s_init_date": str(init_date.date()),
            "alignment_mode": final_align_mode,
            "daily_rows": len(daily_all),
            "weekly_rows": len(weekly_df),
            "dasarian_rows": len(dasarian_df),
            "overall_status": ews_payload.get("overall_s2s_outlook_status"),
            "duration_sec": elapsed,
        }


def parse_args():
    p = argparse.ArgumentParser(description="AWQM_S2S_SYSTEM Master Orchestrator")
    p.add_argument("--train", action="store_true", help="Latih harmonik pasut, kalibrator S2S, dan model respons kuantil")
    p.add_argument("--backtest", action="store_true", help="Jalankan evaluasi retrospektif & perbarui skill registry")
    p.add_argument("--daily-run", action="store_true", help="Jalankan inferensi operasional 34 hari + EWS S2S")
    p.add_argument("--stage", type=str, default=None, help="Opsi: 'all' (train + backtest + daily-run)")
    p.add_argument("--station", type=str, default=None, choices=["AWQ1", "AWQ2", "AWQ3"], help="Filter stasiun")
    p.add_argument("--check-health", action="store_true", help="Periksa kesehatan subsistem")
    p.add_argument("--dry-run", action="store_true", help="Simulasi tanpa menulis output")
    return p.parse_args()


def main():
    args = parse_args()
    orch = AWQMS2SOrchestrator(target_station=args.station, dry_run=args.dry_run)

    if args.check_health:
        orch.check_health()
        return

    if args.stage == "all":
        orch.run_training(run_backtest=True)
        orch.run_daily_operational()
        return

    ran_any = False
    if args.train or args.backtest:
        orch.run_training(run_backtest=True)
        ran_any = True
    if args.daily_run:
        orch.run_daily_operational()
        ran_any = True

    if not ran_any:
        orch.check_health()


if __name__ == "__main__":
    main()
