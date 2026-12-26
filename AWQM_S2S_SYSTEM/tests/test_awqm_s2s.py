"""
test_awqm_s2s.py
----------------
Automated unit, schema contract, seamless blending, and output integrity tests
for AWQM_S2S_SYSTEM (Weekly W1-W5 & Dasarian D1-D3, per AWQ station).
"""

import json
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config_s2s import (
    OUTPUT_DIR,
    STATION_VARIABLES,
    VARIABLE_META,
    SKILL_REGISTRY_PATH,
)
from connectors.s2s_climate_connector import S2SClimateConnector
from core.tidal_harmonics import TidalHarmonicModel
from core.seamless_blender import SeamlessBlender


class TestAWQMS2SUnitAndContracts(unittest.TestCase):
    def test_ssrd_unit_conversion_to_mj_m2_day(self):
        conn = S2SClimateConnector()
        tables = conn.load_raw_station_tables()
        self.assertIn("SSRD", tables)
        ssrd_mean = tables["SSRD"]["Mean"]
        # Raw SSRD is ~200 W/m2; converted MJ/m2/day must be ~5..30 MJ/m2/day
        self.assertLess(float(ssrd_mean.max()), 35.0)
        self.assertGreater(float(ssrd_mean.mean()), 5.0)

    def test_tidal_harmonic_extrapolation_34_days(self):
        dates_hist = pd.date_range("2025-09-01", periods=180, freq="D")
        elapsed = np.arange(180, dtype=float)
        tide_syn = 15.0 * np.sin(2.0 * np.pi * elapsed / 14.765294) + 5.0
        tm = TidalHarmonicModel("AWQ1").fit(pd.Series(dates_hist), pd.Series(tide_syn))

        dates_fut = pd.date_range("2026-03-01", periods=34, freq="D")
        pred = tm.predict(pd.Series(dates_fut))
        self.assertEqual(len(pred), 34)
        self.assertTrue((pred["spring_tide_idx"].between(-1.0, 1.0)).all())
        self.assertFalse(pred["tide_harmonic_cm"].isna().any())

    def test_seamless_blending_overlap_and_fallback(self):
        init_dt = pd.Timestamp("2026-10-24")
        vdates = pd.date_range("2026-10-25", periods=34, freq="D")
        steps = pd.Series(np.arange(1, 35))
        s2s_preds = {
            ("ECMWF", "central"): {
                "p10": np.full(34, 4.0),
                "p50": np.full(34, 5.0),
                "p90": np.full(34, 6.0),
            },
            ("JMA", "central"): {
                "p10": np.full(34, 4.2),
                "p50": np.full(34, 5.2),
                "p90": np.full(34, 6.2),
            },
        }
        clim = {"global_mean": 5.0, "global_std": 0.8, "monthly": {10: 5.0, 11: 5.0}}

        # Case A: Overlapping 10D forecast (days 1-10)
        f10_df = pd.DataFrame({
            "Valid_Date": vdates[:10],
            "Predicted_Value": np.full(10, 7.0),
        })
        blender_ov = SeamlessBlender(
            forecasts_10d={("AWQ1", "DO (mg/L)"): f10_df},
            mae_lookup_10d={("AWQ1", "DO (mg/L)"): 0.5},
        )
        df_ov, mode_ov = blender_ov.build_daily_station_variable_table(
            init_dt, "AWQ1", "DO (mg/L)", pd.Series(vdates), steps, s2s_preds, clim
        )
        self.assertEqual(mode_ov, "valid_date_seamless")
        all_ov = df_ov[df_ov["GCM"] == "ALL"].sort_values("Lead_Day")
        # Day 1..7 purely 10D (7.0), Day 8..10 blended smoothly toward S2S (~5.1), Day 11 pure S2S
        self.assertAlmostEqual(float(all_ov.iloc[0]["Median_P50"]), 7.0, places=2)
        self.assertEqual(all_ov.iloc[0]["Source_Blend"], "10D_Forecast")
        self.assertEqual(all_ov.iloc[7]["Source_Blend"], "Blended")
        self.assertGreater(float(all_ov.iloc[7]["Median_P50"]), float(all_ov.iloc[8]["Median_P50"]))
        self.assertGreater(float(all_ov.iloc[8]["Median_P50"]), float(all_ov.iloc[9]["Median_P50"]))
        self.assertEqual(all_ov.iloc[10]["Source_Blend"], "S2S_Model")

        # Case B: Asynchronous stale 10D forecast -> graceful fallback
        f10_stale = pd.DataFrame({
            "Valid_Date": pd.date_range("2026-09-29", periods=10, freq="D"),
            "Predicted_Value": np.full(10, 7.0),
        })
        blender_fb = SeamlessBlender(forecasts_10d={("AWQ1", "DO (mg/L)"): f10_stale})
        df_fb, mode_fb = blender_fb.build_daily_station_variable_table(
            init_dt, "AWQ1", "DO (mg/L)", pd.Series(vdates), steps, s2s_preds, clim
        )
        self.assertEqual(mode_fb, "s2s_only_fallback")
        self.assertTrue((df_fb["Source_Blend"] == "S2S_Model").all())


class TestAWQMS2SGeneratedOutputs(unittest.TestCase):
    def test_layer1_weekly_and_dasarian_contracts(self):
        for fname, expected_bins, expected_type in [
            ("AWQ_S2S_WEEKLY_OUTLOOK_latest.csv", ["W1", "W2", "W3", "W4", "W5"], "WEEKLY"),
            ("AWQ_S2S_DASARIAN_OUTLOOK_latest.csv", ["D1", "D2", "D3"], "DASARIAN"),
        ]:
            path = OUTPUT_DIR / fname
            self.assertTrue(path.exists(), f"Missing output file: {path}")
            df = pd.read_csv(path)
            self.assertFalse(df.empty)
            self.assertTrue((df["Period_Type"] == expected_type).all())
            self.assertEqual(sorted(df["Period_Bin"].unique().tolist()), sorted(expected_bins))
            self.assertEqual(sorted(df["Station"].unique().tolist()), ["AWQ1", "AWQ2", "AWQ3"])

            # Strict quantile monotonicity
            self.assertTrue((df["P10"] <= df["P25"] + 1e-6).all())
            self.assertTrue((df["P25"] <= df["Median_P50"] + 1e-6).all())
            self.assertTrue((df["Median_P50"] <= df["P75"] + 1e-6).all())
            self.assertTrue((df["P75"] <= df["P90"] + 1e-6).all())

            # Probabilities sum to 1.0
            prob_sum = df["Prob_Normal"] + df["Prob_Waspada"] + df["Prob_Siaga"] + df["Prob_Kritis"]
            self.assertTrue(np.allclose(prob_sum, 1.0, atol=1e-3))
            self.assertTrue(df["GCM_Agreement_Pct"].between(0.0, 100.0).all())
            self.assertTrue(df["Skill_Confidence"].isin(["High", "Medium", "Low"]).all())

            # Anomaly sign consistency with Anomaly_Category
            self.assertFalse(((df["Anomaly"] < 0) & (df["Anomaly_Category"] == "ABOVE_NORMAL")).any())
            self.assertFalse(((df["Anomaly"] > 0) & (df["Anomaly_Category"] == "BELOW_NORMAL")).any())

    def test_layer2_daily_station_csvs_and_parquet(self):
        pq_path = OUTPUT_DIR / "AWQ_S2S_DAILY_ALL_latest.parquet"
        self.assertTrue(pq_path.exists())
        df_pq = pd.read_parquet(pq_path)
        self.assertFalse(df_pq.empty)

        for stn, vars_list in STATION_VARIABLES.items():
            csv_p = OUTPUT_DIR / f"AWQ_S2S_DAILY_{stn}_latest.csv"
            self.assertTrue(csv_p.exists())
            df = pd.read_csv(csv_p)
            self.assertEqual(len(df), len(vars_list) * 34)
            self.assertTrue((df["P10"] <= df["P25"] + 1e-6).all())
            self.assertTrue((df["P25"] <= df["Median_P50"] + 1e-6).all())
            self.assertTrue((df["Median_P50"] <= df["P75"] + 1e-6).all())
            self.assertTrue((df["P75"] <= df["P90"] + 1e-6).all())

            # Enforce physical bounds per variable
            for var, grp in df.groupby("Variable"):
                lo, hi = VARIABLE_META[var]["bounds"]
                self.assertTrue((grp["P10"] >= lo - 1e-4).all(), f"{stn} {var} below {lo}")
                self.assertTrue((grp["P90"] <= hi + 1e-4).all(), f"{stn} {var} above {hi}")

            # Enforce BOD5 <= 0.40 * COD
            bod = df[df["Variable"] == "BOD5 (mg/L)"].set_index("Valid_Date")["Median_P50"]
            cod = df[df["Variable"] == "COD (mg/L)"].set_index("Valid_Date")["Median_P50"]
            if not bod.empty and not cod.empty:
                self.assertTrue((bod <= 0.40 * cod + 1e-3).all(), f"BOD5/COD ratio violated at {stn}")

    def test_layer3_ews_json_and_matrices(self):
        json_p = OUTPUT_DIR / "EWS_S2S_OUTLOOK_latest.json"
        w_csv = OUTPUT_DIR / "EWS_S2S_WEEKLY_MATRIX_latest.csv"
        d_csv = OUTPUT_DIR / "EWS_S2S_DASARIAN_MATRIX_latest.csv"
        for p in [json_p, w_csv, d_csv]:
            self.assertTrue(p.exists(), f"Missing EWS output: {p}")

        with open(json_p, "r", encoding="utf-8") as f:
            payload = json.load(f)

        self.assertEqual(payload["spatial_mode"], "station_point_awq")
        self.assertEqual(payload["horizon_days"], 34)
        self.assertEqual(len(payload["weekly_risk_matrix"]), 5)
        self.assertEqual(len(payload["dasarian_risk_matrix"]), 3)
        self.assertEqual(sorted(payload["station_summaries"].keys()), ["AWQ1", "AWQ2", "AWQ3"])

        budget = payload["logistics_34day_budget_per_ha"]
        self.assertGreaterEqual(
            budget["expected_solar_fuel_liters_per_ha"]["p90"],
            budget["expected_solar_fuel_liters_per_ha"]["p50"],
        )
        self.assertGreaterEqual(
            budget["expected_dolomite_lime_kg_per_ha"]["p90"],
            budget["expected_dolomite_lime_kg_per_ha"]["p50"],
        )

    def test_skill_registry_populated(self):
        self.assertTrue(SKILL_REGISTRY_PATH.exists())
        with open(SKILL_REGISTRY_PATH, "r", encoding="utf-8") as f:
            reg = json.load(f)
        metrics = reg.get("metrics", {})
        expected_total = sum(len(v) for v in STATION_VARIABLES.values())
        self.assertEqual(len(metrics), expected_total)


if __name__ == "__main__":
    unittest.main(verbosity=2)
