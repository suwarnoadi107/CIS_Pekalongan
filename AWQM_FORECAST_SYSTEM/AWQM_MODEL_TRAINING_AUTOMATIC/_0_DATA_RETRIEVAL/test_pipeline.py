"""
Comprehensive Unit & Integration Test Suite for 0_DATA_RETRIEVAL & 1_DATA_QC Pipeline.
"""

import os
import sys
import unittest
import tempfile
import shutil
import pandas as pd
import numpy as np
from datetime import datetime, date

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.append(script_dir)
sys.path.append(os.path.join(project_root, "_1_DATA_QC"))

from awqs_retrieval import standardize_csv, STATION_NAME_MAP
from automate_retrieval import get_quarterly_dates
from automate_merge import find_dataset_folders, extract_station_name, merge_datasets, COLUMN_RENAMES


class TestQuarterlyDates(unittest.TestCase):
    """Test quarterly date boundary calculations."""

    def test_quarterly_schedule_months(self):
        # Month 4 (April) -> Q1 of current year
        s, e = get_quarterly_dates(ref_date=date(2026, 4, 15))
        self.assertEqual(s, date(2026, 1, 1))
        self.assertEqual(e, date(2026, 3, 31))

        # Month 7 (July) -> Q2 of current year
        s, e = get_quarterly_dates(ref_date=date(2026, 7, 1))
        self.assertEqual(s, date(2026, 4, 1))
        self.assertEqual(e, date(2026, 6, 30))

        # Month 10 (October) -> Q3 of current year
        s, e = get_quarterly_dates(ref_date=date(2026, 10, 1))
        self.assertEqual(s, date(2026, 7, 1))
        self.assertEqual(e, date(2026, 9, 30))

        # Month 1 (January) -> Q4 of previous year
        s, e = get_quarterly_dates(ref_date=date(2026, 1, 1))
        self.assertEqual(s, date(2025, 10, 1))
        self.assertEqual(e, date(2025, 12, 31))

    def test_explicit_quarter_overrides(self):
        s, e = get_quarterly_dates(quarter=1, year=2026)
        self.assertEqual(s, date(2026, 1, 1))
        self.assertEqual(e, date(2026, 3, 31))

        s, e = get_quarterly_dates(quarter=2, year=2026)
        self.assertEqual(s, date(2026, 4, 1))
        self.assertEqual(e, date(2026, 6, 30))

        s, e = get_quarterly_dates(quarter=3, year=2026)
        self.assertEqual(s, date(2026, 7, 1))
        self.assertEqual(e, date(2026, 9, 30))

        s, e = get_quarterly_dates(quarter=4, year=2026)
        self.assertEqual(s, date(2026, 10, 1))
        self.assertEqual(e, date(2026, 12, 31))


class TestStationNameExtraction(unittest.TestCase):
    """Test station identifier regex parsing."""

    def test_extract_station_name(self):
        self.assertEqual(extract_station_name("AWS1.csv"), "AWS1")
        self.assertEqual(extract_station_name("aws1_20260730.csv"), "AWS1")
        self.assertEqual(extract_station_name("AWQ2_data_raw.csv"), "AWQ2")
        self.assertEqual(extract_station_name("AWQ3.csv"), "AWQ3")
        self.assertEqual(extract_station_name("custom_station.csv"), "custom_station")


class TestCSVStandardization(unittest.TestCase):
    """Test raw CSV standardization into continuous daily grids."""

    def test_standardize_csv_aws_daily(self):
        raw_csv = (
            "Tanggal (WIB),Curah Hujan (mm/hari),Suhu Udara (C)\n"
            "2026-04-01,0.0,25.0\n"
            "2026-04-02,1.2,24.8\n"
        ).encode("utf-8")

        df = standardize_csv(raw_csv, "AWS1", "2026-04-01", "2026-04-03", max_cutoff=pd.to_datetime("2026-04-03"))
        self.assertIn("Time", df.columns)
        self.assertEqual(len(df), 3)  # 2026-04-01, 2026-04-02, 2026-04-03
        self.assertEqual(df.loc[0, "Time"], "2026-04-01")
        self.assertIn("Curah Hujan (mm/hari)", df.columns)

    def test_standardize_csv_time_column(self):
        raw_csv = (
            "Waktu (WIB),Suhu Air (°C),pH\n"
            "2026-04-01,28.0,7.2\n"
        ).encode("utf-8")

        df = standardize_csv(raw_csv, "AWQ1", "2026-04-01", "2026-04-01", max_cutoff=pd.to_datetime("2026-04-01"))
        self.assertIn("Time", df.columns)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.loc[0, "Time"], "2026-04-01")


class TestDatasetMergingPipeline(unittest.TestCase):
    """Test end-to-end dataset discovery, schema unification, deduplication, and daily merging."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.retrieval_dir = os.path.join(self.temp_dir, "0_DATA_RETRIEVAL")
        self.output_dir = os.path.join(self.temp_dir, "_1_DATA_QC", "DATASET")
        
        # Create DATASET_V0
        v0_dir = os.path.join(self.retrieval_dir, "DATASET_V0")
        os.makedirs(v0_dir, exist_ok=True)
        
        dates_v0 = pd.date_range("2026-01-01", "2026-01-03", freq="D")
        df_v0 = pd.DataFrame({
            "Time": dates_v0.strftime("%Y-%m-%d"),
            "Curah Hujan (mm/hari)": [0.0, 0.0, 5.0],
            "Suhu Udara (C)": [24.0, 24.1, 24.5]
        })
        df_v0.to_csv(os.path.join(v0_dir, "AWS1.csv"), index=False)

        # Create DATASET_2026-01-01_2026-01-05
        new_dir = os.path.join(self.retrieval_dir, "DATASET_2026-01-01_2026-01-05")
        os.makedirs(new_dir, exist_ok=True)
        
        dates_new = pd.date_range("2026-01-03", "2026-01-05", freq="D")
        df_new = pd.DataFrame({
            "Tanggal (WIB)": dates_new.strftime("%Y-%m-%d"),
            "Curah Hujan (mm/hari)": [5.0, 1.0, 0.0],
            "Suhu Udara (C)": [24.5, 25.0, 25.5]
        })
        df_new.to_csv(os.path.join(new_dir, "AWS1.csv"), index=False)

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_merge_datasets(self):
        summary = merge_datasets(retrieval_dir=self.retrieval_dir, output_dir=self.output_dir)
        self.assertEqual(len(summary), 1)
        
        merged_file = os.path.join(self.output_dir, "AWS1.csv")
        self.assertTrue(os.path.exists(merged_file))
        
        merged_df = pd.read_csv(merged_file)
        self.assertIn("Time", merged_df.columns)
        self.assertIn("Curah Hujan (mm/hari)", merged_df.columns)
        self.assertIn("Suhu Udara (C)", merged_df.columns)
        self.assertNotIn("Unnamed: 0", merged_df.columns)
        
        # Check rows: 2026-01-01, 02, 03, 04, 05 = 5 unique days
        self.assertEqual(len(merged_df), 5)
        
        # Verify timestamps are sorted chronologically
        merged_df["Time"] = pd.to_datetime(merged_df["Time"])
        self.assertTrue(merged_df["Time"].is_monotonic_increasing)


if __name__ == "__main__":
    unittest.main()
