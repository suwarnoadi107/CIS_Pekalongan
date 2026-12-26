"""
Main Data Preprocessing Pipeline Orchestrator for AWS & AWQ Datasets.
Integrates Schema Standardization, Physical Validation, Anomaly Detection, and Smart Imputation.
"""

import pandas as pd
import numpy as np
import os
import glob
import json
import logging
from datetime import datetime

from src.schema import SchemaStandardizer
from src.validation import DataValidator
from src.anomaly import TimeSeriesAnomalyDetector
from src.imputation import SmartImputer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class EnvironmentalDataPipeline:
    """End-to-end automated preprocessing pipeline for environmental sensor datasets."""

    def __init__(self, output_dir: str = None):
        if output_dir is None:
            output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "CLEAN_DATASET"))
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.reports = {}

    def detect_dataset_type(self, df: pd.DataFrame, filename: str) -> str:
        """Determines if the dataset is AWS or AWQ based on filename or column names."""
        filename_upper = os.path.basename(filename).upper()
        if "AWS" in filename_upper:
            return "AWS"
        elif "AWQ" in filename_upper:
            return "AWQ"

        # Fallback to column inspection
        cols = [c.lower() for c in df.columns]
        if any("hujan" in c or "radiasi" in c or "angin" in c for c in cols):
            return "AWS"
        elif any("ph" in c or "do" in c or "bod" in c or "salinitas" in c for c in cols):
            return "AWQ"
        
        return "AWS"

    def process_file(self, file_path: str) -> pd.DataFrame:
        """Processes a single raw CSV dataset file through the complete pipeline."""
        filename = os.path.basename(file_path)
        logging.info(f"--- Processing: {filename} ---")

        df_raw = pd.read_csv(file_path)
        ds_type = self.detect_dataset_type(df_raw, filename)
        logging.info(f"Dataset Type Detected: {ds_type}")

        report = {
            "filename": filename,
            "dataset_type": ds_type,
            "raw_rows": len(df_raw),
            "processed_at": datetime.now().isoformat(),
        }

        # Step 1: Schema Standardization & Hourly Grid
        df_clean = SchemaStandardizer.standardize(df_raw, filename=filename)
        df_clean = SchemaStandardizer.enforce_hourly_grid(df_clean)
        report["grid_rows"] = len(df_clean)

        # Step 2: Physical Bound Validation
        validator = DataValidator(dataset_type=ds_type)
        df_clean, bound_anomalies = validator.validate_bounds(df_clean)
        report["physical_bound_anomalies"] = bound_anomalies

        # Step 3: Logical Domain Rules
        df_clean, rule_anomalies = validator.validate_logical_rules(df_clean)
        report["logical_rule_anomalies"] = rule_anomalies

        # Step 4: Flatline / Stuck Sensor Detection
        df_clean, flatline_anomalies = validator.detect_flatlines(df_clean)
        report["flatline_anomalies"] = flatline_anomalies

        # Step 5: Anomaly Detection (Step Jumps & Hampel Spikes)
        anomaly_detector = TimeSeriesAnomalyDetector()
        df_clean, step_jump_anomalies = anomaly_detector.detect_step_jumps(df_clean)
        df_clean, hampel_spikes = anomaly_detector.detect_hampel_outliers(df_clean)
        report["step_jump_anomalies"] = step_jump_anomalies
        report["hampel_spike_anomalies"] = hampel_spikes

        # Step 6: NA Imputation
        imputer = SmartImputer()
        df_clean, impute_stats = imputer.impute(df_clean)
        report["imputation_stats"] = impute_stats

        # Save Cleaned CSV
        output_file = os.path.join(self.output_dir, filename)
        df_clean.to_csv(output_file, index=False)
        logging.info(f"Cleaned dataset saved to: {output_file}")

        self.reports[filename] = report
        return df_clean

    def process_folder(self, input_dir: str) -> dict:
        """Processes all CSV files in the input directory."""
        csv_files = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
        if not csv_files:
            logging.warning(f"No CSV files found in {input_dir}")
            return {}

        for f in csv_files:
            self.process_file(f)

        # Generate and save consolidated audit report
        report_path = os.path.join(self.output_dir, "data_quality_audit_report.json")
        with open(report_path, "w") as rf:
            json.dump(self.reports, rf, indent=2)

        logging.info(f"Audit report saved to: {report_path}")
        return self.reports
