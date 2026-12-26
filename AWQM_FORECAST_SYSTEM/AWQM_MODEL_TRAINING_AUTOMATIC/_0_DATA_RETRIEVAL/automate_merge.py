"""
Automated Data Merging Script for AWS and AWQ Datasets.

This script scans the 0_DATA_RETRIEVAL directory for DATASET_V0 and all periodic dataset folders
(e.g., DATASET_startdate_enddate). It merges corresponding station files (AWQ1, AWQ2, AWQ3, AWS1, AWS2),
standardizes column schemas and timestamps, removes duplicate records, sorts chronologically,
and saves the unified output to _1_DATA_QC/DATASET/.
"""

import os
import re
import sys
import glob
import pandas as pd
import argparse
from datetime import datetime

import numpy as np

# Standard column rename dictionary to unify raw retrieval headers with daily schema
COLUMN_RENAMES = {
    # Timestamp columns
    "Tanggal (WIB)": "Time",
    "Waktu (WIB)": "Time",
    "waktu": "Time",
    "timestamp": "Time",
    "datetime": "Time",
    "time": "Time",
    
    # AWS Columns
    "Intensitas Hujan (mm/jam)": "Curah Hujan (mm/hari)",
    "Curah Hujan (mm/jam)": "Curah Hujan (mm/hari)",
    "Suhu Udara (°C)": "Suhu Udara (C)",
    "Kelembapan Udara (%)": "Kelembapan (%)",
    "Kelembaban (%)": "Kelembapan (%)",
    "Radiasi Matahari (W/m²)": "Radiasi Matahari (MJ/m2/day)",
    "Radiasi Matahari (W/m2)": "Radiasi Matahari (MJ/m2/day)",
    "Suhu Titik Embun (°C)": "Suhu Titik Embun (C)",
    "Tekanan (hPa)": "Tekanan Udara (hPa)",
    "Arah Angin (°)": "Arah Angin (degree)",
    "Suhu Udara Minimum (°C)": "Suhu Udara Minimum (C)",
    "Suhu Udara Maksimum (°C)": "Suhu Udara Maksimum (C)",
    "Kelembapan Udara Minimum (%)": "Kelembapan Minimum (%)",
    "Kelembapan Udara Maksimum (%)": "Kelembapan Maksimum (%)",
    "Kecapatan Angin (m/s)": "Kecepatan Angin (m/s)",
    "Kecepatan Angin (m/s)": "Kecepatan Angin (m/s)",
    "Kecapatan Angin Minimum (m/s)": "Kecepatan Angin Minimum (m/s)",
    "Kecepatan Angin Minimum (m/s)": "Kecepatan Angin Minimum (m/s)",
    "Kecapatan Angin Maksimum (m/s)": "Kecepatan Angin Maksimum (m/s)",
    "Kecepatan Angin Maksimum (m/s)": "Kecepatan Angin Maksimum (m/s)",

    # AWQ Columns
    "Suhu Air (°C)": "Suhu Air (C)",
}

COLUMNS_TO_DROP = ["Unnamed: 0", "hour", "count"]


def find_dataset_folders(retrieval_dir):
    """
    Find DATASET_V0 and all DATASET_*_* directories inside retrieval_dir that contain CSV files.
    """
    folders = []
    if not os.path.exists(retrieval_dir):
        print(f"Error: Retrieval directory {retrieval_dir} does not exist.")
        return folders

    for entry in sorted(os.listdir(retrieval_dir)):
        full_path = os.path.join(retrieval_dir, entry)
        if os.path.isdir(full_path):
            if entry == "DATASET_V0" or entry.startswith("DATASET_"):
                csv_files = glob.glob(os.path.join(full_path, "*.csv"))
                if csv_files:
                    folders.append(full_path)
                else:
                    print(f"[Notice] Skipping empty dataset folder (no CSV files): {entry}")
                
    return folders


def extract_station_name(filename):
    """
    Extract station identifier (e.g. AWS1, AWQ1, AWS2, AWQ2, AWQ3) from filename.
    Matches strings like AWS1.csv, AWS1_20260730.csv, AWQ1_data.csv.
    """
    basename = os.path.basename(filename)
    match = re.match(r"^(AW[SQ]\d+)", basename, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return os.path.splitext(basename)[0]


def merge_datasets(retrieval_dir=None, output_dir=None):
    """
    Merge station files across DATASET_V0 and all DATASET_*_* folders.
    Save results into output_dir (defaults to _1_DATA_QC/DATASET).
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, ".."))
    
    if retrieval_dir is None:
        retrieval_dir = script_dir
    if output_dir is None:
        output_dir = os.path.join(project_root, "_1_DATA_QC", "DATASET")
        
    os.makedirs(output_dir, exist_ok=True)
    
    dataset_folders = find_dataset_folders(retrieval_dir)
    print(f"Found {len(dataset_folders)} dataset folders: {[os.path.basename(f) for f in dataset_folders]}")
    
    if not dataset_folders:
        print("No dataset folders found for merging.")
        return
        
    # Group files by station name
    station_files_map = {}
    for folder in dataset_folders:
        csv_files = glob.glob(os.path.join(folder, "*.csv"))
        for csv_file in csv_files:
            st_name = extract_station_name(csv_file)
            if st_name not in station_files_map:
                station_files_map[st_name] = []
            station_files_map[st_name].append((folder, csv_file))

    print(f"Identified station datasets to merge: {sorted(list(station_files_map.keys()))}")
    
    # Process each station
    summary_report = []
    
    for station_name in sorted(station_files_map.keys()):
        file_entries = station_files_map[station_name]
        print(f"\n--- Merging data for station: {station_name} ---")
        
        dfs = []
        target_columns_order = None
        
        for folder, file_path in file_entries:
            folder_name = os.path.basename(folder)
            try:
                df = pd.read_csv(file_path)
                
                # Apply column renaming
                df = df.rename(columns=COLUMN_RENAMES)
                
                # Replace -9999 missing value sentinels with NaN
                df = df.replace([-9999, -9999.0, "-9999", "-9999.0"], np.nan)

                # Drop unneeded index/helper columns and empty un-named columns
                unnamed_cols = [c for c in df.columns if str(c).startswith("Unnamed") or str(c).strip() == ""]
                to_drop = [c for c in COLUMNS_TO_DROP if c in df.columns] + unnamed_cols
                if to_drop:
                    df = df.drop(columns=list(set(to_drop)), errors="ignore")
                    
                if "Time" not in df.columns:
                    print(f"  [Warning] 'Time' column missing in {folder_name}/{os.path.basename(file_path)}, skipping.")
                    continue
                    
                df["Time"] = pd.to_datetime(df["Time"], errors="coerce").dt.floor("D")
                df = df.dropna(subset=["Time"])
                
                # Save column order from DATASET_V0 if available
                if folder_name == "DATASET_V0" and target_columns_order is None:
                    target_columns_order = [c for c in df.columns if c not in unnamed_cols]
                    
                print(f"  Loaded {len(df)} rows from {folder_name}")
                dfs.append(df)
            except Exception as e:
                print(f"  [Error] Failed to read {file_path}: {e}")
                
        if not dfs:
            print(f"No valid data loaded for station {station_name}.")
            continue
            
        # Combine all DataFrames for this station
        merged_df = pd.concat(dfs, ignore_index=True)
        total_raw_rows = len(merged_df)
        
        # Deduplicate timestamps, keeping last entry
        merged_df = merged_df.drop_duplicates(subset=["Time"], keep="last")
        merged_df = merged_df.sort_values(by="Time").reset_index(drop=True)
        
        # Ensure column order matches target if set
        if target_columns_order is not None:
            # Add any missing columns
            for col in target_columns_order:
                if col not in merged_df.columns:
                    merged_df[col] = pd.NA
            # Preserve target order and append extra columns if any
            extra_cols = [c for c in merged_df.columns if c not in target_columns_order]
            merged_df = merged_df[target_columns_order + extra_cols]
            
        min_time = merged_df["Time"].min().strftime("%Y-%m-%d") if not merged_df.empty else "N/A"
        max_time = merged_df["Time"].max().strftime("%Y-%m-%d") if not merged_df.empty else "N/A"
        
        # Format Time column as YYYY-MM-DD
        merged_df["Time"] = merged_df["Time"].dt.strftime("%Y-%m-%d")
        if station_name.startswith("MARINE"):
            merged_df = merged_df.rename(columns={"Time": "time"})
        
        out_filename = f"{station_name}.csv"
        out_path = os.path.join(output_dir, out_filename)
        merged_df.to_csv(out_path, index=False)
        
        print(f"  [SUCCESS] Merged {total_raw_rows} total rows -> {len(merged_df)} unique rows ({min_time} to {max_time})")
        print(f"  Saved to: {out_path}")
        
        summary_report.append({
            "Station": station_name,
            "Datasets Merged": len(file_entries),
            "Raw Rows": total_raw_rows,
            "Merged Rows": len(merged_df),
            "Start Time": min_time,
            "End Time": max_time,
            "Output File": out_path
        })
        
    print("\n" + "="*70)
    print("SUMMARY OF MERGED DATASETS saved to _1_DATA_QC/DATASET:")
    print("="*70)
    summary_df = pd.DataFrame(summary_report)
    print(summary_df.to_string(index=False))
    return summary_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automate merging DATASET_V0 with all DATASET_*_* into _1_DATA_QC/DATASET.")
    parser.add_argument("--retrieval-dir", type=str, default=None, help="Path to 0_DATA_RETRIEVAL folder")
    parser.add_argument("--output-dir", type=str, default=None, help="Path to _1_DATA_QC/DATASET output folder")
    
    args = parser.parse_args()
    merge_datasets(retrieval_dir=args.retrieval_dir, output_dir=args.output_dir)
