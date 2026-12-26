"""
Data preparation module for raw AWS and AWQ station CSV logs.

This module contains the `DataPreparation` class which parses, standardizes column headers,
converts numerical data types, interpolates missing values over datetime indices, limits data
to recent 25-hour windows, and saves cleaned observations ready for preprocessing.
"""

import numpy as np
import pandas as pd
import os
import glob
from config import observation_raw_1, observation_raw_2

class DataPreparation:
    """
    Prepares raw station CSV files by standardizing schema, interpolating missing values,
    and filtering recent observation windows.

    This class iterates through raw observation CSV files in `folder_input`, maps heterogeneous column headers
    to standard names, cleans missing value placeholders (-9999), performs time-based missing value interpolation,
    filters the dataset to the latest 25-hour observation window, and writes cleaned files to `folder_output`.

    Attributes:
        folder_input (str): Absolute directory path for raw CSV files.
        folder_output (str): Absolute directory path for cleaned CSV output files.
    """
    def __init__(self, folder_input=observation_raw_1, folder_output=observation_raw_2):
        """
        Initialize DataPreparation paths.

        Resolves relative folder paths to absolute filesystem locations using the current script directory.

        Args:
            folder_input (str, optional): Relative or absolute path to raw observation input folder.
                Defaults to observation_raw_1.
            folder_output (str, optional): Relative or absolute path to target cleaned output folder.
                Defaults to observation_raw_2.
        """
        self.folder_input = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder_input)
        self.folder_output = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder_output)

    def process_file(self, file_path, output_dir):
        """
        Process a single raw station CSV file: rename columns, align schema, interpolate,
        and save the latest 25-hour record window.

        Execution steps:
        1. Parse filename to identify station type ('AWS' vs 'AWQ') and station name.
        2. Map localized or variant column names to canonical internal names.
        3. Replace missing indicator values (-9999) with `np.nan`.
        4. Sort records by datetime index and drop duplicate timestamps.
        5. Remove trailing rows dominated by NaNs.
        6. Apply time-based linear interpolation (`method='time'`).
        7. Filter rows to retain only the recent 25-hour time window (`max_time - 25h`).
        8. Write output CSV to `output_dir`.

        Args:
            file_path (str): File path to the raw input CSV file.
            output_dir (str): Destination directory where cleaned output CSV should be stored.

        Returns:
            None: Writes processed CSV file directly to disk (`output_dir/{station_name}.csv`).

        Raises:
            Exception: Logged when file reading or CSV processing encounters an error.
        """
        filename = os.path.basename(file_path)
        is_aws = filename.startswith("AWS")
        is_awq = filename.startswith("AWQ")
        
        if not (is_aws or is_awq):
            return
            
        station_name = filename.split('_')[0]
        
        try:
            # Load CSV
            df = pd.read_csv(file_path)
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            return

        # Rename columns safely using substrings
        new_cols = []
        for col in df.columns:
            if "Waktu" in col: new_cols.append("Time")
            elif is_aws:
                if "Intensitas Hujan" in col: new_cols.append("Curah Hujan (mm/jam)")
                elif "Suhu Udara Minimum" in col: new_cols.append("Suhu Udara Minimum (C)")
                elif "Suhu Udara Maksimum" in col: new_cols.append("Suhu Udara Maksimum (C)")
                elif "Suhu Udara" in col: new_cols.append("Suhu Udara (C)")
                elif "Suhu Titik Embun" in col: new_cols.append("Suhu Titik Embun (C)")
                elif "Kelembapan Udara Minimum" in col: new_cols.append("Kelembapan Minimum (%)")
                elif "Kelembapan Udara Maksimum" in col: new_cols.append("Kelembapan Maksimum (%)")
                elif "Kelembapan Udara" in col: new_cols.append("Kelembapan (%)")
                elif "Radiasi Matahari" in col: new_cols.append("Radiasi Matahari (W/m2)")
                elif "Kecepatan Angin Minimum" in col: new_cols.append("Kecapatan Angin Minimum (m/s)")
                elif "Kecepatan Angin Maksimum" in col: new_cols.append("Kecapatan Angin Maksimum (m/s)")
                elif "Kecepatan Angin" in col: new_cols.append("Kecapatan Angin (m/s)")
                elif "Tekanan Udara" in col: new_cols.append("Tekanan Udara (hPa)")
                else: new_cols.append(col)
            elif is_awq:
                if "Pasang Surut" in col: new_cols.append("Pasang Surut (cm)")
                elif "Suhu Air" in col: new_cols.append("Suhu Air (C)")
                elif "pH" in col: new_cols.append("pH")
                elif "DO" in col: new_cols.append("DO (mg/L)")
                elif "BOD5" in col: new_cols.append("BOD5 (mg/L)")
                elif "COD" in col: new_cols.append("COD (mg/L)")
                elif "Salinitas" in col: new_cols.append("Salinitas (ppt)")
                elif "TDS" in col: new_cols.append("TDS (ppm)")
                elif "EC" in col: new_cols.append("EC (µS/cm)")
                else: new_cols.append(col)
                
        df.columns = new_cols
        
        # Target columns
        if is_aws:
            target_cols = [
                'Time', 'Curah Hujan (mm/jam)', 'Suhu Udara (C)', 'Kelembapan (%)',
                'Radiasi Matahari (W/m2)', 'Suhu Titik Embun (C)',
                'Tekanan Udara (hPa)', 'Kecapatan Angin (m/s)', 
                'Suhu Udara Minimum (C)', 'Suhu Udara Maksimum (C)',
                'Kelembapan Minimum (%)', 'Kelembapan Maksimum (%)',
                'Kecapatan Angin Minimum (m/s)', 'Kecapatan Angin Maksimum (m/s)'
            ]
        else:
            target_cols = [
                'Time', 'Pasang Surut (cm)', 'Suhu Air (C)', 'pH', 'DO (mg/L)', 'BOD5 (mg/L)', 
                'COD (mg/L)', 'Salinitas (ppt)', 'TDS (ppm)', 'EC (µS/cm)', 'Turbidity (NTU)'
            ]
            
        # Ensure all target columns exist (fill missing columns with NaN)
        for col in target_cols:
            if col not in df.columns:
                df[col] = float('nan')
            
                
        # Filter only target columns
        df = df[target_cols].copy()

        # Replace -9999 to be NaN value
        df = df.replace(-9999, np.nan)
        
        # Convert Time to datetime
        df['Time'] = pd.to_datetime(df['Time'], errors='coerce')
        df = df.dropna(subset=['Time']) # Drop rows where time is invalid
        
        # Remove duplicate times
        df = df.drop_duplicates(subset=['Time'], keep='last')
        
        # Sort by time
        df = df.sort_values(by='Time')
        
        # Set time as index for interpolation
        df.set_index('Time', inplace=True)
        
        # Convert all columns to numeric for interpolation
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
        # Replace -9999 into NaN 
        df = df.replace([-9999, -9999.0], float('nan'))

        # Mask live sensor saturation / zero-rail flatlines before time interpolation & forecast imputation
        if is_awq:
            if 'DO (mg/L)' in df.columns:
                df.loc[(df['DO (mg/L)'] >= 19.5) | (df['DO (mg/L)'] <= 0.05), 'DO (mg/L)'] = np.nan
            if 'BOD5 (mg/L)' in df.columns:
                df.loc[df['BOD5 (mg/L)'] <= 0.05, 'BOD5 (mg/L)'] = np.nan
            if 'COD (mg/L)' in df.columns:
                df.loc[df['COD (mg/L)'] <= 0.05, 'COD (mg/L)'] = np.nan
        
        # Delete recent rows if they are dominated by empty values (NaN)
        if not df.empty and df.iloc[-1].isna().sum() > len(df.columns) / 2:
            df = df.iloc[:-1]
            
        # Interpolate empty data (if column is all NaN, it will remain NaN, fulfilling "biarkan saja kosong dan jangan update")
        df = df.interpolate(method='time', limit_direction='both')
        
        # Reset index
        df = df.reset_index()

        # Filter ke data terbaru 25 jam terakhir
        if not df.empty:
            max_time = df['Time'].max()
            cutoff_time = max_time - pd.Timedelta(hours=25)
            df = df[df['Time'] >= cutoff_time]
        
        # Save to ready folder
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, f"{station_name}.csv")
        df.to_csv(out_path, index=False)
        print(f"Processed and saved {station_name} to {out_path} ({len(df)} rows)")

    def prepare_all_data(self):
        """
        Scan input directory for station CSV files, identify the latest file for each station,
        and execute file processing routines.

        Scans `self.folder_input` for all CSV files, groups files by station prefix (e.g. 'AWS1', 'AWQ1'),
        selects the most recently modified file for each station, and delegates to `process_file`.

        Returns:
            None: Processed CSV files are generated in `self.folder_output`.
        """
        if not os.path.exists(self.folder_input):
            print(f"Directory {self.folder_input} does not exist.")
            return
            
        # Find all CSV files in raw dir
        csv_files = glob.glob(os.path.join(self.folder_input, "*.csv"))
        
        # Group by station name
        station_files = {}
        for f in csv_files:
            basename = os.path.basename(f)
            station = basename.split('_')[0]
            if station not in station_files:
                station_files[station] = []
            station_files[station].append(f)
            
        for station, files in station_files.items():
            # Sort files to get the latest one by modification time
            files.sort(key=os.path.getmtime, reverse=True)
            latest_file = files[0]
            self.process_file(latest_file, self.folder_output)


