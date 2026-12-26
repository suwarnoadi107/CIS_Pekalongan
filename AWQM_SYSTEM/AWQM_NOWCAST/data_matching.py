"""
Data matching and imputation module for AWQM observations.

This module provides the `AWQ_Imputation` class to fill missing observation data in target
water quality station records using prior forecast predictions saved in the forecast directory.
"""

import os
import pandas as pd
from config import observation_raw_2, observation_raw_3, imputation_cache_dir as forecast_output

class AWQ_Imputation():
    """
    Handles missing data imputation for AWQ stations using historical model forecast outputs.

    This class loads raw AWQ observation records and searches past forecast prediction outputs saved
    in the forecast directory for matching timestamps. Missing NaN values in observation columns are
    iteratively filled using the corresponding historical forecast predictions.

    Attributes:
        folder_file (str): Directory containing raw observation files to be imputed.
        folder_output (str): Directory where imputed observation CSV files are saved.
        folder_forecast (str): Directory containing model forecast files.
        awq_station (str): Name of the target AWQ station (e.g., 'AWQ1').
        variable (str): Target water quality parameter to impute (e.g., 'DO (mg/L)').
        var_awq_forecast_path (str): Path to forecast directory for the target station and variable.
        data_forecast (list of str): Sorted list of available forecast CSV files (newest first).
        raw (pd.DataFrame, optional): Loaded raw observation DataFrame.
        product_df (pd.DataFrame, optional): Loaded forecast prediction DataFrame.
    """
    def __init__(self, 
        folder_file = observation_raw_2, awq_station = None, folder_output = observation_raw_3,
        folder_forecast = forecast_output, variable = None
        ):
        """
        Initialize the AWQ_Imputation handler.

        Constructs directory paths for station observations and forecasts, and discovers existing
        forecast CSV files available for the specified target station and variable.

        Args:
            folder_file (str, optional): Path to raw observation files directory. Defaults to observation_raw_2.
            awq_station (str, optional): Target AWQ station identifier (e.g., 'AWQ1').
            folder_output (str, optional): Output directory for imputed data. Defaults to observation_raw_3.
            folder_forecast (str, optional): Forecast output directory. Defaults to forecast_output.
            variable (str, optional): Water quality variable name to perform imputation on (e.g., 'pH').
        """

        self.folder_file = folder_file
        self.folder_output = folder_output
        self.folder_forecast = folder_forecast
        self.awq_station = awq_station
        self.variable = variable

        os.makedirs(self.folder_output, exist_ok=True)

        self.var_awq_forecast_path = f"{self.folder_forecast}/{self.awq_station}/{self.variable.replace('/', '-')}"
        if os.path.exists(self.var_awq_forecast_path):
            self.data_forecast = sorted([
                f for f in os.listdir(self.var_awq_forecast_path) if f.endswith('.csv')
            ], reverse=True)
        else:
            self.data_forecast = []

    def load_data_raw(self):
        """
        Load raw observation CSV data for the current station and sort by time descending.

        Reads the raw CSV file corresponding to `self.awq_station` from `self.folder_file`, parses the 'Time'
        column to datetime, and sorts records in reverse chronological order.

        Returns:
            pd.DataFrame: Sorted DataFrame of raw station observations with parsed datetime 'Time' column.

        Raises:
            FileNotFoundError: If the raw observation CSV file for `self.awq_station` does not exist.
        """
        self.raw = pd.read_csv(f"{self.folder_file}/{self.awq_station}.csv")
        self.raw['Time'] = pd.to_datetime(self.raw['Time'])
        self.raw = self.raw.sort_values('Time', ascending=False)
        return self.raw
    
    def load_data_imputation(self, file_name=None):
        """
        Load forecast prediction CSV file for imputation.

        Reads a specific forecast CSV file from `self.var_awq_forecast_path`, parses the 'Waktu' column to
        datetime, and sorts records in reverse chronological order.

        Args:
            file_name (str, optional): Name of the forecast CSV file to load.

        Returns:
            pd.DataFrame: DataFrame containing forecast outputs sorted by time descending.

        Raises:
            FileNotFoundError: If `file_name` does not exist in the forecast directory.
        """
        self.product_df = pd.read_csv(f"{self.var_awq_forecast_path}/{file_name}")
        self.product_df['Waktu'] = pd.to_datetime(self.product_df['Waktu'])
        self.product_df = self.product_df.sort_values('Waktu', ascending=False)
        return self.product_df

    def data_imputation(self):
        """
        Execute imputation by populating NaN values in raw observations using available forecast outputs.

        Loads raw observation data, checks for missing values in `self.variable`, and iterates through available
        forecast CSV files in reverse chronological order. Matches rows on timestamp and fills NaNs using
        predicted forecast values. The resulting imputed DataFrame is written to `self.folder_output`.

        Returns:
            None: Writes output CSV to `self.folder_output` directory with filename `{awq_station}.csv`.

        Raises:
            KeyError: If `self.variable` is missing from raw data columns.
        """
        self.load_data_raw()

        if self.variable not in self.raw.columns:
            raise KeyError(f"Variabel '{self.variable}' tidak ditemukan di dalam kolom data raw.")

        for file in self.data_forecast:
            if not self.raw[self.variable].isna().any():
                break

            last_forecast_df = self.load_data_imputation(file_name=file)
            target_col = self.variable if self.variable in last_forecast_df.columns else last_forecast_df.columns[-1]

            raw_indexed = self.raw.set_index('Time')
            forecast_indexed = last_forecast_df.set_index('Waktu')

            raw_indexed[self.variable] = raw_indexed[self.variable].fillna(forecast_indexed[target_col])

            self.raw = raw_indexed.reset_index()

        return self.raw.to_csv(f"{self.folder_output}/{self.awq_station}.csv", index=False, mode='w')

            
            
