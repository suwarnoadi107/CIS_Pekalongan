import os
import sys
import time
import datetime
import argparse
import matplotlib
matplotlib.use("Agg")

# Dynamic path resolution so submodules can be imported properly
FILE_DIR = os.path.dirname(os.path.abspath(__file__))
PREPROCESS_DIR = os.path.join(FILE_DIR, '_2_DATA_PREPROCESS')
TRAIN_DIR = os.path.join(FILE_DIR, '_3_MODEL_TRAIN')

if PREPROCESS_DIR not in sys.path:
    sys.path.append(PREPROCESS_DIR)
if TRAIN_DIR not in sys.path:
    sys.path.append(TRAIN_DIR)

from config import clean_dataset, srgi_variables, awq1_variables, awq2_variables, awq3_variables, weather_cols
from data_preprocessing import DataPreprocessing
from base_model_selection import ModelSelector
from best_model_training import ModelFullTrain

def cleanup_old_files(folder_path, hours_old=6):
    """
    Delete files within a directory older than a specified threshold in hours.

    Scans the specified target directory for `.csv` files and compares their last modification time (`mtime`)
    against the current system time. Any file exceeding `hours_old` is removed from disk.

    Args:
        folder_path (str): Absolute or relative path to the target directory containing CSV files.
        hours_old (int, optional): Age threshold window in hours. Files modified prior to this limit
            are deleted. Defaults to 6.

    Returns:
        None: Deletes matching files directly from disk.

    Raises:
        OSError: Logged when file removal encounters permission or file system errors.
    """
    if not os.path.exists(folder_path):
        return
        
    print(f"\n--- Membersihkan file yang lebih dari {hours_old} jam di {folder_path} ---")
    current_time = time.time()
    deleted_count = 0
    
    for filename in os.listdir(folder_path):
        if filename.endswith(".csv"):
            filepath = os.path.join(folder_path, filename)
            # Cek waktu modifikasi file
            file_mtime = os.path.getmtime(filepath)
            
            # Jika selisih waktu saat ini dan waktu file lebih besar dari (hours_old * 3600 detik)
            if (current_time - file_mtime) > (hours_old * 3600):
                try:
                    os.remove(filepath)
                    print(f"Dihapus (Lebih dari {hours_old} jam): {filename}")
                    deleted_count += 1
                except Exception as e:
                    print(f"Gagal menghapus {filename}: {e}")
                    
    if deleted_count == 0:
        print("Tidak ada file lama yang dihapus.")

def forecast_development(awq_station, aws_station, variable, folder_input, weather_features=weather_cols):
    try: 
        print(f"[{awq_station} | {aws_station}] Starting to preprocess {variable} daily data...")
        data_preprocessing = DataPreprocessing(awq_station=awq_station, aws_station=aws_station, folder_input_file=folder_input)
        raw = data_preprocessing.load_data(variable=variable)
        data, features = data_preprocessing.preprocess(awqs=raw, weather_cols=weather_features)

        BaseSelector = ModelSelector(df_data=data, awq_station=awq_station, features=features, weather_features=weather_features, variable=variable)
        BaseSelector.run_model_selection()

        ModelTraining = ModelFullTrain(df_data=data, awq_station=awq_station, variable=variable)
        ModelTraining.train_model()
        ModelTraining.plot_single_24h_forecast()

    except Exception as e:
        print(f"Error occurred during daily forecast execution for {awq_station} - {variable}: {e}")

# Backward compatibility alias
nowcast_development = forecast_development

def main():
    parser = argparse.ArgumentParser(description="AWQM Daily Forecast Pipeline Execution")
    parser.add_argument("awq_station", nargs="?", default=None, help="AWQ Station Name (e.g. AWQ1)")
    parser.add_argument("aws_station", nargs="?", default=None, help="AWS Station Name (e.g. AWS2)")
    parser.add_argument("variable", nargs="?", default=None, help="Target Variable Name (e.g. 'Suhu Air (C)')")
    parser.add_argument("--awq", dest="flag_awq", default=None, help="AWQ Station Name")
    parser.add_argument("--aws", dest="flag_aws", default=None, help="AWS Station Name")
    parser.add_argument("--var", "--variable", dest="flag_var", default=None, help="Target Variable Name")

    args = parser.parse_args()

    awq_arg = args.flag_awq or args.awq_station
    aws_arg = args.flag_aws or args.aws_station
    var_arg = args.flag_var or args.variable

    if awq_arg and aws_arg and var_arg:
        print(f"Executing single daily forecast development for {awq_arg} - {aws_arg} on variable '{var_arg}'...")
        forecast_development(awq_station=awq_arg, aws_station=aws_arg, variable=var_arg, folder_input=clean_dataset)
    elif awq_arg:
        aws_st = aws_arg or ("AWS1" if awq_arg == "AWQ3" else "AWS2")
        vars_target = awq1_variables if awq_arg == "AWQ1" else (awq2_variables if awq_arg == "AWQ2" else awq3_variables)
        print(f"Executing daily forecast development for station {awq_arg} ({len(vars_target)} variables)...")
        for var in vars_target:
            forecast_development(awq_station=awq_arg, aws_station=aws_st, variable=var, folder_input=clean_dataset)
    else:
        try:        
            print("Starting to preprocess and predict each variable data...")
            for var in awq1_variables:
                awq_station = 'AWQ1'; aws_station = 'AWS2'
                nowcast_development(awq_station=awq_station, aws_station=aws_station, variable=var, folder_input=clean_dataset)

            for var in awq2_variables:
                awq_station = 'AWQ2'; aws_station = 'AWS2'
                nowcast_development(awq_station=awq_station, aws_station=aws_station, variable=var, folder_input=clean_dataset)

            for var in awq3_variables:
                awq_station = 'AWQ3'; aws_station = 'AWS1'
                nowcast_development(awq_station=awq_station, aws_station=aws_station, variable=var, folder_input=clean_dataset)
        
        except Exception as e:
            print(f"Error occurred in main pipeline execution: {e}")

if __name__ == "__main__":
    main()


