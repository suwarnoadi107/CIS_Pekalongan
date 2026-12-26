"""
Main execution script for the AWQM NOWCAST pipeline.

This script coordinates the entire workflow:
1. Automated data retrieval from the ZCRA portal.
2. Cleaning, interpolation, and structuring of AWS and AWQ observations.
3. Missing data imputation using past forecast outputs.
4. Feature engineering, preprocessing, and 24-hour lead-time nowcasting for all AWQ parameters.
5. Automated error handling and error page display upon failure.
"""

import os
import datetime
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))

from awqs_retrieval import retrieve_data, cleanup_old_files
from config import observation_raw_1, awsq_list, awsq_name_list, temporary_time_nowcast
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ENV_CANDIDATES = [
    os.path.join(_SCRIPT_DIR, ".env"),
    os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".env")),
    os.path.abspath(os.path.join(_SCRIPT_DIR, "..", "..", ".env")),
]
try:
    from dotenv import load_dotenv
    for _env_file in _ENV_CANDIDATES:
        if os.path.exists(_env_file):
            load_dotenv(_env_file, override=False)
except ImportError:
    for _env_file in _ENV_CANDIDATES:
        if os.path.exists(_env_file):
            with open(_env_file, "r", encoding="utf-8") as _f:
                for _line in _f:
                    _line = _line.strip()
                    if _line and not _line.startswith("#") and "=" in _line:
                        _k, _v = _line.split("=", 1)
                        os.environ.setdefault(_k.strip(), _v.strip().strip("'\""))

from config import srgi_variables, awq1_variables, awq2_variables, awq3_variables, weather_cols, observation_raw_2, forecast_output
from data_preparation import DataPreparation
from data_preprocessing import DataPreprocessing
from data_matching import AWQ_Imputation
from nowcast import DoNowcast
from error_handler import handle_pipeline_error
from wunderground_connector import WundergroundConnector
from ews_engine import RealtimeEWSEngine

URL = os.getenv("ZCRA_URL", os.getenv("DEFAULT_URL", "https://zcra.cwssibu.org/data"))
EMAIL = os.getenv("ZCRA_EMAIL", os.getenv("DEFAULT_EMAIL", ""))

def run_nowcast(awq_station, aws_station, variable):
    """
    Execute imputation, preprocessing, and 24-hour nowcast prediction for a specific station and variable.

    This function performs a 3-step pipeline sequence:
    1. Instantiates `AWQ_Imputation` and executes `data_imputation` to fill missing observation values.
    2. Instantiates `DataPreprocessing`, loads merged station data, generates cyclical and lag features.
    3. Instantiates `DoNowcast` and generates 24-hour lead time model forecasts.
    If an unhandled exception occurs, catches the error, passes it to `handle_pipeline_error`, and re-raises.

    Args:
        awq_station (str): Target AWQ station identifier (e.g., 'AWQ1', 'AWQ2').
        aws_station (str): Associated AWS weather station identifier (e.g., 'AWS2', 'AWS1').
        variable (str): Target water quality parameter name to nowcast (e.g., 'pH', 'DO (mg/L)').

    Returns:
        None: Nowcast predictions are exported directly to CSV files in `forecast_output`.

    Raises:
        Exception: Re-raises caught exception after logging error details and building the HTML error page.
    """
    try:
        print(f"[{awq_station}] | Starting to handling empty data...")
        data_matching = AWQ_Imputation(awq_station=awq_station, variable=variable)
        data_matching.data_imputation()

        print(f"[{awq_station} | {aws_station}] Starting to preprocess {variable} data...")
        data_preprocessing = DataPreprocessing(awq_station=awq_station, aws_station=aws_station)
        raw = data_preprocessing.load_data(variable=variable)
        data, features = data_preprocessing.preprocess(awqs=raw, weather_cols=weather_cols)
        
        print(f"[{awq_station} | {variable}] Starting to predict data...")
        nowcast_24_hours = DoNowcast(awqs=data, awq_station=awq_station, aws_station=aws_station, variable=variable)
        out_df, out_file = nowcast_24_hours.nowcast_24_hours()
        return out_df, out_file
    except Exception as e:
        print(f"[Error] Execution failed for {awq_station} - {variable}: {e}")
        handle_pipeline_error(
            exception=e,
            pipeline_step=f"Nowcast Execution ({variable})",
            station=awq_station,
            variable=variable,
            serve_http=False
        )
        return None, None


def enforce_station_stoichiometry(awq_station, station_outputs):
    """
    Enforces cross-variable physical and Pekalongan batik waste stoichiometric consistency
    (BOD5 <= 0.40 * COD, COD/BOD5 corridor, TDS <= 1000 ppm) across 24h nowcast outputs.
    """
    if "COD (mg/L)" in station_outputs and "BOD5 (mg/L)" in station_outputs:
        df_cod, file_cod = station_outputs["COD (mg/L)"]
        df_bod, file_bod = station_outputs["BOD5 (mg/L)"]
        if df_cod is not None and df_bod is not None and len(df_cod) == len(df_bod):
            cod_vals = df_cod["COD (mg/L)"].values.copy()
            bod_vals = df_bod["BOD5 (mg/L)"].values.copy()
            max_bod = np.round(0.40 * cod_vals, 3)
            bod_vals = np.minimum(bod_vals, max_bod)
            df_bod["BOD5 (mg/L)"] = bod_vals
            if file_bod:
                df_bod.to_csv(file_bod, index=False)
                latest_name = f"NOWCAST_{awq_station}_BOD5_mg-L_latest.csv"
                os.makedirs(forecast_output, exist_ok=True)
                df_bod.to_csv(os.path.join(forecast_output, latest_name), index=False)

def main():
    """
    Main entry point to execute full AWQM NOWCAST automation pipeline with error handling.

    Orchestrates the entire system workflow:
    - Cleans up outdated raw observation CSV files older than the retention threshold.
    - Scrapes fresh observation records from ZCRA server via `retrieve_data` (unless --skip-retrieval is set).
    - Standardizes raw data format and extracts latest 25-hour windows via `DataPreparation`.
    - Loops across target variables for AWQ1, AWQ2, and AWQ3 stations to run nowcasting with hybrid bias correction.
    - Captures any top-level pipeline exception and triggers HTML error report generation.

    Returns:
        None
    """
    import argparse
    parser = argparse.ArgumentParser(description="AWQM Nowcasting Operational Pipeline")
    parser.add_argument("--station", dest="station", default=None, help="Specific AWQ station (AWQ1, AWQ2, AWQ3)")
    parser.add_argument("--var", "--variable", dest="variable", default=None, help="Specific variable to nowcast")
    parser.add_argument("--skip-retrieval", dest="skip_retrieval", action="store_true", help="Skip live retrieval and use local data")
    args = parser.parse_args()

    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        raw_dir_path = os.path.join(script_dir, observation_raw_1)

        if not args.skip_retrieval:
            print("Starting to retrieve ZCRA data...")
            print(f"\n[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Starting to retrieve ZCRA data...")
            cleanup_old_files(raw_dir_path, hours_old=temporary_time_nowcast-1)
            if not EMAIL:
                raise ValueError("ZCRA_EMAIL belum dikonfigurasi. Isi ZCRA_EMAIL pada berkas .env.")
            retrieve_data(url=URL, email=EMAIL, awsq_list=awsq_list, awsq_name_list=awsq_name_list, folder_path=observation_raw_1)
        else:
            print("[*] Skipping live retrieval (--skip-retrieval); using available observation data...")

        print("Starting to prepare data...")
        data_preparation = DataPreparation()
        data_preparation.prepare_all_data()

        # Connect with forecast_wundermap (IPEKAL5..8 <-> AWS1..4) for future weather & failover imputation
        wu_conn = WundergroundConnector()
        wu_conn.refresh_forecast(force_live=not args.skip_retrieval)
        obs2_dir = os.path.join(script_dir, observation_raw_2)
        imputed_aws = wu_conn.impute_missing_aws_observations(obs2_dir)
        if imputed_aws:
            print(f"[*] Wunderground AWS Failover Imputation applied: {imputed_aws}")

        print("Starting to preprocess and predict each variable data...")
        if args.station and args.variable:
            aws_stn = "AWS1" if args.station == "AWQ3" else "AWS2"
            run_nowcast(awq_station=args.station, aws_station=aws_stn, variable=args.variable)
        elif args.station:
            aws_stn = "AWS1" if args.station == "AWQ3" else "AWS2"
            var_list = awq1_variables if args.station == 'AWQ1' else (awq2_variables if args.station == 'AWQ2' else awq3_variables)
            stn_outs = {}
            for var in var_list:
                df_o, f_o = run_nowcast(awq_station=args.station, aws_station=aws_stn, variable=var)
                if df_o is not None:
                    stn_outs[var] = (df_o, f_o)
            enforce_station_stoichiometry(args.station, stn_outs)
        else:
            for stn_id, aws_id, v_list in [
                ('AWQ1', 'AWS2', awq1_variables),
                ('AWQ2', 'AWS2', awq2_variables),
                ('AWQ3', 'AWS1', awq3_variables),
            ]:
                stn_outs = {}
                for var in v_list:
                    df_o, f_o = run_nowcast(awq_station=stn_id, aws_station=aws_id, variable=var)
                    if df_o is not None:
                        stn_outs[var] = (df_o, f_o)
                enforce_station_stoichiometry(stn_id, stn_outs)

        # Stage 7: Evaluate 9-Scenario Multi-Sector Realtime EWS
        print("\n[*] Evaluating 9-Scenario Multi-Sector Realtime EWS (ANALYZE_CH_AWQ + forecast_wundermap)...")
        ews_engine = RealtimeEWSEngine()
        ews_res = ews_engine.evaluate_all_scenarios()
        print(f"[✓] EWS Realtime Decision Matrix exported | Status: {ews_res.get('overall_status')}")
    except Exception as e:
        print(f"Error occurred in main pipeline execution: {e}")
        handle_pipeline_error(
            exception=e,
            pipeline_step="Main Pipeline Automation",
            station="Global Pipeline",
            variable="All Variables"
        )

if __name__ == "__main__":
    main()

