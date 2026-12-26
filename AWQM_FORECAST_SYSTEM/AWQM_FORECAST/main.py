"""
main.py
-------
Main execution script for AWQM_FORECAST operational subsystem.
Coordinates 10-day water quality forecasting across AWQ stations and parameters.
"""

import os
import sys
import argparse
from datetime import datetime
from pathlib import Path

FILE_DIR = Path(__file__).resolve().parent
os.chdir(str(FILE_DIR))
if str(FILE_DIR) not in sys.path:
    sys.path.insert(0, str(FILE_DIR))

from config import (
    STATION_PAIRS,
    awq1_variables,
    awq2_variables,
    awq3_variables,
    forecast_output,
    root_forecast_output
)
from data_preparation import DataPreparation
from data_preprocessing import OperationalPreprocessing
from forecast import DoForecast
from error_handler import handle_pipeline_error
from ews_strategic_engine import StrategicEWSEngine


def run_forecast_for_station(
    awq_station: str,
    target_variable: str = None,
    enable_bias_correction: bool = True
):
    """
    Menjalankan proses peramalan 10 hari untuk satu stasiun.
    """
    prep = DataPreparation()
    df_merged = prep.prepare_merged_dataset(awq_station)

    # Tentukan daftar variabel
    if awq_station == "AWQ1":
        var_list = awq1_variables
    elif awq_station == "AWQ2":
        var_list = awq2_variables
    else:
        var_list = awq3_variables

    if target_variable:
        safe_v = target_variable.replace("/", "-")
        var_list = [v for v in var_list if v.lower() == target_variable.lower() or v.replace("/", "-").lower() == safe_v.lower()]

    station_forecasts = {}

    for var in var_list:
        print(f"  [*] Running 10-day forecast: {awq_station} - {var}...")
        try:
            op_prep = OperationalPreprocessing(awq_station=awq_station, variable=var)
            df_feat = op_prep.preprocess(df_merged)

            forecaster = DoForecast(
                awq_station=awq_station,
                variable=var,
                df_processed=df_feat,
                enable_bias_correction=enable_bias_correction
            )
            df_fore = forecaster.execute_forecast_10_days()
            station_forecasts[var] = (forecaster, df_fore)
        except Exception as e:
            handle_pipeline_error(e, f"Forecast {var}", awq_station, var)

    # Cross-variable physical/chemical consistency enforcement:
    # 1. BOD5 <= 0.40 * COD
    if "COD (mg/L)" in station_forecasts and "BOD5 (mg/L)" in station_forecasts:
        fc_cod, df_cod = station_forecasts["COD (mg/L)"]
        fc_bod, df_bod = station_forecasts["BOD5 (mg/L)"]

        min_len = min(len(df_bod), len(df_cod))
        for idx in range(min_len):
            val_cod = df_cod.iloc[idx]["Predicted_Value"]
            val_bod = df_bod.iloc[idx]["Predicted_Value"]
            max_bod = round(0.40 * val_cod, 3)
            if val_bod > max_bod:
                df_bod.iloc[idx, df_bod.columns.get_loc("Predicted_Value")] = max_bod

    # 2. TDS <= 1000.0 ppm
    if "TDS (ppm)" in station_forecasts:
        fc_tds, df_tds = station_forecasts["TDS (ppm)"]
        df_tds["Predicted_Value"] = df_tds["Predicted_Value"].clip(upper=1000.0)

    # Simpan seluruh output
    for var, (forecaster, df_fore) in station_forecasts.items():
        forecaster.save_forecast(df_fore)

    print(f"  [✓] Stasiun {awq_station} selesai ({len(station_forecasts)} variabel terproyeksi 10 hari).")


def main():
    parser = argparse.ArgumentParser(description="AWQM Operational 10-Day Daily Forecasting Engine")
    parser.add_argument("--station", dest="station", default=None, help="Specific station (AWQ1, AWQ2, AWQ3)")
    parser.add_argument("--var", "--variable", dest="variable", default=None, help="Specific target variable")
    parser.add_argument("--disable-bias-corr", dest="disable_bias_corr", action="store_true", help="Disable bias correction")

    args = parser.parse_args()

    print("=" * 80)
    print("🚀 AWQM_FORECAST - OPERATIONAL 10-DAY DAILY FORECASTING SYSTEM")
    print(f"[*] Waktu Eksekusi   : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"[*] Stasiun Target   : {args.station if args.station else 'Semua Stasiun (AWQ1, AWQ2, AWQ3)'}")
    print(f"[*] Variabel Target  : {args.variable if args.variable else 'Semua Variabel Kualitas Air'}")
    print("=" * 80)

    stations = [args.station] if args.station else ["AWQ1", "AWQ2", "AWQ3"]

    for stn in stations:
        run_forecast_for_station(
            awq_station=stn,
            target_variable=args.variable,
            enable_bias_correction=not args.disable_bias_corr
        )

    if not args.station and not args.variable:
        try:
            print("\n  [*] Mengevaluasi 10-Day Multi-Sector Strategic EWS & Logistics Planner...")
            ews_engine = StrategicEWSEngine()
            ews_engine.evaluate_10day_scenarios()
        except Exception as e:
            print(f"  [!] Peringatan saat menjalankan Strategic EWS Engine: {e}")

    print("\n[✓] Seluruh ramalan 10 hari operasional berhasil diproyeksikan dan diekspor.")


if __name__ == "__main__":
    main()
