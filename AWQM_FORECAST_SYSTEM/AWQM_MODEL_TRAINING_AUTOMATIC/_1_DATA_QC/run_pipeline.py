#!/usr/bin/env python3
"""
CLI runner for AWS & AWQ Environmental Data Preprocessing Pipeline.
Executes automated cleaning on input directory and prints data quality summary.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import EnvironmentalDataPipeline


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(script_dir, "DATASET")
    output_dir = os.path.join(script_dir, "CLEAN_DATASET")

    print("==================================================================")
    print("      AUTOMATED AWS & AWQ DATA PREPROCESSING PIPELINE             ")
    print("==================================================================")
    print(f"Input Directory : {input_dir}")
    print(f"Output Directory: {output_dir}\n")

    pipeline = EnvironmentalDataPipeline(output_dir=output_dir)
    reports = pipeline.process_folder(input_dir)

    print("\n==================================================================")
    print("                     DATA QUALITY AUDIT SUMMARY                   ")
    print("==================================================================")

    for fname, rep in reports.items():
        print(f"\nFILE: {fname} [{rep['dataset_type']}]")
        print(f"  • Total Raw Rows       : {rep['raw_rows']}")
        print(f"  • Daily Grid Rows      : {rep['grid_rows']}")
        
        # Physical Bounds
        phys = rep.get("physical_bound_anomalies", {})
        if phys:
            print(f"  • Out-of-Bounds Found : {phys}")
        else:
            print(f"  • Out-of-Bounds Found : None")

        # Logical Rules
        logi = rep.get("logical_rule_anomalies", {})
        if logi:
            print(f"  • Logical Violations   : {logi}")
        else:
            print(f"  • Logical Violations   : None")

        # Flatlines
        flat = rep.get("flatline_anomalies", {})
        if flat:
            print(f"  • Stuck Sensors        : {flat}")
        else:
            print(f"  • Stuck Sensors        : None")

        # Step Jumps
        jumps = rep.get("step_jump_anomalies", {})
        if jumps:
            print(f"  • Step Jumps / Spikes  : {jumps}")
        else:
            print(f"  • Step Jumps / Spikes  : None")

        # Hampel Spikes
        hampel = rep.get("hampel_spike_anomalies", {})
        if hampel:
            print(f"  • Statistical Spikes   : {hampel}")

        # Imputation
        imp = rep.get("imputation_stats", {})
        if imp:
            imputed_summary = {k: v["imputed"] for k, v in imp.items() if v["imputed"] > 0}
            remaining_summary = {k: v["remaining_nans"] for k, v in imp.items() if v["remaining_nans"] > 0}
            print(f"  • Values Imputed       : {imputed_summary}")
            if remaining_summary:
                print(f"  • Remaining Unfilled NaNs: {remaining_summary}")

    print("\nProcessing complete! All clean datasets saved in CLEAN_DATASET/")
    try:
        from sync_daily_clean_datasets import sync_all
        sync_all()
    except Exception as e_sync:
        print(f"[Warning] sync_daily_clean_datasets: {e_sync}")


if __name__ == "__main__":
    main()
