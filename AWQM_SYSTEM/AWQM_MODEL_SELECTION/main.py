import os
import sys
import argparse

# Ensure current directory is in sys.path
FILE_DIR = os.path.dirname(os.path.abspath(__file__))
if FILE_DIR not in sys.path:
    sys.path.append(FILE_DIR)

from best_model_selection import BestModelSelection

def main():
    parser = argparse.ArgumentParser(description="AWQM Best Model Selection Runner")
    parser.add_argument("station", nargs="?", default=None, help="Station Name (e.g. AWQ1, AWQ2, AWQ3, SRGI)")
    parser.add_argument("variable", nargs="?", default=None, help="Target Variable Name (e.g. 'Suhu Air (C)', 'pH', 'DO (mg/L)')")
    parser.add_argument("--station", dest="flag_station", default=None, help="Station Name")
    parser.add_argument("--var", "--variable", dest="flag_var", default=None, help="Target Variable Name")

    args = parser.parse_args()

    station = args.flag_station or args.station
    variable = args.flag_var or args.variable

    print("============================================================")
    print("  STARTING BEST MODEL SELECTION (PRODUCTION PROMOTION)")
    if station:
        print(f"  Target Station: {station}")
    if variable:
        print(f"  Target Variable: {variable}")
    print("============================================================")

    selector = BestModelSelection()
    result = selector.execute(target_station=station, target_variable=variable)
    
    print("\nResult Status:", result.get("status"))
    if result.get("status") == "success":
        print(f"Candidate Folder: {result.get('candidate_dir')}")
        print(f"Production Folder: {result.get('destination_dir')}")
        print(f"Processed Variables ({len(result.get('processed_variables', []))}):")
        for item in result.get("processed_variables", []):
            print(f"  - {item}")
    else:
        print("Message:", result.get("message"))

if __name__ == "__main__":
    main()
