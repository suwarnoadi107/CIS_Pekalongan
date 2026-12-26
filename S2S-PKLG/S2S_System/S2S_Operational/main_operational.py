#!/usr/bin/env python3
"""
================================================================================
🚀 S2S_Operational: CENTRAL OPERATIONAL PIPELINE ORCHESTRATOR
================================================================================
Orkestrator terpusat untuk produksi harian prakiraan S2S Resolusi Tinggi (1 km):
- Menjalankan downscaling operasional untuk seluruh variabel (Output terpusat):
  1. Precip  -> CIS_Pekalongan/Output/Weather_S2S/Precip/
  2. Tavg    -> CIS_Pekalongan/Output/Weather_S2S/Tavg/
  3. Tmin    -> CIS_Pekalongan/Output/Weather_S2S/Tmin/
  4. Tmax    -> CIS_Pekalongan/Output/Weather_S2S/Tmax/
  5. D2M     -> CIS_Pekalongan/Output/Weather_S2S/D2M/
  6. RH      -> CIS_Pekalongan/Output/Weather_S2S/RH/
  7. SSRD    -> CIS_Pekalongan/Output/Weather_S2S/SSRD/
  8. Wind    -> CIS_Pekalongan/Output/Weather_S2S/Wind/
- Setiap variabel menghasilkan 2 Master Zarr (<var>_operational.zarr & <var>_master_compiled.zarr) + CSV stasiun.
================================================================================
"""

import os
import sys
import time
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

CURRENT_DIR = Path(__file__).resolve().parent
PREDICT_DIR = CURRENT_DIR / "Predict"
for _p in [str(CURRENT_DIR), str(PREDICT_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config_operational import (
    OUTPUT_DIR,
    OUTPUT_PRECIP,
    OUTPUT_TAVG,
    OUTPUT_TMIN,
    OUTPUT_TMAX,
    OUTPUT_D2M,
    OUTPUT_RH,
    OUTPUT_SSRD,
    OUTPUT_WIND,
    LOGS_DIR,
    DEFAULT_GCMS,
)

from ops_precip import run_ops_precip
from ops_tavg import run_ops_tavg
from ops_tmin import run_ops_tmin
from ops_tmax import run_ops_tmax
from ops_d2m import run_ops_d2m
from ops_rh import run_ops_rh
from ops_ssrd import run_ops_ssrd
from ops_wind import run_ops_wind

VARIABLE_RUNNERS = {
    "precip": ("Curah Hujan (Precipitation)", run_ops_precip, OUTPUT_PRECIP),
    "tavg":   ("Suhu Rata-rata (Tavg)",       run_ops_tavg,   OUTPUT_TAVG),
    "tmin":   ("Suhu Minimum (Tmin)",          run_ops_tmin,   OUTPUT_TMIN),
    "tmax":   ("Suhu Maksimum (Tmax)",         run_ops_tmax,   OUTPUT_TMAX),
    "d2m":    ("Titik Embun (Dew Point D2M)",  run_ops_d2m,    OUTPUT_D2M),
    "rh":     ("Kelembaban Relatif (RH)",      run_ops_rh,     OUTPUT_RH),
    "ssrd":   ("Radiasi Surya (SSRD)",         run_ops_ssrd,   OUTPUT_SSRD),
    "wind":   ("Angin 10m (Speed & Vector)",   run_ops_wind,   OUTPUT_WIND),
}


def run_full_operational_pipeline(
    target_date: str = None,
    variables: List[str] = None,
    gcms: List[str] = None
) -> Dict[str, Path]:
    start_time = time.time()
    
    date_dt = datetime.strptime(target_date.replace("-", "")[:8], "%Y%m%d") if target_date else datetime.now()
    date_str = date_dt.strftime("%Y-%m-%d")
    target_vars = [v.lower() for v in (variables or list(VARIABLE_RUNNERS.keys()))]
    target_gcms = gcms or DEFAULT_GCMS

    print("=" * 80)
    print("🚀 S2S_Operational: MEMULAI EKSEKUSI OPERASIONAL HARIAN (PEKALONGAN 1KM)")
    print("=" * 80)
    print(f"[*] Tanggal Prakiraan Target : {date_str}")
    print(f"[*] Model GCM S2S            : {', '.join(target_gcms)}")
    print(f"[*] Variabel Diproses ({len(target_vars)}) : {', '.join(target_vars)}")
    print(f"[*] Direktori Output Terpusat: {OUTPUT_DIR}")
    print("=" * 80)

    generated_outputs = {}

    # Eksekusi berurutan menjaga konsistensi fisik (Precip -> Tavg -> Tmin -> Tmax -> D2M -> RH -> SSRD -> Wind)
    execution_order = ["precip", "tavg", "tmin", "tmax", "d2m", "rh", "ssrd", "wind"]
    
    for var in execution_order:
        if var not in target_vars:
            continue

        desc, runner_func, out_dir = VARIABLE_RUNNERS[var]
        print(f"\n---> Memproses Variabel: {desc} ...")
        t0 = time.time()
        try:
            out_file = runner_func(target_date=date_dt, gcms=target_gcms, output_dir=out_dir)
            t_elapsed = time.time() - t0
            if out_file is not None and Path(out_file).exists():
                generated_outputs[var] = Path(out_file)
                print(f"     [✓] Sukses dalam {t_elapsed:.2f} detik -> {Path(out_file).relative_to(OUTPUT_DIR.parent)}")
            else:
                print(f"     [-] Dilewati: Model {var} belum selesai dilatih (menolak membuat data dummy).")
        except Exception as e:
            print(f"     [!] GAGAL memproses {var}: {e}")

    total_time = time.time() - start_time

    # Rekapitulasi Ringkasan Eksekusi
    from zarr_storage import get_station_csv_path, get_compiled_zarr_path
    print("\n" + "=" * 80)
    print("📋 REKAPITULASI HASIL PRODUK OPERASIONAL HRES PEKALONGAN 1KM")
    print("=" * 80)
    print(f"{'Variabel':10s} | {'Ukuran':10s} | Lokasi Penyimpanan Terpusat (Zarr & CSV)")
    print("-" * 80)
    for var, path in generated_outputs.items():
        if path.is_dir():
            total_bytes = 0
            for root_d, _, files_d in os.walk(path):
                for fn in files_d:
                    try:
                        total_bytes += os.path.getsize(os.path.join(root_d, fn))
                    except OSError:
                        pass
            size_kb = total_bytes / 1024
        else:
            size_kb = path.stat().st_size / 1024
        compiled_p = get_compiled_zarr_path(var)
        compiled_info = f" + {compiled_p.name}" if compiled_p.exists() else ""
        csv_p = get_station_csv_path(var)
        csv_info = f" + {csv_p.name}" if csv_p.exists() else ""
        rel_path = path.relative_to(OUTPUT_DIR.parent) if path.is_relative_to(OUTPUT_DIR.parent) else path
        print(f"{var:10s} | {size_kb:7.1f} KB | {rel_path}{compiled_info}{csv_info}")
    print("=" * 80)
    # Audit Governor Fisika Atmosfer
    if generated_outputs:
        print("\n[🛡️] Menjalankan Audit Konsistensi Fisika Atmosfer...")
        from physical_governor import AtmosphericPhysicalGovernor
        governor = AtmosphericPhysicalGovernor(target_date=date_str)
        audit_res = governor.audit_physical_consistency()
        status_txt = "LULUS (PASSED)" if audit_res["is_physically_sound"] else "PERINGATAN (WARNING)"
        print(f"[*] Status Audit Fisika: {status_txt} (Pelanggaran: {audit_res['violations_found']})")
        if not audit_res["is_physically_sound"]:
            governor.enforce_physical_governor()

        # Bangkitkan CSV agregasi Mingguan (W1-W5), Dasarian Kalender BMKG, & Ringkasan Lintas-Variabel
        try:
            from period_aggregation import export_all_variables_period_csvs
            agg_res = export_all_variables_period_csvs()
            print(
                f"[✓] Agregasi S2S Mingguan & Dasarian BMKG selesai: "
                f"{len(agg_res['variables'])} variabel + {len(agg_res['combined'])} file gabungan "
                f"(s2s_all_vars_weekly.csv, s2s_all_vars_dasarian.csv)"
            )
        except Exception as e:
            print(f"[!] Peringatan agregasi Mingguan/Dasarian: {e}")

    return generated_outputs


def main():
    parser = argparse.ArgumentParser(description="Central Operational Pipeline for S2S Pekalongan")
    parser.add_argument("--date", type=str, default=None, help="Forecast reference date (YYYY-MM-DD or YYYYMMDD)")
    parser.add_argument("--vars", nargs="+", default=None, help="List of variables (precip, tavg, tmin, tmax, d2m, rh, ssrd, wind) or 'all'")
    parser.add_argument("--gcms", nargs="+", default=["KMA", "JMA", "ECMWF"], help="List of S2S GCM models")
    args = parser.parse_args()

    selected_vars = None
    if args.vars:
        if "all" in [v.lower() for v in args.vars]:
            selected_vars = list(VARIABLE_RUNNERS.keys())
        else:
            selected_vars = [v.lower() for v in args.vars]

    run_full_operational_pipeline(
        target_date=args.date,
        variables=selected_vars,
        gcms=args.gcms
    )


if __name__ == "__main__":
    main()
