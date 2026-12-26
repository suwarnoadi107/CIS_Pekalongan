"""
================================================================================
🌊 AUTOMATED HOURLY COPERNICUS MARINE MODEL DATA RETRIEVAL (PEKALONGAN)
================================================================================
Modul pengunduhan data prakiraan & analisis laut Copernicus Marine Service (CMEMS)
secara hourly (resolusi per jam) untuk mendukung nowcasting AWQM_SYSTEM.

Parameter & Dataset Sesuai Spesifikasi:
  - Salinity (so)             : cmems_mod_glo_phy_anfc_0.083deg_PT1H-m (/10^3 -> ppt)
  - Sea Water Temp (thetao)   : cmems_mod_glo_phy_anfc_0.083deg_PT1H-m (degC -> degC)
  - Ocean Tide (ocean_tide)   : cmems_mod_glo_phy_anfc_merged-sl_PT1H-i (m -> cm)

Menyiapkan berkas:
  - MARINE_AWQ1_AWQ2.csv (lon: 109.661, lat: -6.847)
  - MARINE_AWQ3.csv      (lon: 109.709, lat: -6.859)

Karakteristik:
  - Menggunakan teknik Zero NetCDF: file netcdf sementara otomatis dibersihkan seketika.
  - Membagi rentang waktu panjang menjadi chunk bulanan agar stabil dan tahan gangguan koneksi.
  - Menyimpan hasil terupdate ke folder DATASET_V0, _1_DATA_QC/CLEAN_DATASET, dan ARCHIVE/.
================================================================================
"""

import os
import sys
import glob
import time
import argparse
import tempfile
import warnings
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(dotenv_path=None, **_kwargs):
        if dotenv_path and os.path.exists(dotenv_path):
            with open(dotenv_path, "r", encoding="utf-8") as _f:
                for _line in _f:
                    _line = _line.strip()
                    if _line and not _line.startswith("#") and "=" in _line:
                        _k, _v = _line.split("=", 1)
                        os.environ.setdefault(_k.strip(), _v.strip().strip("'\""))

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from config import (
    STATION_COORDINATES,
    PARAMETER_HOURLY,
    DATASET_ID_HOURLY,
    VARIABLE_HOURLY,
    UNIT_HOURLY,
    TARGET_UNIT_HOURLY,
    DATASET_PHYSICS_HOURLY,
    VARS_PHYSICS_HOURLY,
    DATASET_TIDE_HOURLY,
    VARS_TIDE_HOURLY,
    SO_TO_PPT_FACTOR,
    THETAO_TO_DEGC_FACTOR,
    TIDE_M_TO_CM_FACTOR,
    OUTPUT_COLUMNS,
    ARCHIVE_DIR,
    RETRIEVAL_ROOT,
    QC_DATASET_DIR,
    QC_CLEAN_DIR
)

# Load environment variables (subsystem .env -> root CIS_Pekalongan/.env)
for env_path in [
    SCRIPT_DIR / ".env",
    RETRIEVAL_ROOT / ".env",
    RETRIEVAL_ROOT.parent / ".env",
    RETRIEVAL_ROOT.parents[2] / ".env",
]:
    if env_path.exists():
        load_dotenv(env_path)


def login_copernicus_marine():
    """Melakukan autentikasi session ke Copernicus Marine Service."""
    try:
        import copernicusmarine
        marine_email = os.getenv("MARINE_EMAIL")
        marine_key = os.getenv("MARINE_KEY")

        if marine_email and marine_key:
            print(f"[*] Melakukan autentikasi Copernicus Marine untuk akun: {marine_email}...")
            copernicusmarine.login(username=marine_email, password=marine_key)
            print("  [✓] Autentikasi Copernicus Marine berhasil.")
        else:
            print("  [*] Menggunakan sesi Copernicus Marine yang tersimpan di sistem.")
        return True
    except Exception as e:
        print(f"  [!] Peringatan saat autentikasi Copernicus Marine: {e}")
        return False


def retrieve_hourly_chunk(
    dataset_id: str,
    variables: List[str],
    stations: Dict[str, Dict[str, Any]],
    chunk_start: str,
    chunk_end: str,
    is_depth_dependent: bool = True
) -> Dict[str, pd.DataFrame]:
    """
    Mengunduh potongan data hourly menggunakan copernicusmarine.subset ke temp directory,
    mengekstrak data ke pandas DataFrame per stasiun, lalu membersihkan file .nc secara instan.
    """
    import copernicusmarine
    import xarray as xr

    station_dfs: Dict[str, pd.DataFrame] = {st: pd.DataFrame() for st in stations}

    lons = [info["lon"] for info in stations.values()]
    lats = [info["lat"] for info in stations.values()]
    min_lon, max_lon = min(lons) - 0.05, max(lons) + 0.05
    min_lat, max_lat = min(lats) - 0.05, max(lats) + 0.05

    with tempfile.TemporaryDirectory() as tmpdir:
        subset_kwargs = {
            "dataset_id": dataset_id,
            "variables": variables,
            "minimum_longitude": min_lon,
            "maximum_longitude": max_lon,
            "minimum_latitude": min_lat,
            "maximum_latitude": max_lat,
            "start_datetime": f"{chunk_start} 00:00:00",
            "end_datetime": f"{chunk_end} 23:59:59",
            "output_directory": tmpdir
        }

        if is_depth_dependent:
            subset_kwargs["minimum_depth"] = 0.49
            subset_kwargs["maximum_depth"] = 0.50

        try:
            copernicusmarine.subset(**subset_kwargs)
            nc_files = [os.path.join(tmpdir, f) for f in os.listdir(tmpdir) if f.endswith(".nc")]
            if not nc_files:
                return station_dfs

            nc_path = nc_files[0]
            with xr.open_dataset(nc_path) as ds:
                for st_name, st_info in stations.items():
                    target_lon = st_info["lon"]
                    target_lat = st_info["lat"]

                    pt_ds = ds.sel(longitude=target_lon, latitude=target_lat, method="nearest")
                    if "depth" in pt_ds.coords or "depth" in pt_ds.dims:
                        pt_ds = pt_ds.isel(depth=0)

                    df = pt_ds.to_dataframe().reset_index()
                    df["Time"] = pd.to_datetime(df["time"]).dt.strftime("%Y-%m-%d %H:00:00")
                    keep_cols = ["Time"] + [v for v in variables if v in df.columns]
                    station_dfs[st_name] = df[keep_cols].drop_duplicates(subset=["Time"])

        except Exception as e:
            print(f"  [!] Peringatan pada subset {dataset_id} ({chunk_start} s/d {chunk_end}): {e}")

    return station_dfs


def retrieve_hourly_timeseries(
    dataset_id: str,
    variables: List[str],
    stations: Dict[str, Dict[str, Any]],
    start_date_str: str,
    end_date_str: str,
    is_depth_dependent: bool = True
) -> Dict[str, pd.DataFrame]:
    """
    Mengambil data hourly dengan memecah rentang waktu menjadi chunk bulanan (~30 hari)
    agar stabil terhadap koneksi dan kuota transfer.
    """
    start_dt = pd.to_datetime(start_date_str)
    end_dt = pd.to_datetime(end_date_str)

    chunk_ranges = []
    curr = start_dt
    while curr <= end_dt:
        nxt = min(curr + pd.DateOffset(days=30), end_dt)
        chunk_ranges.append((curr.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))
        curr = nxt + pd.DateOffset(days=1)

    print(f"  [*] Mengunduh {dataset_id} dalam {len(chunk_ranges)} batch bulanan...")

    all_station_dfs: Dict[str, List[pd.DataFrame]] = {st: [] for st in stations}

    for idx, (c_start, c_end) in enumerate(chunk_ranges, 1):
        print(f"      Batch {idx}/{len(chunk_ranges)}: {c_start} s.d. {c_end}")
        chunk_res = retrieve_hourly_chunk(
            dataset_id=dataset_id,
            variables=variables,
            stations=stations,
            chunk_start=c_start,
            chunk_end=c_end,
            is_depth_dependent=is_depth_dependent
        )
        for st in stations:
            if not chunk_res[st].empty:
                all_station_dfs[st].append(chunk_res[st])

    final_station_dfs: Dict[str, pd.DataFrame] = {}
    for st in stations:
        if all_station_dfs[st]:
            combined = pd.concat(all_station_dfs[st], ignore_index=True)
            combined = combined.drop_duplicates(subset=["Time"]).sort_values("Time")
            final_station_dfs[st] = combined
        else:
            final_station_dfs[st] = pd.DataFrame(columns=["Time"] + variables)

    return final_station_dfs


def build_and_save_hourly_marine_datasets(
    start_date: str = "2025-09-12",
    end_date: str = "2026-07-30",
    target_stations: Optional[List[str]] = None,
    output_dirs: Optional[List[Path]] = None,
    archive_dir: Path = ARCHIVE_DIR
) -> Dict[str, pd.DataFrame]:
    """
    Menjalankan alur lengkap pengunduhan dan penyeragaman format hourly Copernicus Marine:
      1. Physics hourly (so, thetao)
      2. Tide hourly (ocean_tide)
      3. Penyatuan ke grid per jam teratur 'YYYY-MM-DD HH:00:00'
      4. Ekspor ke MARINE_AWQ1_AWQ2.csv dan MARINE_AWQ3.csv
    """
    print("\n" + "=" * 80)
    print("🌊 PENGUNDUHAN DATA HOURLY COPERNICUS MARINE UNTUK AWQM_SYSTEM")
    print("=" * 80)
    print(f"[*] Parameter : {PARAMETER_HOURLY}")
    print(f"[*] Variabel  : {VARIABLE_HOURLY} -> Target Unit: {TARGET_UNIT_HOURLY}")
    print(f"[*] Periode   : {start_date} s.d. {end_date}")

    stations_to_process = {}
    for k, v in STATION_COORDINATES.items():
        if target_stations is None or k in target_stations:
            stations_to_process[k] = v

    print(f"[*] Stasiun Target  : {list(stations_to_process.keys())}")
    for st_k, st_v in stations_to_process.items():
        print(f"    • {st_k:12s} -> Lon: {st_v['lon']:.4f}, Lat: {st_v['lat']:.4f} ({st_v['filename']})")

    # Autentikasi
    login_copernicus_marine()

    # 1. Physics Hourly (so, thetao)
    print("\n[1/2] Mengambil Salinitas (so) & Suhu Air Laut (thetao) Hourly...")
    dfs_phy = retrieve_hourly_timeseries(
        dataset_id=DATASET_PHYSICS_HOURLY,
        variables=VARS_PHYSICS_HOURLY,
        stations=stations_to_process,
        start_date_str=start_date,
        end_date_str=end_date,
        is_depth_dependent=True
    )

    # 2. Tide Hourly (ocean_tide)
    print("\n[2/2] Mengambil Elevasi Pasang Surut Laut (ocean_tide) Hourly...")
    dfs_tide = retrieve_hourly_timeseries(
        dataset_id=DATASET_TIDE_HOURLY,
        variables=VARS_TIDE_HOURLY,
        stations=stations_to_process,
        start_date_str=start_date,
        end_date_str=end_date,
        is_depth_dependent=False
    )

    # Grid waktu per jam teratur
    full_times = pd.date_range(start=f"{start_date} 00:00:00", end=f"{end_date} 23:00:00", freq="h").strftime("%Y-%m-%d %H:00:00")
    result_dfs: Dict[str, pd.DataFrame] = {}

    archive_dir.mkdir(parents=True, exist_ok=True)
    if output_dirs is None:
        output_dirs = [
            RETRIEVAL_ROOT / "DATASET_V0",
            QC_DATASET_DIR,
            QC_CLEAN_DIR
        ]
        # Pindai folder batch seperti DATASET_2026-*
        for extra in RETRIEVAL_ROOT.glob("DATASET_*"):
            if extra.is_dir() and extra != RETRIEVAL_ROOT / "DATASET_V0":
                output_dirs.append(extra)

    print("\n" + "=" * 80)
    print("💾 MENYUSUN DAN MENYIMPAN DATASET KELAUTAN HOURLY")
    print("=" * 80)

    timestamp_archive = datetime.now().strftime("%Y%m%d_%H%M%S")

    for st_name, st_info in stations_to_process.items():
        filename = st_info["filename"]
        target_lon = st_info["lon"]
        target_lat = st_info["lat"]

        df_final = pd.DataFrame({"Time": full_times})
        df_final["lon"] = target_lon
        df_final["lat"] = target_lat

        # Gabungkan data physics (so, thetao)
        if st_name in dfs_phy and not dfs_phy[st_name].empty:
            df_p = dfs_phy[st_name]
            df_final = pd.merge(df_final, df_p[["Time", "so", "thetao"]], on="Time", how="left")
            df_final["salinitas"] = df_final["so"] * SO_TO_PPT_FACTOR
            df_final["sea_water_temp"] = df_final["thetao"] * THETAO_TO_DEGC_FACTOR
            df_final = df_final.drop(columns=["so", "thetao"], errors="ignore")
        else:
            df_final["salinitas"] = np.nan
            df_final["sea_water_temp"] = np.nan

        # Gabungkan data ocean_tide
        if st_name in dfs_tide and not dfs_tide[st_name].empty:
            df_t = dfs_tide[st_name]
            df_final = pd.merge(df_final, df_t[["Time", "ocean_tide"]], on="Time", how="left")
            df_final["ocean_tide"] = df_final["ocean_tide"] * TIDE_M_TO_CM_FACTOR
        else:
            df_final["ocean_tide"] = np.nan

        # Pastikan kolom sesuai urutan baku
        for c in OUTPUT_COLUMNS:
            if c not in df_final.columns:
                df_final[c] = np.nan
        df_final = df_final[OUTPUT_COLUMNS]

        # Imputasi celah kecil linear interpolation
        numeric_cols = ["salinitas", "sea_water_temp", "ocean_tide"]
        df_final[numeric_cols] = df_final[numeric_cols].interpolate(method="linear", limit=6).bfill().ffill()

        # Pembulatan presisi
        df_final["salinitas"] = df_final["salinitas"].round(3)
        df_final["sea_water_temp"] = df_final["sea_water_temp"].round(2)
        df_final["ocean_tide"] = df_final["ocean_tide"].round(2)

        result_dfs[st_name] = df_final

        # Simpan ke seluruh folder output yang ditentukan
        for out_dir in output_dirs:
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / filename
            df_final.to_csv(out_file, index=False)
            print(f"  [✓] Disimpan: {out_file} ({len(df_final)} baris)")

        # Simpan arsip versi
        arch_file = archive_dir / f"{st_name}_{timestamp_archive}.csv"
        df_final.to_csv(arch_file, index=False)
        print(f"  [✓] Diarsipkan: {arch_file}")

    print("\n[✓] Proses pengunduhan data hourly Copernicus Marine selesai dengan sukses!")
    return result_dfs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated Hourly Copernicus Marine Data Retrieval for AWQM_SYSTEM")
    parser.add_argument("--start-date", type=str, default="2025-09-12", help="Tanggal awal (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default="2026-07-30", help="Tanggal akhir (YYYY-MM-DD)")
    parser.add_argument("--stations", nargs="+", default=None, help="Daftar stasiun (AWQ1_AWQ2, AWQ3)")

    args = parser.parse_args()
    build_and_save_hourly_marine_datasets(
        start_date=args.start_date,
        end_date=args.end_date,
        target_stations=args.stations
    )
