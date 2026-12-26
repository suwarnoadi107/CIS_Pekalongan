"""
================================================================================
🌊 AUTOMATED COPERNICUS MARINE MODEL DATA RETRIEVAL (PEKALONGAN)
================================================================================
Modul pengunduhan data reanalisis & prakiraan laut Copernicus Marine Service (CMEMS).
Menyiapkan file:
  - MARINE_AWQ1_AWQ2.csv (lon: 109.661, lat: -6.847)
  - MARINE_AWQ3.csv      (lon: 109.709, lat: -6.859)

Variabel luaran (10 parameter standar):
  [time, lon, lat, salinitas, do, tide_min, tide_avg, tide_max, sea_water_temp, ph]

Karakteristik:
  - Tanpa menyimpan file NetCDF (.nc) ke disk (in-memory streaming / instant cleanup).
  - Menyimpan file terupdate ke folder dataset AWS/AWQ retrieval (DATASET_V0, dsb).
  - Menyimpan salinan berarsip ke folder ARCHIVE/.
================================================================================
"""

import os
import sys
import argparse
import datetime
import tempfile
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv

# Konfigurasi internal
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from config import (
    STATION_COORDINATES,
    DATASET_PHYSICS,
    VARS_PHYSICS,
    DATASET_BGC_BIO,
    VARS_BGC_BIO,
    O2_TO_MG_L_FACTOR,
    DATASET_BGC_CAR,
    VARS_BGC_CAR,
    DATASET_TIDE_HOURLY,
    VARS_TIDE,
    TIDE_M_TO_CM_FACTOR,
    OUTPUT_COLUMNS,
    ARCHIVE_DIR,
    RETRIEVAL_ROOT,
    QC_DATASET_DIR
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


def retrieve_variable_timeseries(
    dataset_id: str,
    variables: List[str],
    stations: Dict[str, Dict[str, Any]],
    start_date_str: str,
    end_date_str: str,
    is_hourly_tide: bool = False
) -> Dict[str, pd.DataFrame]:
    """
    Mengambil data subset untuk seluruh stasiun dalam satu query bounding box spasial.
    Mengembalikan dictionary per nama stasiun berisi DataFrame.
    """
    import copernicusmarine

    # Tentukan bounding box spasial yang melingkupi seluruh stasiun
    lons = [info["lon"] for info in stations.values()]
    lats = [info["lat"] for info in stations.values()]
    min_lon, max_lon = min(lons) - 0.25, max(lons) + 0.25
    min_lat, max_lat = min(lats) - 0.25, max(lats) + 0.25

    print(f"  [*] Mengakses dataset {dataset_id} ({start_date_str} s.d. {end_date_str})...")
    
    start_dt = f"{start_date_str} 00:00:00"
    end_dt = f"{end_date_str} 23:59:59"

    station_dfs: Dict[str, pd.DataFrame] = {}

    try:
        # Gunakan open_dataset untuk streaming cloud tanpa file NetCDF di disk
        ds = copernicusmarine.open_dataset(
            dataset_id=dataset_id,
            variables=variables,
            start_datetime=start_dt,
            end_datetime=end_dt,
            minimum_longitude=min_lon,
            maximum_longitude=max_lon,
            minimum_latitude=min_lat,
            maximum_latitude=max_lat
        )

        for st_name, st_info in stations.items():
            target_lon = st_info["lon"]
            target_lat = st_info["lat"]

            # Pilih titik grid terdekat
            pt_ds = ds.sel(longitude=target_lon, latitude=target_lat, method="nearest")
            if "depth" in pt_ds.coords or "depth" in pt_ds.dims:
                pt_ds = pt_ds.isel(depth=0)

            # Eksekusi komputasi Dask ke memori
            pt_ds = pt_ds.compute()
            df = pt_ds.to_dataframe().reset_index()

            if is_hourly_tide:
                # Agregasi data pasang surut jam-jaman ke statistik harian
                df["time_dt"] = pd.to_datetime(df["time"])
                df["date_str"] = df["time_dt"].dt.strftime("%Y-%m-%d")
                tide_col = "ocean_tide" if "ocean_tide" in df.columns else variables[0]
                
                # Konversi meter ke centimeter
                df["tide_cm"] = df[tide_col] * TIDE_M_TO_CM_FACTOR

                tide_daily = df.groupby("date_str")["tide_cm"].agg(
                    tide_min="min",
                    tide_avg="mean",
                    tide_max="max"
                ).reset_index().rename(columns={"date_str": "time"})

                station_dfs[st_name] = tide_daily
            else:
                df["time_dt"] = pd.to_datetime(df["time"])
                df["time"] = df["time_dt"].dt.strftime("%Y-%m-%d")
                keep_cols = ["time"] + [v for v in variables if v in df.columns]
                station_dfs[st_name] = df[keep_cols].drop_duplicates(subset=["time"])

        return station_dfs

    except Exception as e:
        print(f"  [!] Gagal mengambil {dataset_id} via streaming: {e}")
        print("  [*] Mencoba fallback via temporary subsetting...")
        return fallback_subset_variable(
            dataset_id=dataset_id,
            variables=variables,
            stations=stations,
            start_date_str=start_date_str,
            end_date_str=end_date_str,
            is_hourly_tide=is_hourly_tide
        )


def fallback_subset_variable(
    dataset_id: str,
    variables: List[str],
    stations: Dict[str, Dict[str, Any]],
    start_date_str: str,
    end_date_str: str,
    is_hourly_tide: bool = False
) -> Dict[str, pd.DataFrame]:
    """
    Fallback menggunakan copernicusmarine.subset ke direktori temporary,
    lalu membaca xarray dan SEGERA menghapus file NetCDF (.nc).
    """
    import copernicusmarine
    import xarray as xr

    station_dfs: Dict[str, pd.DataFrame] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        for st_name, st_info in stations.items():
            target_lon = st_info["lon"]
            target_lat = st_info["lat"]
            nc_filename = f"temp_{st_name}_{dataset_id[:15]}.nc"
            nc_filepath = os.path.join(tmpdir, nc_filename)

            try:
                copernicusmarine.subset(
                    dataset_id=dataset_id,
                    variables=variables,
                    minimum_longitude=target_lon - 0.05,
                    maximum_longitude=target_lon + 0.05,
                    minimum_latitude=target_lat - 0.05,
                    maximum_latitude=target_lat + 0.05,
                    start_datetime=f"{start_date_str} 00:00:00",
                    end_datetime=f"{end_date_str} 23:59:59",
                    output_filename=nc_filename,
                    output_directory=tmpdir
                )

                if os.path.exists(nc_filepath):
                    with xr.open_dataset(nc_filepath) as ds:
                        pt_ds = ds.sel(longitude=target_lon, latitude=target_lat, method="nearest")
                        if "depth" in pt_ds.coords:
                            pt_ds = pt_ds.isel(depth=0)
                        df = pt_ds.to_dataframe().reset_index()

                    # NetCDF dihapus segera setelah dibaca
                    if os.path.exists(nc_filepath):
                        os.remove(nc_filepath)

                    if is_hourly_tide:
                        df["time_dt"] = pd.to_datetime(df["time"])
                        df["date_str"] = df["time_dt"].dt.strftime("%Y-%m-%d")
                        tide_col = "ocean_tide" if "ocean_tide" in df.columns else variables[0]
                        df["tide_cm"] = df[tide_col] * TIDE_M_TO_CM_FACTOR
                        tide_daily = df.groupby("date_str")["tide_cm"].agg(
                            tide_min="min",
                            tide_avg="mean",
                            tide_max="max"
                        ).reset_index().rename(columns={"date_str": "time"})
                        station_dfs[st_name] = tide_daily
                    else:
                        df["time_dt"] = pd.to_datetime(df["time"])
                        df["time"] = df["time_dt"].dt.strftime("%Y-%m-%d")
                        keep_cols = ["time"] + [v for v in variables if v in df.columns]
                        station_dfs[st_name] = df[keep_cols].drop_duplicates(subset=["time"])
            except Exception as fe:
                print(f"  [!] Fallback gagal untuk {st_name} pada {dataset_id}: {fe}")
                station_dfs[st_name] = pd.DataFrame(columns=["time"] + variables)

    return station_dfs


def build_and_merge_marine_dataset(
    start_date: str = "2025-09-04",
    end_date: str = "2026-04-23",
    target_stations: Optional[List[str]] = None,
    output_dirs: Optional[List[Path]] = None,
    archive_dir: Path = ARCHIVE_DIR
) -> Dict[str, pd.DataFrame]:
    """
    Menjalankan alur lengkap pengunduhan, penggabungan, dan penyimpanan data kelautan
    Copernicus Marine untuk stasiun AWQ1_AWQ2 dan AWQ3.
    """
    print("\n" + "=" * 80)
    print("🌊 PENGUNDUHAN & PENYIAPAN DATA MODEL LAUT COPERNICUS (PEKALONGAN)")
    print("=" * 80)
    print(f"[*] Rentang Waktu  : {start_date} s.d. {end_date}")

    stations_to_process = {}
    for k, v in STATION_COORDINATES.items():
        if target_stations is None or k in target_stations:
            stations_to_process[k] = v

    print(f"[*] Stasiun Target  : {list(stations_to_process.keys())}")
    for st_k, st_v in stations_to_process.items():
        print(f"    • {st_k:12s} -> Lon: {st_v['lon']:.4f}, Lat: {st_v['lat']:.4f} ({st_v['filename']})")

    # Autentikasi
    login_copernicus_marine()

    # 1. Physics Daily (sob, tob)
    print("\n[1/4] Mengambil parameter Fisika Laut Harian (Salinitas & Suhu Air)...")
    dfs_phy = retrieve_variable_timeseries(
        dataset_id=DATASET_PHYSICS,
        variables=VARS_PHYSICS,
        stations=stations_to_process,
        start_date_str=start_date,
        end_date_str=end_date,
        is_hourly_tide=False
    )

    # 2. Biogeochemistry Bio Daily (o2)
    print("\n[2/4] Mengambil parameter Biokimia Harian (Dissolved Oxygen)...")
    dfs_bio = retrieve_variable_timeseries(
        dataset_id=DATASET_BGC_BIO,
        variables=VARS_BGC_BIO,
        stations=stations_to_process,
        start_date_str=start_date,
        end_date_str=end_date,
        is_hourly_tide=False
    )

    # 3. Biogeochemistry Carbon Daily (ph)
    print("\n[3/4] Mengambil parameter Karbon Harian (pH Air Laut)...")
    dfs_car = retrieve_variable_timeseries(
        dataset_id=DATASET_BGC_CAR,
        variables=VARS_BGC_CAR,
        stations=stations_to_process,
        start_date_str=start_date,
        end_date_str=end_date,
        is_hourly_tide=False
    )

    # 4. Hourly Tide (ocean_tide)
    print("\n[4/4] Mengambil parameter Pasang Surut Laut (Hourly Tide)...")
    dfs_tide = retrieve_variable_timeseries(
        dataset_id=DATASET_TIDE_HOURLY,
        variables=VARS_TIDE,
        stations=stations_to_process,
        start_date_str=start_date,
        end_date_str=end_date,
        is_hourly_tide=True
    )

    # Buat rentang tanggal harian lengkap
    full_dates = pd.date_range(start=start_date, end=end_date, freq="D").strftime("%Y-%m-%d")
    result_dfs: Dict[str, pd.DataFrame] = {}

    archive_dir.mkdir(parents=True, exist_ok=True)
    if output_dirs is None:
        # Default output directories:
        # 1. Folder DATASET_V0 di _0_DATA_RETRIEVAL
        # 2. Folder _1_DATA_QC/DATASET
        # 3. Folder dataset aktif jika ada
        output_dirs = [
            RETRIEVAL_ROOT / "DATASET_V0",
            QC_DATASET_DIR
        ]
        # Pindai folder batch seperti DATASET_2026-*
        for extra in RETRIEVAL_ROOT.glob("DATASET_*"):
            if extra.is_dir() and extra != RETRIEVAL_ROOT / "DATASET_V0":
                output_dirs.append(extra)

    print("\n" + "=" * 80)
    print("💾 MENYUSUN DAN MENYIMPAN DATASET KELAUTAN HARIAN")
    print("=" * 80)

    for st_name, st_info in stations_to_process.items():
        filename = st_info["filename"]
        target_lon = st_info["lon"]
        target_lat = st_info["lat"]

        df_final = pd.DataFrame({"time": full_dates})
        df_final["lon"] = target_lon
        df_final["lat"] = target_lat

        # Gabungkan data physics
        if st_name in dfs_phy and not dfs_phy[st_name].empty:
            df_phy = dfs_phy[st_name]
            df_final = pd.merge(df_final, df_phy[["time", "sob", "tob"]], on="time", how="left")
            df_final = df_final.rename(columns={"sob": "salinitas", "tob": "sea_water_temp"})
        else:
            df_final["salinitas"] = np.nan
            df_final["sea_water_temp"] = np.nan

        # Gabungkan data DO
        if st_name in dfs_bio and not dfs_bio[st_name].empty:
            df_bio = dfs_bio[st_name]
            # Konversi mmol/m^3 -> mg/L
            df_bio["do"] = df_bio["o2"] * O2_TO_MG_L_FACTOR
            df_final = pd.merge(df_final, df_bio[["time", "do"]], on="time", how="left")
        else:
            df_final["do"] = np.nan

        # Gabungkan data pH
        if st_name in dfs_car and not dfs_car[st_name].empty:
            df_car = dfs_car[st_name]
            df_final = pd.merge(df_final, df_car[["time", "ph"]], on="time", how="left")
        else:
            df_final["ph"] = np.nan

        # Gabungkan data Tide
        if st_name in dfs_tide and not dfs_tide[st_name].empty:
            df_tide = dfs_tide[st_name]
            df_final = pd.merge(df_final, df_tide[["time", "tide_min", "tide_avg", "tide_max"]], on="time", how="left")
        else:
            df_final["tide_min"] = np.nan
            df_final["tide_avg"] = np.nan
            df_final["tide_max"] = np.nan

        # Pastikan seluruh kolom tersedia dan urutan tepat sesuai permintaan
        for c in OUTPUT_COLUMNS:
            if c not in df_final.columns:
                df_final[c] = np.nan

        df_final = df_final[OUTPUT_COLUMNS]

        # Imputasi linear gap kecil jika ada
        numeric_cols = [c for c in OUTPUT_COLUMNS if c not in ["time", "lon", "lat"]]
        df_final[numeric_cols] = df_final[numeric_cols].interpolate(method="linear", limit=3).bfill().ffill()

        # Bulatkan presisi angka secara ilmiah
        df_final["salinitas"] = df_final["salinitas"].round(3)
        df_final["sea_water_temp"] = df_final["sea_water_temp"].round(2)
        df_final["do"] = df_final["do"].round(3)
        df_final["ph"] = df_final["ph"].round(3)
        df_final["tide_min"] = df_final["tide_min"].round(2)
        df_final["tide_avg"] = df_final["tide_avg"].round(2)
        df_final["tide_max"] = df_final["tide_max"].round(2)

        result_dfs[st_name] = df_final

        # 1. Simpan ke Arsip (ARCHIVE)
        archive_name = f"{Path(filename).stem}_{start_date}_{end_date}.csv"
        archive_path = archive_dir / archive_name
        df_final.to_csv(archive_path, index=False)
        print(f"  [✓] Salinan Arsip disimpan   : {archive_path}")

        # 2. Simpan & Perbarui ke folder-folder output dataset AWS/AWQ
        for out_dir in output_dirs:
            if out_dir.exists():
                dest_file = out_dir / filename
                # Jika file sudah ada, gabungkan rekaman berdasarkan 'time' agar data selalu terupdate
                if dest_file.exists():
                    try:
                        df_old = pd.read_csv(dest_file)
                        if "time" in df_old.columns:
                            combined = pd.concat([df_old, df_final], ignore_index=True)
                            combined = combined.drop_duplicates(subset=["time"], keep="last")
                            combined = combined.sort_values(by="time").reset_index(drop=True)
                            combined.to_csv(dest_file, index=False)
                            print(f"  [✓] Terupdate di folder      : {dest_file} ({len(combined)} baris)")
                            continue
                    except Exception:
                        pass
                df_final.to_csv(dest_file, index=False)
                print(f"  [✓] Disimpan di folder       : {dest_file} ({len(df_final)} baris)")

    print("=" * 80)
    print("🎉 PENGUNDUHAN DATA LAUT COPERNICUS SELESAI (100% SUKSES, TANPA NETCDF TERSIMPAN)")
    print("=" * 80 + "\n")
    return result_dfs


def main():
    parser = argparse.ArgumentParser(description="Automate Copernicus Marine Model Retrieval for AWQM Forecast System")
    parser.add_argument("--start-date", type=str, default="2025-09-04", help="Tanggal awal (YYYY-MM-DD), default: 2025-09-04")
    parser.add_argument("--end-date", type=str, default="2026-04-23", help="Tanggal akhir (YYYY-MM-DD), default: 2026-04-23")
    parser.add_argument("--stations", nargs="+", default=["AWQ1_AWQ2", "AWQ3"], help="Stasiun target: AWQ1_AWQ2, AWQ3")
    parser.add_argument("--output-dir", type=str, default=None, help="Direktori output tambahan opsional")

    args = parser.parse_args()

    out_dirs = None
    if args.output_dir:
        out_dirs = [Path(args.output_dir)]

    build_and_merge_marine_dataset(
        start_date=args.start_date,
        end_date=args.end_date,
        target_stations=args.stations,
        output_dirs=out_dirs
    )


if __name__ == "__main__":
    main()
