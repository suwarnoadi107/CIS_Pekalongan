"""
IDW Orde 3 Spatial Error Interpolation Engine.
----------------------------------------------
Modul untuk melakukan interpolasi spasial galat/error curah hujan (error_precip_mm)
dari titik-titik observasi stasiun AWS/PWS (pekal_result_raw.parquet)
ke seluruh grid spasial Pekalongan resolusi tinggi (pklg_ch_corrected.parquet)
menggunakan algoritma Inverse Distance Weighting (IDW) Orde 3 (power = 3).
"""

import os
import sys
import argparse
import time
from pathlib import Path
from datetime import datetime
from typing import Optional, Union, List, Tuple

import numpy as np
import polars as pl
from scipy.spatial.distance import cdist

# Base path resolution
CURRENT_DIR = Path(__file__).resolve().parent
MODULE_DIR = CURRENT_DIR.parent
MET_ML_DIR = MODULE_DIR.parent

DATASET_NEW_DIR = MET_ML_DIR / "_DATASET_NEW"
ML_DATA_DIR = DATASET_NEW_DIR / "_ML_DATA"
PKLG_DATA_DIR = DATASET_NEW_DIR / "_PKLG_DATA"

DEFAULT_OBS_RESULT_PATH = ML_DATA_DIR / "pekal_tmax_result_raw.parquet"
if not DEFAULT_OBS_RESULT_PATH.exists():
    for cand in [ML_DATA_DIR / "pekal_tmin_raw.parquet", ML_DATA_DIR / "pekal_tavg_result_raw.parquet", ML_DATA_DIR / "pekal_tavg_raw.parquet", ML_DATA_DIR / "pekal_result_raw.parquet"]:
        if cand.exists():
            DEFAULT_OBS_RESULT_PATH = cand
            break

DEFAULT_GRID_TARGET_PATH = PKLG_DATA_DIR / "pklg_tmax_corrected.parquet"
if not DEFAULT_GRID_TARGET_PATH.exists():
    for cand in [PKLG_DATA_DIR / "pklg_tavg_corrected.parquet", PKLG_DATA_DIR / "pklg_ch_corrected.parquet"]:
        if cand.exists():
            DEFAULT_GRID_TARGET_PATH = cand
            break

DEFAULT_INTERP_OUTPUT_PATH = CURRENT_DIR / "error_interpolated.parquet"


def resolve_file_path(path: Union[str, Path]) -> Path:
    """Resolve file path preferring .parquet then .csv."""
    p = Path(path)
    if p.exists():
        return p
    if p.with_suffix(".parquet").exists():
        return p.with_suffix(".parquet")
    if p.with_suffix(".csv").exists():
        return p.with_suffix(".csv")
    return p


class IDWErrorInterpolator:
    """
    Interpolator galat residual curah hujan berbasis IDW Orde 3.
    """

    def __init__(
        self,
        obs_result_path: Union[str, Path] = DEFAULT_OBS_RESULT_PATH,
        grid_target_path: Union[str, Path] = DEFAULT_GRID_TARGET_PATH,
        output_path: Union[str, Path] = DEFAULT_INTERP_OUTPUT_PATH,
        power: float = 3.0,
        eps: float = 1e-12
    ):
        """
        Inisialisasi interpolator IDW.

        Parameters:
            obs_result_path: Path ke file pekal_result_raw (berisi titik stasiun & error_precip_mm).
            grid_target_path: Path ke file pklg_ch_corrected (berisi grid target 2.500 titik & date).
            output_path: Lokasi penyimpanan file hasil interpolasi galat.
            power: Orde pembobotan IDW (default: 3.0 untuk IDW Orde 3).
            eps: Epsilon pengaman pembagian dengan nol.
        """
        self.obs_result_path = resolve_file_path(obs_result_path)
        self.grid_target_path = resolve_file_path(grid_target_path)
        self.output_path = Path(output_path)
        self.power = float(power)
        self.eps = float(eps)

    def load_datasets(self) -> Tuple[pl.DataFrame, pl.DataFrame]:
        """Memuat dataset observasi stasiun dan grid target."""
        if not self.obs_result_path.exists():
            raise FileNotFoundError(f"Berkas hasil observasi tidak ditemukan: {self.obs_result_path}")
        if not self.grid_target_path.exists():
            raise FileNotFoundError(f"Berkas grid target tidak ditemukan: {self.grid_target_path}")

        print(f"[*] Memuat data observasi : {self.obs_result_path.name}")
        df_obs = pl.read_parquet(self.obs_result_path) if self.obs_result_path.suffix == ".parquet" else pl.read_csv(self.obs_result_path)

        # Deteksi kolom galat/error (tavg_err, error_tavg_c, error_precip_mm, dll.)
        obs_err_col = None
        for cand in ["tmax_err", "temp_max_err", "error_tmax_c", "tmin_err", "temp_min_err", "error_tmin_c", "tavg_err", "temp_err", "error_tavg_c", "error_precip_mm"]:
            if cand in df_obs.columns:
                obs_err_col = cand
                break
        if obs_err_col is None:
            err_cands = [c for c in df_obs.columns if "err" in c.lower()]
            obs_err_col = err_cands[0] if err_cands else "tmax_err"

        print(f"[*] Menggunakan kolom galat : '{obs_err_col}'")

        # Standardisasi koordinat dan format error
        df_obs = df_obs.with_columns([
            pl.col("date").cast(pl.Utf8).str.slice(0, 10),
            pl.col("lon").cast(pl.Float64).round(4),
            pl.col("lat").cast(pl.Float64).round(4),
            pl.col(obs_err_col).cast(pl.Float64, strict=False).alias("error_val")
        ])

        print(f"[*] Memuat grid target    : {self.grid_target_path.name}")
        df_grid = pl.read_parquet(self.grid_target_path) if self.grid_target_path.suffix == ".parquet" else pl.read_csv(self.grid_target_path)
        df_grid = df_grid.with_columns([
            pl.col("date").cast(pl.Utf8).str.slice(0, 10),
            pl.col("lon").cast(pl.Float64).round(4),
            pl.col("lat").cast(pl.Float64).round(4),
        ])

        return df_obs, df_grid

    def interpolate_single_date(
        self,
        grid_coords: np.ndarray,
        station_coords: np.ndarray,
        station_errors: np.ndarray
    ) -> np.ndarray:
        """
        Interpolasi spasial IDW Orde 3 untuk satu tanggal tertentu.

        Parameters:
            grid_coords: Array koordinat grid (N_grid, 2) -> [lon, lat]
            station_coords: Array koordinat stasiun (N_st, 2) -> [lon, lat]
            station_errors: Array galat stasiun (N_st,) -> error_precip_mm

        Returns:
            interp_errors: Array hasil interpolasi untuk grid (N_grid,)
        """
        if len(station_errors) == 0:
            return np.zeros(len(grid_coords), dtype=np.float64)

        if len(station_errors) == 1:
            return np.full(len(grid_coords), station_errors[0], dtype=np.float64)

        # Matriks jarak Euclidean (N_grid, N_st)
        dists = cdist(grid_coords, station_coords)

        # Cek jika ada titik grid yang persis berhimpit dengan stasiun (dist == 0)
        exact_match_mask = dists < 1e-7
        has_exact_match = exact_match_mask.any(axis=1)

        # Pembobotan IDW: w = 1 / d^p
        weights = 1.0 / (np.power(dists, self.power) + self.eps)
        sum_weights = weights.sum(axis=1, keepdims=True)
        weights_norm = weights / sum_weights

        # Hasil interpolasi w dot e
        interp_vals = weights_norm @ station_errors

        # Untuk titik yang persis berhimpit, gunakan nilai stasiun langsung
        if has_exact_match.any():
            for row_idx in np.where(has_exact_match)[0]:
                st_idx = np.where(exact_match_mask[row_idx])[0][0]
                interp_vals[row_idx] = station_errors[st_idx]

        return interp_vals

    def run_interpolation(self) -> pl.DataFrame:
        """
        Menjalankan interpolasi IDW Orde 3 untuk seluruh tanggal dan mengekstrak nilai
        pada koordinat (date, lon, lat) yang berkesesuaian dengan pklg_ch_corrected.parquet.
        """
        start_time = time.time()
        print("\n" + "=" * 80)
        print("🌐 MEMULAI INTERPOLASI SPASIAL IDW ORDE 3 (ERROR PRECIPITATION)")
        print(f"[*] File Observasi Sumber : {self.obs_result_path}")
        print(f"[*] File Grid Target       : {self.grid_target_path}")
        print(f"[*] IDW Power / Orde      : {self.power}")
        print(f"[*] Target Output Parquet : {self.output_path}")
        print("=" * 80)

        df_obs, df_grid = self.load_datasets()

        # Filter observasi yang memiliki error valid
        valid_obs = df_obs.filter(
            pl.col("error_val").is_not_null() & 
            ~pl.col("error_val").is_nan()
        )
        print(f"[✓] Ditemukan {len(valid_obs):,} baris observasi stasiun dengan galat valid.")

        # Dapatkan daftar tanggal unik dari grid target
        unique_dates = df_grid["date"].unique().sort().to_list()
        print(f"[+] Memproses {len(unique_dates):,} tanggal unik pada grid...")

        # Dapatkan struktur titik grid dasar (2.500 koordinat unik)
        sample_first_date = unique_dates[0]
        base_grid = df_grid.filter(pl.col("date") == sample_first_date).select(["lon", "lat"]).sort(["lat", "lon"])
        grid_coords_template = base_grid.to_numpy()
        n_grid_points = len(grid_coords_template)
        print(f"[+] Jumlah titik grid Pekalongan per tanggal: {n_grid_points:,} titik")

        # Kelompokkan observasi per tanggal untuk pemrosesan cepat
        obs_by_date = {}
        for row in valid_obs.iter_rows(named=True):
            d = row["date"]
            if d not in obs_by_date:
                obs_by_date[d] = []
            obs_by_date[d].append((row["lon"], row["lat"], row["error_val"]))

        all_interpolated_dfs = []
        zero_fallback_dates = 0

        for i, dt in enumerate(unique_dates):
            st_data = obs_by_date.get(dt, [])

            if st_data:
                st_arr = np.array(st_data, dtype=np.float64)
                st_coords = st_arr[:, :2]
                st_errors = st_arr[:, 2]
                interp_errors = self.interpolate_single_date(
                    grid_coords=grid_coords_template,
                    station_coords=st_coords,
                    station_errors=st_errors
                )
            else:
                # Fallback jika pada tanggal tersebut tidak ada data stasiun: error = 0.0
                interp_errors = np.zeros(n_grid_points, dtype=np.float64)
                zero_fallback_dates += 1

            # Buat DataFrame per tanggal dengan kolom untuk interoperabilitas
            date_df = pl.DataFrame({
                "date": [dt] * n_grid_points,
                "lon": grid_coords_template[:, 0],
                "lat": grid_coords_template[:, 1],
                "tmax_err": interp_errors,
                "tmin_err": interp_errors,
                "tavg_err": interp_errors,
                "error_precip_mm": interp_errors
            })
            all_interpolated_dfs.append(date_df)

        print("[*] Menggabungkan seluruh hasil interpolasi...")
        df_interpolated = pl.concat(all_interpolated_dfs, how="vertical_relaxed")

        # Pastikan terurut rapi sesuai (date, lon, lat)
        df_interpolated = df_interpolated.sort(["date", "lon", "lat"])

        # Simpan ke file output Parquet
        os.makedirs(self.output_path.parent, exist_ok=True)
        df_interpolated.write_parquet(self.output_path, compression="zstd")

        # Simpan salinan ke folder _DATASET_NEW/_PKLG_DATA/ jika lokasi berbeda
        alt_path = PKLG_DATA_DIR / "pklg_error_interpolated.parquet"
        if alt_path.resolve() != self.output_path.resolve():
            df_interpolated.write_parquet(alt_path, compression="zstd")
            print(f"[✓] Salinan arsip disimpan di: {alt_path}")

        elapsed = time.time() - start_time
        print("\n" + "=" * 80)
        print("🎉 INTERPOLASI SPASIAL IDW ORDE 3 SELESAI!")
        print(f"[*] Lokasi Berkas Output : {self.output_path}")
        print(f"[*] Ukuran Berkas        : {self.output_path.stat().st_size / 1e6:.2f} MB")
        print(f"[*] Total Baris          : {len(df_interpolated):,}")
        print(f"[*] Total Tanggal        : {len(unique_dates):,} ({zero_fallback_dates} tanggal tanpa stasiun -> error 0)")
        print(f"[*] Rentang Error (mm)   : Min = {df_interpolated['error_precip_mm'].min():.4f}, Max = {df_interpolated['error_precip_mm'].max():.4f}")
        print(f"[*] Waktu Komputasi      : {elapsed:.2f} detik")
        print("=" * 80)

        return df_interpolated


def main():
    parser = argparse.ArgumentParser(description="IDW Orde 3 Spatial Error Interpolation for S2S Pekalongan")
    parser.add_argument("--obs-file", type=str, default=str(DEFAULT_OBS_RESULT_PATH), help="Path to pekal_result_raw.parquet")
    parser.add_argument("--grid-file", type=str, default=str(DEFAULT_GRID_TARGET_PATH), help="Path to pklg_ch_corrected.parquet")
    parser.add_argument("--output-file", type=str, default=str(DEFAULT_INTERP_OUTPUT_PATH), help="Path to output error_interpolated.parquet")
    parser.add_argument("--power", type=float, default=3.0, help="IDW power exponent (default: 3.0)")

    args = parser.parse_args()

    interpolator = IDWErrorInterpolator(
        obs_result_path=args.obs_file,
        grid_target_path=args.grid_file,
        output_path=args.output_file,
        power=args.power
    )
    interpolator.run_interpolation()


if __name__ == "__main__":
    main()
