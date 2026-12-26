"""
HRES Precipitation Blending Engine.
-----------------------------------
Modul untuk melakukan penggabungan (blending) curah hujan resolusi tinggi:
1. Memuat 'precip_corrected_mm' dari 'pklg_ch_corrected.parquet' (grid 2.500 titik).
2. Memuat 'error_precip_mm' hasil interpolasi IDW Orde 1 (skema terbaik) dari 'error_interpolated.parquet'.
3. Menggabungkan kedua fitur pada ['date', 'lon', 'lat'].
4. Melakukan perhitungan:
      blend_precip_mm = max(precip_corrected_mm + error_precip_mm, 0.0)
5. Menyelaraskan nama kolom feature agar identik dengan 'pekalongan_1km.nc':
      - Date       : tanggal (YYYY-MM-DD)
      - lon, lat   : koordinat spasial
      - prec_err   : error_precip_mm (galat residual interpolasi IDW)
      - prec_ml    : precip_corrected_mm (curah hujan koreksi ML)
      - prec_corr  : blend_precip_mm (curah hujan final hasil blending)
6. Menyimpan hasilnya sebagai Apache Parquet di '_DATASET_NEW/_PKLG_DATA/blend.parquet'.
7. Menjalankan analisis komparasi time series dan scatter plot (10 titik acak).
8. Mencadangkan 'pekalongan_1km.nc' lama ke subfolder 'backup/' dengan prefix tanggal versi.
9. Mengonversi 'blend.parquet' menjadi format NetCDF4 'pekalongan_1km.nc'.
"""

import os
import sys
import shutil
import argparse
import time
from pathlib import Path
from typing import Optional, Union, Tuple, List, Dict

import numpy as np
import pandas as pd
import polars as pl
import xarray as xr

# Path resolution
CURRENT_DIR = Path(__file__).resolve().parent
MODULE_DIR = CURRENT_DIR.parent
MET_ML_DIR = MODULE_DIR.parent

DATASET_NEW_DIR = MET_ML_DIR / "_DATASET_NEW"
PKLG_DATA_DIR = DATASET_NEW_DIR / "_PKLG_DATA"
ERROR_INTERP_DIR = MODULE_DIR / "_1_Error_Interpolation"

DEFAULT_CH_CORRECTED_PATH = PKLG_DATA_DIR / "pklg_ch_corrected.parquet"
DEFAULT_ERROR_INTERP_PATH = ERROR_INTERP_DIR / "error_interpolated.parquet"
DEFAULT_BLEND_OUTPUT_PATH = PKLG_DATA_DIR / "blend.parquet"
DEFAULT_NC_OUTPUT_PATH = PKLG_DATA_DIR / "pekalongan_1km.nc"

try:
    from .hres_analysis import run_comparative_analysis, HRESComparativeAnalyzer
except (ImportError, ValueError):
    from hres_analysis import run_comparative_analysis, HRESComparativeAnalyzer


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


class HRESDataBlender:
    """
    Engine blending curah hujan resolusi tinggi berbasis Machine Learning + Residual Error IDW.
    """

    def __init__(
        self,
        ch_corrected_path: Union[str, Path] = DEFAULT_CH_CORRECTED_PATH,
        error_interp_path: Union[str, Path] = DEFAULT_ERROR_INTERP_PATH,
        output_blend_path: Union[str, Path] = DEFAULT_BLEND_OUTPUT_PATH
    ):
        """
        Inisialisasi HRES Data Blender.

        Parameters:
            ch_corrected_path: Path ke file pklg_ch_corrected.parquet.
            error_interp_path: Path ke file error_interpolated.parquet.
            output_blend_path: Path tujuan penyimpanan blend.parquet.
        """
        self.ch_corrected_path = resolve_file_path(ch_corrected_path)
        self.error_interp_path = resolve_file_path(error_interp_path)
        self.output_blend_path = Path(output_blend_path)

    def load_datasets(self) -> Tuple[pl.DataFrame, pl.DataFrame]:
        """Memuat dataset curah hujan terkoreksi dan galat interpolasi."""
        if not self.ch_corrected_path.exists():
            raise FileNotFoundError(f"File curah hujan terkoreksi tidak ditemukan: {self.ch_corrected_path}")

        # Jika file error belum ada, coba cek di folder _PKLG_DATA
        if not self.error_interp_path.exists():
            alt_err = PKLG_DATA_DIR / "pklg_error_interpolated.parquet"
            if alt_err.exists():
                self.error_interp_path = alt_err
            else:
                raise FileNotFoundError(f"File error terinterpolasi tidak ditemukan: {self.error_interp_path}")

        print(f"[*] Memuat CH Corrected   : {self.ch_corrected_path.name}")
        df_ch = pl.read_parquet(self.ch_corrected_path) if self.ch_corrected_path.suffix == ".parquet" else pl.read_csv(self.ch_corrected_path)
        ch_date_col = "Date" if "Date" in df_ch.columns else "date"
        ch_prec_col = "prec_ml" if "prec_ml" in df_ch.columns else "precip_corrected_mm"

        df_ch = df_ch.with_columns([
            pl.col(ch_date_col).cast(pl.Utf8).str.slice(0, 10).alias("date"),
            pl.col("lon").cast(pl.Float64).round(4),
            pl.col("lat").cast(pl.Float64).round(4),
            pl.col(ch_prec_col).cast(pl.Float64, strict=False).alias("precip_corrected_mm")
        ])

        print(f"[*] Memuat Error Interp    : {self.error_interp_path.name}")
        df_err = pl.read_parquet(self.error_interp_path) if self.error_interp_path.suffix == ".parquet" else pl.read_csv(self.error_interp_path)
        err_date_col = "Date" if "Date" in df_err.columns else "date"
        err_prec_col = "prec_err" if "prec_err" in df_err.columns else "error_precip_mm"

        df_err = df_err.with_columns([
            pl.col(err_date_col).cast(pl.Utf8).str.slice(0, 10).alias("date"),
            pl.col("lon").cast(pl.Float64).round(4),
            pl.col("lat").cast(pl.Float64).round(4),
            pl.col(err_prec_col).cast(pl.Float64, strict=False).alias("error_precip_mm")
        ])

        return df_ch, df_err

    def backup_existing_netcdf(self, backup_subfolder: str = "backup") -> Optional[Path]:
        """
        Mencadangkan berkas NetCDF 'pekalongan_1km.nc' yang ada di _PKLG_DATA
        ke dalam subfolder dengan penambahan tanggal versi pada awal nama berkas.
        """
        nc_path = PKLG_DATA_DIR / "pekalongan_1km.nc"
        if not nc_path.exists():
            print(f"[!] Berkas NetCDF tidak ditemukan di: {nc_path}. Melewati pencadangan.")
            return None

        # Dapatkan tanggal versi dari koordinat Date di NetCDF lama
        try:
            ds_curr = xr.open_dataset(nc_path)
            date_vals = ds_curr["Date"].values
            version_tag = pd.to_datetime(date_vals.max()).strftime("%Y%m%d")
            ds_curr.close()
        except Exception:
            version_tag = time.strftime("%Y%m%d")

        backup_dir = nc_path.parent / backup_subfolder
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_file = backup_dir / f"{version_tag}_{nc_path.name}"

        print(f"\n" + "=" * 80)
        print("💾 PENCADANGAN BERKAS NETCDF LAMA (V0)")
        print(f"[*] Berkas Sumber     : {nc_path}")
        print(f"[*] Subfolder Backup  : {backup_dir.name}/")
        print(f"[*] Berkas Cadangan   : {backup_file.name} (Versi: {version_tag})")
        print("=" * 80)

        shutil.copy2(nc_path, backup_file)
        print(f"[✓] Berkas asli berhasil dicadangkan ke: {backup_file} ({backup_file.stat().st_size / 1e6:.2f} MB)")
        return backup_file

    def convert_blend_to_netcdf(
        self,
        blend_parquet_path: Optional[Union[str, Path]] = None,
        output_nc_path: Optional[Union[str, Path]] = None
    ) -> Path:
        """
        Mengonversi blend.parquet menjadi format NetCDF (pekalongan_1km.nc)
        dengan struktur dimensi ('Date', 'lon', 'lat') dan variabel ['prec_err', 'prec_ml', 'prec_corr'].
        """
        pq_path = Path(blend_parquet_path or self.output_blend_path)
        nc_out = Path(output_nc_path or DEFAULT_NC_OUTPUT_PATH)

        if not pq_path.exists():
            raise FileNotFoundError(f"Berkas blend.parquet tidak ditemukan di: {pq_path}")

        print(f"\n" + "=" * 80)
        print("🌐 KONVERSI blend.parquet MENJADI pekalongan_1km.nc (NetCDF4)")
        print(f"[*] Input Parquet     : {pq_path}")
        print(f"[*] Output NetCDF     : {nc_out}")
        print("=" * 80)

        df = pl.read_parquet(pq_path)
        date_col = "Date" if "Date" in df.columns else "date"
        corr_col = "prec_corr" if "prec_corr" in df.columns else "blend_precip_mm"
        ml_col = "prec_ml" if "prec_ml" in df.columns else "precip_corrected_mm"
        err_col = "prec_err" if "prec_err" in df.columns else "error_precip_mm"

        pdf = df.rename({
            date_col: "Date",
            corr_col: "prec_corr",
            ml_col: "prec_ml",
            err_col: "prec_err"
        }).to_pandas()

        pdf["Date"] = pd.to_datetime(pdf["Date"])
        pdf = pdf.sort_values(["Date", "lon", "lat"])
        pdf = pdf.set_index(["Date", "lon", "lat"])

        ds_out = pdf[["prec_err", "prec_ml", "prec_corr"]].to_xarray()

        encoding = {
            "prec_err": {"zlib": True, "complevel": 4},
            "prec_ml": {"zlib": True, "complevel": 4},
            "prec_corr": {"zlib": True, "complevel": 4}
        }

        nc_out.parent.mkdir(parents=True, exist_ok=True)
        ds_out.to_netcdf(nc_out, encoding=encoding)

        print(f"[✓] Berkas NetCDF berhasil dibuat: {nc_out} ({nc_out.stat().st_size / 1e6:.2f} MB)")
        print(f"    - Dimensi        : Date={ds_out.sizes['Date']}, lon={ds_out.sizes['lon']}, lat={ds_out.sizes['lat']}")
        print(f"    - Rentang Tanggal: {str(ds_out['Date'].values[0])[:10]} s/d {str(ds_out['Date'].values[-1])[:10]}")
        print(f"    - Variabel Data  : {list(ds_out.data_vars.keys())}")
        return nc_out

    def blend(
        self,
        run_analysis: bool = True,
        backup_and_convert_nc: bool = True,
        backup_subfolder: str = "backup",
        num_points: int = 10,
        seed: int = 42
    ) -> pl.DataFrame:
        """
        Melakukan penggabungan (blending) curah hujan dan galat residual:
        1. Menghitung prec_corr = max(prec_ml + prec_err, 0.0)
        2. Menyimpan fitur dengan nama identik pekalongan_1km.nc ke blend.parquet
        3. Menjalankan analisis komparasi time series dan scatter plot
        4. Mencadangkan pekalongan_1km.nc ke subfolder backup/ dengan tanggal versi
        5. Mengonversi blend.parquet ke pekalongan_1km.nc
        """
        start_time = time.time()
        print("\n" + "=" * 80)
        print("🌧️ MEMULAI PERHITUNGAN BLENDING CURAH HUJAN RESOLUSI TINGGI (HRES)")
        print(f"[*] Input CH Corrected   : {self.ch_corrected_path}")
        print(f"[*] Input Error Interp   : {self.error_interp_path}")
        print(f"[*] Output Target        : {self.output_blend_path}")
        print("=" * 80)

        df_ch, df_err = self.load_datasets()

        print("\n[*] Menggabungkan CH Corrected dan Error Interp pada ['date', 'lon', 'lat']...")
        merged_df = df_ch.join(
            df_err,
            on=["date", "lon", "lat"],
            how="left",
            coalesce=True
        )

        # Isi null error dengan 0.0 jika ada grid yang tidak ter-cover
        merged_df = merged_df.with_columns(
            pl.col("error_precip_mm").fill_null(0.0)
        )

        print("[*] Menghitung formula: prec_corr = max(precip_corrected_mm + error_precip_mm, 0.0)...")
        blended_df = merged_df.with_columns(
            pl.when((pl.col("precip_corrected_mm") + pl.col("error_precip_mm")) > 0.0)
            .then(pl.col("precip_corrected_mm") + pl.col("error_precip_mm"))
            .otherwise(0.0)
            .alias("prec_corr")
        )

        # Standarisasi nama kolom fitur agar identik dengan pekalongan_1km.nc:
        # ['Date', 'lon', 'lat', 'prec_err', 'prec_ml', 'prec_corr']
        final_df = blended_df.select([
            pl.col("date").alias("Date"),
            pl.col("lon"),
            pl.col("lat"),
            pl.col("error_precip_mm").alias("prec_err"),
            pl.col("precip_corrected_mm").alias("prec_ml"),
            pl.col("prec_corr")
        ]).sort(["Date", "lon", "lat"])

        # Simpan ke tujuan blend.parquet di _PKLG_DATA
        os.makedirs(self.output_blend_path.parent, exist_ok=True)
        final_df.write_parquet(self.output_blend_path, compression="zstd")

        # Simpan salinan lokal di folder _2_HRES_Data/ jika lokasi berbeda
        local_blend_path = CURRENT_DIR / "blend.parquet"
        if local_blend_path.resolve() != self.output_blend_path.resolve():
            final_df.write_parquet(local_blend_path, compression="zstd")
            print(f"[✓] Salinan lokal disimpan di: {local_blend_path}")

        elapsed = time.time() - start_time
        print("\n" + "=" * 80)
        print("🎉 PERHITUNGAN BLENDING CURAH HUJAN HRES BERHASIL!")
        print(f"[*] Berkas Parquet Utama : {self.output_blend_path}")
        print(f"[*] Ukuran Berkas        : {self.output_blend_path.stat().st_size / 1e6:.2f} MB")
        print(f"[*] Total Baris          : {len(final_df):,}")
        print(f"[*] Total Tanggal        : {final_df['Date'].n_unique():,}")
        print(f"[*] Kolom Fitur Baru     : {final_df.columns} (Identik pekalongan_1km.nc)")
        print(f"[*] Ringkasan Statistik  :")
        print(f"    - prec_ml   (ML CH)  : Min = {final_df['prec_ml'].min():.4f}, Max = {final_df['prec_ml'].max():.4f}, Mean = {final_df['prec_ml'].mean():.4f}")
        print(f"    - prec_err  (Residual): Min = {final_df['prec_err'].min():.4f}, Max = {final_df['prec_err'].max():.4f}, Mean = {final_df['prec_err'].mean():.4f}")
        print(f"    - prec_corr (Blended): Min = {final_df['prec_corr'].min():.4f}, Max = {final_df['prec_corr'].max():.4f}, Mean = {final_df['prec_corr'].mean():.4f}")
        print(f"[*] Waktu Komputasi      : {elapsed:.2f} detik")
        print("=" * 80)

        # 1. Jalankan analisis komparatif time series dan scatter plot (10 titik acak)
        # Dilakukan sebelum NetCDF lama dicadangkan dan diperbarui
        if run_analysis:
            try:
                print("\n[*] Menjalankan analisis komparatif otomatis terhadap pekalongan_1km.nc...")
                run_comparative_analysis(
                    blend_path=self.output_blend_path,
                    output_dir=CURRENT_DIR / "analysis",
                    num_points=num_points,
                    seed=seed
                )
            except Exception as e:
                print(f"[!] Catatan: Analisis komparasi tidak dapat dijalankan: {e}")

        # 2. Cadangkan berkas NetCDF lama dan konversi blend.parquet ke pekalongan_1km.nc baru
        if backup_and_convert_nc:
            self.backup_existing_netcdf(backup_subfolder=backup_subfolder)
            self.convert_blend_to_netcdf()

        return final_df


def main():
    parser = argparse.ArgumentParser(description="HRES Precipitation Blending Engine")
    parser.add_argument("--ch-file", type=str, default=str(DEFAULT_CH_CORRECTED_PATH), help="Path to pklg_ch_corrected.parquet")
    parser.add_argument("--err-file", type=str, default=str(DEFAULT_ERROR_INTERP_PATH), help="Path to error_interpolated.parquet")
    parser.add_argument("--output-file", type=str, default=str(DEFAULT_BLEND_OUTPUT_PATH), help="Path to output blend.parquet")
    parser.add_argument("--skip-analysis", action="store_true", help="Lewati pembuatan plot analisis time series & scatter")
    parser.add_argument("--skip-nc", action="store_true", help="Lewati pencadangan dan konversi ke pekalongan_1km.nc")
    parser.add_argument("--backup-folder", type=str, default="backup", help="Nama subfolder cadangan (default: backup)")
    parser.add_argument("--analysis-points", type=int, default=10, help="Jumlah titik sampel acak untuk analisis (default: 10)")
    parser.add_argument("--seed", type=int, default=42, help="Seed random untuk analisis (default: 42)")

    args = parser.parse_args()

    blender = HRESDataBlender(
        ch_corrected_path=args.ch_file,
        error_interp_path=args.err_file,
        output_blend_path=args.output_file
    )
    blender.blend(
        run_analysis=not args.skip_analysis,
        backup_and_convert_nc=not args.skip_nc,
        backup_subfolder=args.backup_folder,
        num_points=args.analysis_points,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
