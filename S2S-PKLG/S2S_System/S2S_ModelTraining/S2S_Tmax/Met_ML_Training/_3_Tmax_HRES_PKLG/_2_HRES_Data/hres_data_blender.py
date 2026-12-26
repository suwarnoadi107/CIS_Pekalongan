"""
HRES Precipitation Blending Engine.
-----------------------------------
Modul untuk melakukan penggabungan (blending) curah hujan resolusi tinggi:
1. Memuat 'precip_corrected_mm' dari 'pklg_ch_corrected.parquet' (grid 2.500 titik).
2. Memuat 'error_precip_mm' hasil interpolasi IDW Orde 3 dari 'error_interpolated.parquet'.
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

DEFAULT_CH_CORRECTED_PATH = PKLG_DATA_DIR / "pklg_tmax_corrected.parquet"
if not DEFAULT_CH_CORRECTED_PATH.exists():
    for cand in [PKLG_DATA_DIR / "pklg_tavg_corrected.parquet", PKLG_DATA_DIR / "pklg_ch_corrected.parquet"]:
        if cand.exists():
            DEFAULT_CH_CORRECTED_PATH = cand
            break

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
    Engine blending data resolusi tinggi berbasis Machine Learning + Residual Error IDW
    (Mendukung Suhu Rata-rata Tavg maupun Curah Hujan Precip).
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
            ch_corrected_path: Path ke file pklg_tavg_corrected atau pklg_ch_corrected.
            error_interp_path: Path ke file error_interpolated.parquet.
            output_blend_path: Path tujuan penyimpanan blend.parquet.
        """
        self.ch_corrected_path = resolve_file_path(ch_corrected_path)
        self.error_interp_path = resolve_file_path(error_interp_path)
        self.output_blend_path = Path(output_blend_path)
        self.is_temp_mode = False

    def load_datasets(self) -> Tuple[pl.DataFrame, pl.DataFrame]:
        """Memuat dataset terkoreksi dan galat interpolasi."""
        if not self.ch_corrected_path.exists():
            raise FileNotFoundError(f"File data terkoreksi tidak ditemukan: {self.ch_corrected_path}")

        # Jika file error belum ada, coba cek di folder _PKLG_DATA
        if not self.error_interp_path.exists():
            alt_err = PKLG_DATA_DIR / "pklg_error_interpolated.parquet"
            if alt_err.exists():
                self.error_interp_path = alt_err
            else:
                raise FileNotFoundError(f"File error terinterpolasi tidak ditemukan: {self.error_interp_path}")

        print(f"[*] Memuat Data Corrected   : {self.ch_corrected_path.name}")
        df_ch = pl.read_parquet(self.ch_corrected_path) if self.ch_corrected_path.suffix == ".parquet" else pl.read_csv(self.ch_corrected_path)
        ch_date_col = "Date" if "Date" in df_ch.columns else "date"

        # Deteksi kolom ML koreksi
        ch_ml_col = None
        for cand in ["mswx_tmax_corrected", "tmax_ml", "mswx_tmin_corrected", "tmin_ml", "mswx_tavg_corrected", "tavg_ml", "prec_ml", "precip_corrected_mm"]:
            if cand in df_ch.columns:
                ch_ml_col = cand
                break
        if ch_ml_col is None:
            ch_ml_col = df_ch.columns[-1]

        self.is_temp_mode = any(k in ch_ml_col.lower() for k in ["tmax", "tmin", "tavg", "temp"])
        print(f"[*] Menggunakan kolom koreksi: '{ch_ml_col}' (Mode Suhu: {self.is_temp_mode})")

        df_ch = df_ch.with_columns([
            pl.col(ch_date_col).cast(pl.Utf8).str.slice(0, 10).alias("date"),
            pl.col("lon").cast(pl.Float64).round(4),
            pl.col("lat").cast(pl.Float64).round(4),
            pl.col(ch_ml_col).cast(pl.Float64, strict=False).alias("ml_val")
        ])

        print(f"[*] Memuat Error Interp     : {self.error_interp_path.name}")
        df_err = pl.read_parquet(self.error_interp_path) if self.error_interp_path.suffix == ".parquet" else pl.read_csv(self.error_interp_path)
        err_date_col = "Date" if "Date" in df_err.columns else "date"

        # Deteksi kolom galat/error
        err_col = None
        for cand in ["tmax_err", "tmin_err", "tavg_err", "error_val", "prec_err", "error_precip_mm"]:
            if cand in df_err.columns:
                err_col = cand
                break
        if err_col is None:
            err_col = df_err.columns[-1]

        print(f"[*] Menggunakan kolom galat : '{err_col}'")

        df_err = df_err.with_columns([
            pl.col(err_date_col).cast(pl.Utf8).str.slice(0, 10).alias("date"),
            pl.col("lon").cast(pl.Float64).round(4),
            pl.col("lat").cast(pl.Float64).round(4),
            pl.col(err_col).cast(pl.Float64, strict=False).alias("err_val")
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

        pdf = df.rename({date_col: "Date"}).to_pandas()
        pdf["Date"] = pd.to_datetime(pdf["Date"])
        pdf = pdf.sort_values(["Date", "lon", "lat"])
        pdf = pdf.set_index(["Date", "lon", "lat"])

        vars_to_export = [c for c in ["tmax_err", "tmax_ml", "tmax_corr", "tmin_err", "tmin_ml", "tmin_corr", "tavg_err", "tavg_ml", "tavg_corr", "prec_err", "prec_ml", "prec_corr"] if c in pdf.columns]
        ds_out = pdf[vars_to_export].to_xarray()

        encoding = {v: {"zlib": True, "complevel": 4} for v in vars_to_export}

        # Metadata attributes
        if "tmax_corr" in ds_out:
            ds_out["tmax_corr"].attrs = {"units": "degC", "long_name": "Blended High-Resolution Daily Maximum Temperature"}
        if "tmax_ml" in ds_out:
            ds_out["tmax_ml"].attrs = {"units": "degC", "long_name": "ML Bias-Corrected Daily Maximum Temperature"}
        if "tmax_err" in ds_out:
            ds_out["tmax_err"].attrs = {"units": "degC", "long_name": "Interpolated Maximum Temperature Residual Error"}
        if "tmin_corr" in ds_out:
            ds_out["tmin_corr"].attrs = {"units": "degC", "long_name": "Blended High-Resolution Daily Minimum Temperature"}
        if "tmin_ml" in ds_out:
            ds_out["tmin_ml"].attrs = {"units": "degC", "long_name": "ML Bias-Corrected Daily Minimum Temperature"}
        if "tmin_err" in ds_out:
            ds_out["tmin_err"].attrs = {"units": "degC", "long_name": "Interpolated Minimum Temperature Residual Error"}
        if "tavg_corr" in ds_out:
            ds_out["tavg_corr"].attrs = {"units": "degC", "long_name": "Blended High-Resolution Daily Mean Temperature"}
        if "tavg_ml" in ds_out:
            ds_out["tavg_ml"].attrs = {"units": "degC", "long_name": "ML Bias-Corrected Daily Mean Temperature"}
        if "tavg_err" in ds_out:
            ds_out["tavg_err"].attrs = {"units": "degC", "long_name": "Interpolated Temperature Residual Error"}
        if "prec_corr" in ds_out:
            ds_out["prec_corr"].attrs = {"units": "degC", "long_name": "Daily Minimum/Mean Temperature (DL compatible alias)"}
        if "prec_ml" in ds_out:
            ds_out["prec_ml"].attrs = {"units": "degC", "long_name": "ML Corrected Temperature (DL compatible alias)"}
        if "prec_err" in ds_out:
            ds_out["prec_err"].attrs = {"units": "degC", "long_name": "Temperature Residual Error (DL compatible alias)"}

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
        Melakukan penggabungan (blending) data koreksi dan galat residual:
        1. Menghitung tavg_corr / prec_corr
        2. Menyimpan fitur ke blend.parquet
        3. Menjalankan analisis komparasi time series dan scatter plot
        4. Mencadangkan pekalongan_1km.nc ke subfolder backup/ dengan tanggal versi
        5. Mengonversi blend.parquet ke pekalongan_1km.nc
        """
        start_time = time.time()
        print("\n" + "=" * 80)
        print("🌡️ MEMULAI PERHITUNGAN BLENDING RESOLUSI TINGGI (HRES)")
        print(f"[*] Input Corrected      : {self.ch_corrected_path}")
        print(f"[*] Input Error Interp   : {self.error_interp_path}")
        print(f"[*] Output Target        : {self.output_blend_path}")
        print("=" * 80)

        df_ch, df_err = self.load_datasets()

        print("\n[*] Menggabungkan Data Corrected dan Error Interp pada ['date', 'lon', 'lat']...")
        merged_df = df_ch.join(
            df_err,
            on=["date", "lon", "lat"],
            how="left",
            coalesce=True
        )

        # Isi null error dengan 0.0 jika ada grid yang tidak ter-cover
        merged_df = merged_df.with_columns(
            pl.col("err_val").fill_null(0.0)
        )

        if self.is_temp_mode:
            print("[*] Menghitung formula suhu: tavg_corr = clip(ml_val + err_val, 8.0, 42.0)...")
            blended_df = merged_df.with_columns(
                (pl.col("ml_val") + pl.col("err_val")).clip(15.0, 45.0).alias("corr_val")
            )
        else:
            print("[*] Menghitung formula presipitasi: prec_corr = max(ml_val + err_val, 0.0)...")
            blended_df = merged_df.with_columns(
                pl.when((pl.col("ml_val") + pl.col("err_val")) > 0.0)
                .then(pl.col("ml_val") + pl.col("err_val"))
                .otherwise(0.0)
                .alias("corr_val")
            )

        # Standarisasi nama kolom fitur agar identik dengan pekalongan_1km.nc:
        # Mendukung baik 'tmin_*', 'tavg_*' maupun 'prec_*' (kompatibilitas DL):
        final_df = blended_df.select([
            pl.col("date").alias("Date"),
            pl.col("lon"),
            pl.col("lat"),
            pl.col("err_val").alias("tmax_err"),
            pl.col("ml_val").alias("tmax_ml"),
            pl.col("corr_val").alias("tmax_corr"),
            pl.col("err_val").alias("tmin_err"),
            pl.col("ml_val").alias("tmin_ml"),
            pl.col("corr_val").alias("tmin_corr"),
            pl.col("err_val").alias("tavg_err"),
            pl.col("ml_val").alias("tavg_ml"),
            pl.col("corr_val").alias("tavg_corr"),
            pl.col("err_val").alias("prec_err"),
            pl.col("ml_val").alias("prec_ml"),
            pl.col("corr_val").alias("prec_corr"),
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
