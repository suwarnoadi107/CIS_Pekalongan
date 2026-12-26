"""
Module: model_comparator
-------------------------
Modul pembanding versi model Machine Learning Koreksi Suhu Rata-rata (Tavg Bias Correction).
Memindai seluruh folder model \x27TAVG_MODEL_YYYYMM\x27, mengevaluasi setiap versi pada benchmark test set,
menentukan model terbaik, mengelola auto-promotion ke \x27best_model_tavg/\x27,
serta menghasilkan laporan komparasi CSV, plot visualisasi,
dan menghasilkan \x27pekal_result_raw.parquet\x27 serta \x27pklg_tavg_corrected.parquet\x27.
"""

import os
import re
import json
import shutil
import pickle
import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

try:
    from .model_config import (
        DEFAULT_DATA_PATH,
        DEFAULT_PEKAL_RESULT_RAW_PATH,
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_TAVG_CORRECTED_PATH,
        BEST_MODEL_DIR,
        PREDICTORS,
        PREDICTAND,
        COLS_TO_SCALE,
        UNSCALED_COLS,
        TavgDataTransformer,
        TavgPredictorWrapper,
        load_tabular_data,
        resolve_file_path,
        calculate_tavg_metrics,
        MIN_TEMP_C,
        MAX_TEMP_C
    )
except (ImportError, ValueError):
    from model_config import (
        DEFAULT_DATA_PATH,
        DEFAULT_PEKAL_RESULT_RAW_PATH,
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_TAVG_CORRECTED_PATH,
        BEST_MODEL_DIR,
        PREDICTORS,
        PREDICTAND,
        COLS_TO_SCALE,
        UNSCALED_COLS,
        TavgDataTransformer,
        TavgPredictorWrapper,
        load_tabular_data,
        resolve_file_path,
        calculate_tavg_metrics,
        MIN_TEMP_C,
        MAX_TEMP_C
    )


class TavgModelVersionComparator:
    """
    Kelas pembanding seluruh versi model suhu rata-rata (Tavg), penentu model pemenang,
    dan pengelola folder best_model_tavg.
    """

    def __init__(
        self,
        base_models_dir: Optional[str] = None,
        data_path: str = DEFAULT_DATA_PATH,
        best_model_dir: str = BEST_MODEL_DIR,
        predictors: Optional[List[str]] = None,
        target_col: str = PREDICTAND,
        random_state: int = 42
    ):
        self.base_models_dir = os.path.abspath(base_models_dir or os.path.dirname(__file__))
        self.data_path = resolve_file_path(data_path)
        self.best_model_dir = os.path.abspath(best_model_dir)
        self.predictors = list(predictors or PREDICTORS)
        self.target_col = target_col
        self.random_state = random_state

        self.report_csv = os.path.join(self.base_models_dir, "tmin_model_comparison_report.csv")
        self.comparison_plot_png = os.path.join(self.base_models_dir, "tmin_model_version_comparison_plot.png")

        self.df_data: Optional[pl.DataFrame] = None
        self.X_test_df: Optional[pl.DataFrame] = None
        self.y_test: Optional[np.ndarray] = None
        self.mswx_test: Optional[np.ndarray] = None

    def load_benchmark_data(self):
        """Memuat dan membagi benchmark test set 20% yang deterministik."""
        resolved = resolve_file_path(self.data_path)
        print(f"[*] Memuat benchmark dataset dari: {resolved}")
        raw_df = load_tabular_data(resolved)

        t_col = None
        for cand in ["temp_c_min", "AWS Tmin", "temp_min_c", self.target_col, "AWS Tavg", "temp_c"]:
            if cand in raw_df.columns:
                t_col = cand
                break
        if t_col is None:
            raise KeyError(f"Target column {self.target_col} tidak ditemukan dalam {raw_df.columns}")

        exprs = []
        for p in self.predictors:
            if p in raw_df.columns:
                exprs.append(pl.col(p).cast(pl.Float64, strict=False))
            elif p == "mswx_tmin" and "MSWX Tmin" in raw_df.columns:
                exprs.append(pl.col("MSWX Tmin").cast(pl.Float64, strict=False).alias("mswx_tmin"))
            elif p == "mswx_tmin" and "mswx_tavg" in raw_df.columns:
                exprs.append(pl.col("mswx_tavg").cast(pl.Float64, strict=False).alias("mswx_tmin"))
            elif p == "mswx_tavg" and "MSWX Tavg" in raw_df.columns:
                exprs.append(pl.col("MSWX Tavg").cast(pl.Float64, strict=False).alias("mswx_tavg"))
            elif p == "mswx_relhum_pct" and "mswx_rh_corrected" in raw_df.columns:
                exprs.append(pl.col("mswx_rh_corrected").cast(pl.Float64, strict=False).alias("mswx_relhum_pct"))
            elif p == "mswx_relhum_pct" and "MSWX RH" in raw_df.columns:
                exprs.append(pl.col("MSWX RH").cast(pl.Float64, strict=False).alias("mswx_relhum_pct"))
            elif p in ["Longitude", "lon"]:
                if "lon" in raw_df.columns:
                    exprs.append(pl.col("lon").cast(pl.Float64, strict=False).alias("Longitude"))
                else:
                    exprs.append(pl.col("Longitude").cast(pl.Float64, strict=False))
            elif p in ["Latitude", "lat"]:
                if "lat" in raw_df.columns:
                    exprs.append(pl.col("lat").cast(pl.Float64, strict=False).alias("Latitude"))
                else:
                    exprs.append(pl.col("Latitude").cast(pl.Float64, strict=False))
            else:
                exprs.append(pl.lit(0.0, dtype=pl.Float64).alias(p))

        exprs.append(pl.col(t_col).cast(pl.Float64, strict=False).alias(self.target_col))

        for extra in ["ID", "date", "Date"]:
            if extra in raw_df.columns:
                exprs.append(pl.col(extra).cast(pl.Utf8))

        primary_covar = "era5_tmin" if "era5_tmin" in raw_df.columns else ("mswx_tmin" if "mswx_tmin" in raw_df.columns else self.predictors[0])
        clean_df = raw_df.select(exprs).filter(
            pl.col(self.target_col).is_not_null() &
            pl.col(primary_covar).is_not_null() &
            (pl.col(self.target_col) >= MIN_TEMP_C) &
            (pl.col(self.target_col) <= MAX_TEMP_C)
        )
        self.df_data = clean_df

        X_df = clean_df.select(self.predictors)
        y_arr = clean_df[self.target_col].to_numpy()
        mswx_arr = clean_df[primary_covar].to_numpy()

        indices = np.arange(len(clean_df))
        _, test_idx = train_test_split(
            indices, test_size=0.20, random_state=self.random_state, shuffle=True
        )

        self.X_test_df = X_df[test_idx]
        self.y_test = y_arr[test_idx]
        self.mswx_test = mswx_arr[test_idx]

        print(f"[✓] Benchmark test set siap: {len(self.X_test_df)} baris (20% random sample)")

    def scan_available_model_versions(self) -> List[Tuple[str, str]]:
        """Memindai semua folder model TMIN_MODEL_YYYYMM dan best_model_tmin."""
        versions = []
        pattern = re.compile(r"^TMIN_MODEL_(\d{6})$")

        for item in sorted(os.listdir(self.base_models_dir)):
            full_path = os.path.join(self.base_models_dir, item)
            if not os.path.isdir(full_path):
                continue

            pkl_path = os.path.join(full_path, "Ensemble_Tmin_Correction_Model.pkl")
            if not os.path.exists(pkl_path):
                # Cari file pkl apa pun di dalam folder
                cand = [os.path.join(full_path, f) for f in os.listdir(full_path) if f.endswith(".pkl")]
                if cand:
                    pkl_path = cand[0]
                else:
                    continue

            if pattern.match(item):
                versions.append((item, pkl_path))
            elif item == "best_model_tmin":
                versions.append(("best_model_tmin", pkl_path))

        print(f"[*] Ditemukan {len(versions)} versi model Tmin: {[v[0] for v in versions]}")
        return versions

    def compare_and_promote_best_model(self) -> pl.DataFrame:
        """Bandingkan seluruh model, buat laporan, auto-promote pemenang, dan update dataset."""
        if self.X_test_df is None:
            self.load_benchmark_data()

        versions = self.scan_available_model_versions()
        if not versions:
            print("[!] Tidak ada versi model Tavg yang ditemukan untuk dibandingkan.")
            return pl.DataFrame()

        # Evaluasi baseline
        base_metrics = calculate_tavg_metrics(self.y_test, self.mswx_test)

        records = []
        loaded_models: Dict[str, TavgPredictorWrapper] = {}

        print("\n" + "=" * 80)
        print("🏆 PERBANDINGAN PERFORMA VERSI MODEL TAVG PADA BENCHMARK TEST SET")
        print("=" * 80)

        for v_name, pkl_path in versions:
            try:
                with open(pkl_path, "rb") as f:
                    wrapper: TavgPredictorWrapper = pickle.load(f)
                loaded_models[v_name] = wrapper

                pred = wrapper.predict(self.X_test_df)
                m = calculate_tavg_metrics(self.y_test, pred)

                # Improvement dibanding baseline
                rmse_imp = ((base_metrics["rmse"] - m["rmse"]) / base_metrics["rmse"]) * 100
                mae_imp = ((base_metrics["mae"] - m["mae"]) / base_metrics["mae"]) * 100

                records.append({
                    "Version": v_name,
                    "MAE (°C)": m["mae"],
                    "RMSE (°C)": m["rmse"],
                    "R²": m["r2"],
                    "Pearson r (CC)": m["pearson_r"],
                    "MBE (°C)": m["mbe"],
                    "RMSE Imp (%)": round(rmse_imp, 2),
                    "MAE Imp (%)": round(mae_imp, 2),
                    "Model_Path": pkl_path
                })
                print(f"  [✓] {v_name:18s} | RMSE: {m["rmse"]:6.4f}°C | MAE: {m["mae"]:6.4f}°C | R²: {m["r2"]:6.4f} | CC: {m["pearson_r"]:6.4f} | Imp RMSE: {rmse_imp:+.2f}%")

            except Exception as e:
                print(f"  [!] Gagal mengevaluasi versi {v_name}: {e}")

        # Tambahkan baseline ke tabel
        records.append({
            "Version": "BASELINE_ERA5",
            "MAE (°C)": base_metrics["mae"],
            "RMSE (°C)": base_metrics["rmse"],
            "R²": base_metrics["r2"],
            "Pearson r (CC)": base_metrics["pearson_r"],
            "MBE (°C)": base_metrics["mbe"],
            "RMSE Imp (%)": 0.0,
            "MAE Imp (%)": 0.0,
            "Model_Path": "N/A"
        })

        report_df = pl.DataFrame(records).sort("RMSE (°C)")
        report_df.write_csv(self.report_csv)
        print(f"\n[✓] Laporan komparasi model berhasil disimpan di: {self.report_csv}")

        # Tentukan pemenang (abaikan baseline dan folder best_model_tmin/best_model_tavg jika mencari versi periodik)
        candidates = [r for r in records if r["Version"] not in ["BASELINE_ERA5", "BASELINE_MSWX", "best_model_tmin", "best_model_tavg"]]
        if not candidates:
            candidates = [r for r in records if not r["Version"].startswith("BASELINE")]

        winner = min(candidates, key=lambda x: x["RMSE (°C)"])
        winner_name = winner["Version"]
        winner_path = winner["Model_Path"]
        print("\n" + "=" * 80)
        print(f"🥇 MODEL PEMENANG TERBAIK: {winner_name} (RMSE: {winner['RMSE (°C)']:.4f}°C, MAE: {winner['MAE (°C)']:.4f}°C, R²: {winner['R²']:.4f})")
        print("=" * 80)

        # Promosikan ke best_model_tmin
        os.makedirs(self.best_model_dir, exist_ok=True)
        winner_dir = os.path.dirname(winner_path)
        for f in os.listdir(winner_dir):
            src_f = os.path.join(winner_dir, f)
            dst_f = os.path.join(self.best_model_dir, f)
            if os.path.isfile(src_f):
                shutil.copy2(src_f, dst_f)
        print(f"[✓] Model {winner_name} berhasil dipromosikan ke: {self.best_model_dir}")

        # Visualisasi Komparasi Versi
        self._plot_version_comparison(report_df, winner_name)

        # Terapkan model pemenang ke pekal_result_raw dan grid Pekalongan
        winning_wrapper = loaded_models[winner_name]
        self._apply_winning_model(winning_wrapper)

        return report_df

    def _plot_version_comparison(self, report_df: pl.DataFrame, winner_name: str):
        """Plot perbandingan bar chart metrik RMSE & MAE antar versi model."""
        versions = report_df["Version"].to_list()
        rmses = report_df["RMSE (°C)"].to_list()
        maes = report_df["MAE (°C)"].to_list()

        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(versions))
        width = 0.35

        b1 = ax.bar(x - width/2, rmses, width, label="RMSE (°C)", color="#1f77b4", alpha=0.85)
        b2 = ax.bar(x + width/2, maes, width, label="MAE (°C)", color="#ff7f0e", alpha=0.85)

        ax.set_ylabel("Error (°C)", fontweight="bold")
        ax.set_title(f"S2S Pekalongan: Perbandingan Metrik Versi Model Tavg (Pemenang: {winner_name})", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(versions, rotation=25, ha="right", fontweight="bold")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)

        for bar in b1:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
        for bar in b2:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

        plt.tight_layout()
        plt.savefig(self.comparison_plot_png, dpi=200)
        plt.close()
        print(f"[✓] Plot perbandingan versi model disimpan di: {self.comparison_plot_png}")

    def _apply_winning_model(self, wrapper: TavgPredictorWrapper):
        """Terapkan model pemenang ke pekal_result_raw dan grid spasial 2,500 titik."""
        # 1. Dataset Stasiun
        p_target = resolve_file_path(DEFAULT_PEKAL_RESULT_RAW_PATH)
        if not os.path.exists(p_target):
            p_target = self.data_path

        if os.path.exists(p_target):
            print(f"[*] Menerapkan model pemenang ke dataset stasiun: {p_target}")
            df = load_tabular_data(p_target)
            try:
                preds = wrapper.predict(df)
                df_updated = df.with_columns(
                    pl.Series("mswx_tmin_corrected", preds).cast(pl.Float64),
                    pl.Series("mswx_tavg_corrected", preds).cast(pl.Float64)
                )
                for obs_col in ["temp_min_c", "temp_c_min", "AWS Tmin", "temp_c", "AWS Tavg"]:
                    if obs_col in df_updated.columns:
                        err_series = df_updated[obs_col].cast(pl.Float64) - df_updated["mswx_tmin_corrected"]
                        df_updated = df_updated.with_columns(
                            err_series.alias("tmin_err"),
                            err_series.alias("tavg_err")
                        )
                        break

                out_p = Path(p_target)
                df_updated.write_parquet(out_p.with_suffix(".parquet"), compression="zstd")
                df_updated.write_csv(out_p.with_suffix(".csv"))

                # Pastikan pekal_tmin_result_raw juga selalu dibuat/diperbarui
                p_res_tmin = out_p.parent / "pekal_tmin_result_raw.parquet"
                if out_p.resolve() != p_res_tmin.resolve():
                    df_updated.write_parquet(p_res_tmin, compression="zstd")
                    df_updated.write_csv(p_res_tmin.with_suffix(".csv"))
                    print(f"  [✓] Berhasil membuat/memperbarui {p_res_tmin.name} dengan kolom 'mswx_tmin_corrected' & 'tmin_err'.")
                print(f"  [✓] {out_p.name} diperbarui dengan mswx_tmin_corrected & tmin_err.")
            except Exception as e:
                print(f"  [!] Gagal update dataset stasiun: {e}")

        # 2. Grid Pekalongan 2,500 titik
        p_grid = resolve_file_path(DEFAULT_PKLG_GRID_PATH)
        p_out = resolve_file_path(DEFAULT_PKLG_TAVG_CORRECTED_PATH)
        p_out_tmin = Path(p_out).parent / "pklg_tmin_corrected.parquet"
        if os.path.exists(p_grid):
            print(f"[*] Menerapkan model pemenang ke grid 2,500 Pekalongan: {p_grid}")
            df_grid = load_tabular_data(p_grid)
            try:
                preds = wrapper.predict(df_grid)
                df_corrected = df_grid.with_columns(
                    pl.Series("mswx_tmin_corrected", preds).cast(pl.Float64),
                    pl.Series("mswx_tavg_corrected", preds).cast(pl.Float64)
                )
                # Simpan ke pklg_tmin_corrected dan pklg_tavg_corrected
                for out_f in [p_out_tmin, Path(p_out)]:
                    out_f.parent.mkdir(parents=True, exist_ok=True)
                    df_corrected.write_parquet(out_f.with_suffix(".parquet"), compression="zstd")
                    df_corrected.write_csv(out_f.with_suffix(".csv"))
                print(f"  [✓] pklg_tmin_corrected & pklg_tavg_corrected diperbarui ({len(df_corrected)} baris).")
            except Exception as e:
                print(f"  [!] Gagal update grid Pekalongan: {e}")


# Aliases
TminModelVersionComparator = TavgModelVersionComparator

if __name__ == "__main__":
    comparator = TminModelVersionComparator()
    comparator.compare_and_promote_best_model()
