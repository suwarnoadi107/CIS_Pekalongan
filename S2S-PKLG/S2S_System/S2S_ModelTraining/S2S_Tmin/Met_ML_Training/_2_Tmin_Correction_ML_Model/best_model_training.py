"""
Module: best_model_training
---------------------------
Modul ini memuat model ensemble terbaik yang telah terpilih (TavgPredictorWrapper),
melakukan evaluasi performa komprehensif pada data latih, data uji (80/20 random split), dan data keseluruhan,
memvisualisasikan hasil diagnostik regresi suhu (Scatter Plot 1:1, Baseline comparison, Residuals, Sample Time Series),
serta menghasilkan dataset \x27pekal_result_raw.parquet\x27 dan \x27pklg_tavg_corrected.parquet\x27
dengan kolom baru \x27mswx_tavg_corrected\x27 dan \x27tavg_err\x27.
"""

import os
import pickle
from pathlib import Path
import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from typing import Optional, List, Dict, Any

try:
    from .model_config import (
        MODEL_RESULT_FOLDER,
        DEFAULT_DATA_PATH,
        DEFAULT_PEKAL_RESULT_RAW_PATH,
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_TAVG_CORRECTED_PATH,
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
    from .base_model_selection import TavgModelSelector
except (ImportError, ValueError):
    from model_config import (
        MODEL_RESULT_FOLDER,
        DEFAULT_DATA_PATH,
        DEFAULT_PEKAL_RESULT_RAW_PATH,
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_TAVG_CORRECTED_PATH,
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
    from base_model_selection import TavgModelSelector


class TavgModelFullTrain:
    """
    Kelas untuk memuat model koreksi suhu rata-rata (Tavg) terpilih, melakukan evaluasi metrik,
    menghasilkan plot diagnostik, serta menerapkan model ke dataset target
    (pekal_result_raw.parquet dan pklg_tavg_corrected.parquet).
    """

    def __init__(
        self,
        data_path: str = DEFAULT_DATA_PATH,
        model_result_path: str = MODEL_RESULT_FOLDER,
        predictors: Optional[List[str]] = None,
        target_col: str = PREDICTAND,
        random_state: int = 42
    ):
        self.data_path = resolve_file_path(data_path)
        self.model_result_path = os.path.abspath(model_result_path)
        self.predictors = list(predictors or PREDICTORS)
        self.target_col = target_col
        self.random_state = random_state

        self.model_pickle_path = os.path.join(
            self.model_result_path, "Ensemble_Tmin_Correction_Model.pkl"
        )
        self.eval_output_csv = os.path.join(
            self.model_result_path, "TMIN_Correction_evaluasi_model.csv"
        )
        self.plot_output_png = os.path.join(
            self.model_result_path, "TMIN_Correction_evaluation_plot.png"
        )

        self.df_data: Optional[pl.DataFrame] = None
        self.wrapper: Optional[TavgPredictorWrapper] = None

    def load_data(self) -> pl.DataFrame:
        """Memuat data bersih menggunakan Polars."""
        resolved = resolve_file_path(self.data_path)
        if not os.path.exists(resolved):
            raise FileNotFoundError(f"Dataset tidak ditemukan: {self.data_path}")

        raw_df = load_tabular_data(resolved)

        # Standarisasi kolom target
        t_col = None
        for cand in ["temp_c_min", "AWS Tmin", "temp_min_c", self.target_col, "AWS Tavg", "temp_c", "AWS_Tavg", "temp"]:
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
        return clean_df

    def load_or_train_model(self) -> TavgPredictorWrapper:
        """Muat model dari berkas pickle atau latih baru jika belum ada."""
        if os.path.exists(self.model_pickle_path):
            print(f"[*] Memuat model ensemble Tavg dari: {self.model_pickle_path}")
            with open(self.model_pickle_path, "rb") as f:
                self.wrapper = pickle.load(f)
            return self.wrapper

        print("[!] Model pickle tidak ditemukan. Menjalankan seleksi model terlebih dahulu...")
        selector = TavgModelSelector(
            data_path=self.data_path,
            model_result_path=self.model_result_path,
            predictors=self.predictors,
            target_col=self.target_col,
            random_state=self.random_state
        )
        self.wrapper = selector.run_model_selection()
        return self.wrapper

    def evaluate_and_plot(self) -> pl.DataFrame:
        """Evaluasi komprehensif, simpan metrik ke CSV, dan buat plot visualisasi."""
        if self.df_data is None:
            self.load_data()
        if self.wrapper is None:
            self.load_or_train_model()

        X_df = self.df_data.select(self.predictors)
        y_all = self.df_data[self.target_col].to_numpy()
        primary_col = "era5_tmin" if "era5_tmin" in self.df_data.columns else ("mswx_tmin" if "mswx_tmin" in self.df_data.columns else ("mswx_tavg" if "mswx_tavg" in self.df_data.columns else self.predictors[0]))
        mswx_all = self.df_data[primary_col].to_numpy()

        indices = np.arange(len(self.df_data))
        train_idx, test_idx = train_test_split(
            indices, test_size=0.20, random_state=self.random_state, shuffle=True
        )

        X_train = X_df[train_idx]
        y_train = y_all[train_idx]
        mswx_train = mswx_all[train_idx]

        X_test = X_df[test_idx]
        y_test = y_all[test_idx]
        mswx_test = mswx_all[test_idx]

        # Prediksi
        pred_train = self.wrapper.predict(X_train)
        pred_test = self.wrapper.predict(X_test)
        pred_all = self.wrapper.predict(X_df)

        m_tr = calculate_tavg_metrics(y_train, pred_train)
        m_te = calculate_tavg_metrics(y_test, pred_test)
        m_al = calculate_tavg_metrics(y_all, pred_all)

        m_base_tr = calculate_tavg_metrics(y_train, mswx_train)
        m_base_te = calculate_tavg_metrics(y_test, mswx_test)
        m_base_al = calculate_tavg_metrics(y_all, mswx_all)

        eval_records = [
            {"Subset": "Train (80%)", "Model": "Ensemble ML (Tavg)", **m_tr},
            {"Subset": "Train (80%)", "Model": "Baseline (MSWX Raw)", **m_base_tr},
            {"Subset": "Test (20%)", "Model": "Ensemble ML (Tavg)", **m_te},
            {"Subset": "Test (20%)", "Model": "Baseline (MSWX Raw)", **m_base_te},
            {"Subset": "All Data", "Model": "Ensemble ML (Tavg)", **m_al},
            {"Subset": "All Data", "Model": "Baseline (MSWX Raw)", **m_base_al},
        ]

        eval_df = pl.DataFrame(eval_records)
        eval_df.write_csv(self.eval_output_csv)
        print(f"[✓] Laporan evaluasi model disimpan di: {self.eval_output_csv}")
        print("\n" + "=" * 70)
        print("🎯 RINGKASAN EVALUASI PERFORMA KOREKSI BIAS TAVG:")
        print("=" * 70)
        print(eval_df)
        print("=" * 70)

        # Plotting 4 panel
        fig, axes = plt.subplots(2, 2, figsize=(14, 11))
        fig.suptitle("S2S Pekalongan: Evaluasi Koreksi Suhu Rata-rata (Tavg ML Bias Correction)", fontsize=14, fontweight="bold")

        # 1. Scatter Plot Test Set
        ax1 = axes[0, 0]
        ax1.scatter(y_test, pred_test, alpha=0.35, edgecolors="none", color="#1f77b4", s=20, label="Prediksi ML")
        min_v = min(y_test.min(), pred_test.min()) - 1
        max_v = max(y_test.max(), pred_test.max()) + 1
        ax1.plot([min_v, max_v], [min_v, max_v], "r--", lw=1.5, label="Garis 1:1 Ideal")
        ax1.set_xlabel("Suhu Observasi AWS (°C)", fontweight="bold")
        ax1.set_ylabel("Suhu Terkoreksi ML (°C)", fontweight="bold")
        ax1.set_title(f"Test Set (N={len(y_test)}): RMSE={m_te["rmse"]:.3f}°C, R²={m_te["r2"]:.3f}, CC={m_te["pearson_r"]:.3f}")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # 2. Perbandingan Boxplot / Distribusi
        ax2 = axes[0, 1]
        diff_base = mswx_test - y_test
        diff_ml = pred_test - y_test
        ax2.boxplot([diff_base, diff_ml], tick_labels=["Baseline MSWX Error", "ML Corrected Error"], patch_artist=True,
                    boxprops=dict(facecolor="#aec7e8", color="#1f77b4"),
                    medianprops=dict(color="red", lw=2))
        ax2.axhline(0, color="k", linestyle="--", alpha=0.7)
        ax2.set_ylabel("Error Residual (°C)", fontweight="bold")
        ax2.set_title(f"Distribusi Residual Test Set (MAE Baseline: {m_base_te["mae"]:.3f}°C -> ML: {m_te["mae"]:.3f}°C)")
        ax2.grid(True, alpha=0.3)

        # 3. Histogram Residual ML
        ax3 = axes[1, 0]
        ax3.hist(diff_ml, bins=40, color="#2ca02c", alpha=0.7, edgecolor="black", density=True)
        ax3.axvline(0, color="red", linestyle="--", lw=1.5, label="Residual = 0")
        ax3.axvline(float(np.mean(diff_ml)), color="blue", linestyle=":", lw=1.5, label=f"MBE = {m_te["mbe"]:.3f}°C")
        ax3.set_xlabel("Residual (Prediksi - Observasi) [°C]", fontweight="bold")
        ax3.set_ylabel("Densitas Frekuensi", fontweight="bold")
        ax3.set_title(f"Karakteristik Residual ML (Mean: {m_te["mbe"]:.3f}°C, Std: {np.std(diff_ml):.3f}°C)")
        ax3.grid(True, alpha=0.3)
        ax3.legend()

        # 4. Sample Time Series pada 1 stasiun (misal stasiun pertama)
        ax4 = axes[1, 1]
        st_id = self.df_data["ID"][0] if "ID" in self.df_data.columns else "Sample"
        if "ID" in self.df_data.columns:
            st_mask = (self.df_data["ID"] == st_id).to_numpy()
            st_obs = y_all[st_mask][:60]
            st_pred = pred_all[st_mask][:60]
            st_base = mswx_all[st_mask][:60]
            steps = np.arange(len(st_obs))
            ax4.plot(steps, st_obs, "k-o", ms=4, lw=1.5, label=f"AWS Obs ({st_id})")
            ax4.plot(steps, st_base, "b--", alpha=0.7, label="Baseline MSWX")
            ax4.plot(steps, st_pred, "r-", lw=1.8, label="ML Corrected")
            ax4.set_xlabel("Langkah Waktu (Hari)", fontweight="bold")
            ax4.set_ylabel("Suhu Rata-rata (°C)", fontweight="bold")
            ax4.set_title(f"Contoh Time Series: Stasiun {st_id}")
            ax4.grid(True, alpha=0.3)
            ax4.legend(loc="lower right")
        else:
            ax4.scatter(y_test, diff_ml, alpha=0.35, color="purple")
            ax4.axhline(0, color="red", linestyle="--")
            ax4.set_xlabel("Suhu Observasi AWS (°C)")
            ax4.set_ylabel("Residual (°C)")
            ax4.set_title("Residual vs Observasi")
            ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.plot_output_png, dpi=200)
        plt.close()
        print(f"[✓] Plot diagnostik evaluasi berhasil disimpan di: {self.plot_output_png}")

        # Terapkan model ke dataset target
        self.apply_to_pekal_raw()
        self.apply_to_pklg_grid()

        return eval_df

    def apply_to_pekal_raw(self, target_path: Optional[str] = None):
        """Terapkan model ke pekal_result_raw / pekal_tavg_raw untuk menambahkan mswx_tavg_corrected & tavg_err."""
        p_target = resolve_file_path(target_path or DEFAULT_PEKAL_RESULT_RAW_PATH)
        if not os.path.exists(p_target):
            # Fallback ke dataset latih
            p_target = self.data_path

        if not os.path.exists(p_target):
            print(f"[!] Target pekal_result tidak ditemukan di: {p_target}")
            return

        print(f"[*] Menerapkan model Tmin ke dataset stasiun: {p_target}")
        df = load_tabular_data(p_target)
        try:
            preds = self.wrapper.predict(df)
            df_updated = df.with_columns(
                pl.Series("mswx_tmin_corrected", preds).cast(pl.Float64),
                pl.Series("mswx_tavg_corrected", preds).cast(pl.Float64)
            )
            # Hitung error residual jika kolom suhu observasi tersedia
            for obs_col in ["temp_min_c", "temp_c_min", "AWS Tmin", "temp_c", "AWS Tavg"]:
                if obs_col in df_updated.columns:
                    err_series = df_updated[obs_col].cast(pl.Float64) - df_updated["mswx_tmin_corrected"]
                    df_updated = df_updated.with_columns(
                        err_series.alias("tmin_err"),
                        err_series.alias("tavg_err")
                    )
                    break

            # Simpan baik Parquet maupun CSV
            out_p = Path(p_target)
            if out_p.suffix == ".parquet" or out_p.with_suffix(".parquet").exists():
                df_updated.write_parquet(out_p.with_suffix(".parquet"), compression="zstd")
            df_updated.write_csv(out_p.with_suffix(".csv"))
            
            # Pastikan pekal_tmin_result_raw juga selalu dibuat/diperbarui
            p_res_tmin = out_p.parent / "pekal_tmin_result_raw.parquet"
            if out_p.resolve() != p_res_tmin.resolve():
                df_updated.write_parquet(p_res_tmin, compression="zstd")
                df_updated.write_csv(p_res_tmin.with_suffix(".csv"))
                print(f"[✓] Berhasil membuat {p_res_tmin.name} dengan kolom 'mswx_tmin_corrected' dan 'tmin_err'.")
            print(f"[✓] Berhasil memperbarui {out_p.name} dengan kolom 'mswx_tmin_corrected' dan 'tmin_err'.")
        except Exception as e:
            print(f"[!] Gagal menerapkan model ke {p_target}: {e}")

    def apply_to_pklg_grid(self, grid_path: Optional[str] = None, output_path: Optional[str] = None):
        """Terapkan model ke 2,500 grid Pekalongan dan simpan sebagai pklg_tmin_corrected.parquet & pklg_tavg_corrected.parquet."""
        p_grid = resolve_file_path(grid_path or DEFAULT_PKLG_GRID_PATH)
        p_out = resolve_file_path(output_path or DEFAULT_PKLG_TAVG_CORRECTED_PATH)
        p_out_tmin = Path(p_out).parent / "pklg_tmin_corrected.parquet"

        if not os.path.exists(p_grid):
            print(f"[!] File grid spasial tidak ditemukan di: {p_grid}. Melewati pklg_tmin_corrected.")
            return

        print(f"[*] Menerapkan model Tmin ke 2,500 grid Pekalongan: {p_grid}")
        df_grid = load_tabular_data(p_grid)
        try:
            preds = self.wrapper.predict(df_grid)
            df_corrected = df_grid.with_columns(
                pl.Series("mswx_tmin_corrected", preds).cast(pl.Float64),
                pl.Series("mswx_tavg_corrected", preds).cast(pl.Float64)
            )

            for out_f in [p_out_tmin, Path(p_out)]:
                out_f.parent.mkdir(parents=True, exist_ok=True)
                df_corrected.write_parquet(out_f.with_suffix(".parquet"), compression="zstd")
                df_corrected.write_csv(out_f.with_suffix(".csv"))
            print(f"[✓] Berhasil menyimpan pklg_tmin_corrected & pklg_tavg_corrected: {len(df_corrected)} baris grid.")
        except Exception as e:
            print(f"[!] Gagal menerapkan model ke grid Pekalongan: {e}")


# Aliases
TminModelFullTrain = TavgModelFullTrain

if __name__ == "__main__":
    trainer = TminModelFullTrain()
    trainer.evaluate_and_plot()
