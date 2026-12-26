"""
Module: best_model_training
---------------------------
Modul ini bertanggung jawab untuk memuat model ensemble terbaik yang telah terpilih,
melakukan evaluasi performa komprehensif pada data latih, data uji (80/20 random split), dan data keseluruhan,
memvisualisasikan hasil perbandingan observasi vs prediksi koreksi bias RH,
serta menghasilkan dataset lengkap 'pekal_precip_raw.csv' dengan kolom baru 'mswx_rh_corrected'.

Fitur Utama:
- `NumpyPredictorWrapper`: Pembungkus model untuk memastikan masukan berorientasi NumPy array.
- `RHModelFullTrain`: Kelas evaluasi metrik (MAE, RMSE, R2, CC, Mean Bias), pembuatan plot diagnostik
  (Scatter Plot 1:1, Residual Histogram, Sample Comparison, Metrics Bar Chart), serta pembuatan 'pekal_precip_raw.csv'.
- Seluruh manipulasi tabel dan penyimpanan ringkasan evaluasi dilakukan dengan Polars.
"""

import os
from pathlib import Path
import pickle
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
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_RH_CORRECTED_PATH,
        PREDICTORS,
        PREDICTAND,
        load_tabular_data,
        resolve_file_path
    )
except (ImportError, ValueError):
    from model_config import (
        MODEL_RESULT_FOLDER,
        DEFAULT_DATA_PATH,
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_RH_CORRECTED_PATH,
        PREDICTORS,
        PREDICTAND,
        load_tabular_data,
        resolve_file_path
    )


class NumpyPredictorWrapper:
    """
    Wrapper class untuk memastikan masukan data ke method predict model berupa NumPy array
    (tanpa nama fitur DataFrame) guna mencegah konflik validasi scikit-learn / LightGBM.
    """

    def __init__(self, model):
        self.model = model

    def predict(self, X):
        X_val = X.to_numpy() if hasattr(X, "to_numpy") else (X.values if hasattr(X, "values") else X)
        return self.model.predict(X_val)

    def __getattr__(self, name):
        return getattr(self.model, name)


class RHModelFullTrain:
    """
    Kelas untuk memuat model RH terpilih, melakukan evaluasi metrik, menghasilkan plot diagnostik,
    serta menambahkan kolom 'mswx_rh_corrected' dan menyimpan 'pekal_precip_raw.csv'.
    """

    def __init__(
        self,
        data_path: str = DEFAULT_DATA_PATH,
        model_result_path: str = MODEL_RESULT_FOLDER,
        predictors: List[str] = PREDICTORS,
        target_col: str = PREDICTAND,
        random_state: int = 42
    ):
        self.data_path = resolve_file_path(data_path)
        self.model_result_path = os.path.abspath(model_result_path)
        self.predictors = list(predictors)
        self.target_col = target_col
        self.random_state = random_state

        self.model_pickle_path = os.path.join(
            self.model_result_path, "Ensemble_RH_Correction_Model.pkl"
        )
        self.eval_output_csv = os.path.join(
            self.model_result_path, "RH_Correction_evaluasi_model.csv"
        )
        self.predictions_output_csv = os.path.join(
            self.model_result_path, "RH_Correction_predictions.csv"
        )
        self.plot_output_png = os.path.join(
            self.model_result_path, "RH_Correction_evaluation_plot.png"
        )

        self.df_data: Optional[pl.DataFrame] = None
        self.model = None

    def load_data(self) -> pl.DataFrame:
        """Memuat data bersih menggunakan Polars."""
        resolved = resolve_file_path(self.data_path)
        if not os.path.exists(resolved):
            raise FileNotFoundError(f"Dataset tidak ditemukan: {self.data_path}")

        raw_df = load_tabular_data(resolved)
        exprs = []

        if "lon" in raw_df.columns and "Longitude" in self.predictors:
            exprs.append(pl.col("lon").cast(pl.Float64, strict=False).alias("Longitude"))
        elif "Longitude" in raw_df.columns:
            exprs.append(pl.col("Longitude").cast(pl.Float64, strict=False))

        if "lat" in raw_df.columns and "Latitude" in self.predictors:
            exprs.append(pl.col("lat").cast(pl.Float64, strict=False).alias("Latitude"))
        elif "Latitude" in raw_df.columns:
            exprs.append(pl.col("Latitude").cast(pl.Float64, strict=False))

        for col in ["mswx_relhum_pct", "elev", "dist_coast_km", "hillshade"]:
            if col in raw_df.columns:
                exprs.append(pl.col(col).cast(pl.Float64, strict=False))

        if self.target_col in raw_df.columns:
            exprs.append(pl.col(self.target_col).cast(pl.Float64, strict=False))

        processed_df = raw_df.with_columns(exprs)

        null_filter = pl.col(self.target_col).is_not_null()
        for col in self.predictors:
            if col in processed_df.columns:
                null_filter = null_filter & pl.col(col).is_not_null()

        self.df_data = processed_df.filter(null_filter)
        return self.df_data

    def load_model(self):
        """Memuat objek model pickle terbaik."""
        # Prioritas: model di result_path, atau best_model_rh canonical
        candidate_paths = [
            self.model_pickle_path,
            os.path.join(self.model_result_path, "best_model_rh.pkl"),
            os.path.join(os.path.dirname(self.model_result_path), "best_model_rh", "best_model_rh.pkl"),
            os.path.join(os.path.dirname(self.model_result_path), "best_model_rh", "Ensemble_RH_Correction_Model.pkl")
        ]

        found_path = None
        for p in candidate_paths:
            if os.path.exists(p):
                found_path = p
                break

        if found_path is None:
            raise FileNotFoundError(f"File model tidak ditemukan di: {self.model_pickle_path}")

        with open(found_path, "rb") as f:
            raw_model = pickle.load(f)
        self.model = NumpyPredictorWrapper(raw_model)
        print(f"[✓] Model terbaik berhasil dimuat dari: {found_path}")
        return self.model

    def evaluate_and_plot(self) -> pl.DataFrame:
        """
        Menghitung metrik performa komparatif, membuat visualisasi plot evaluasi regresi,
        dan secara otomatis menghasilkan 'pekal_precip_raw.csv'.
        """
        if self.df_data is None:
            self.load_data()
        if self.model is None:
            self.load_model()

        # Ekstraksi ke NumPy
        X_all = self.df_data.select(self.predictors).to_numpy()
        y_all = self.df_data.select(self.target_col).to_numpy().ravel()
        mswx_all = self.df_data.select("mswx_relhum_pct").to_numpy().ravel()

        # Split 80/20 train/test dengan random shuffle yang konsisten
        X_train, X_test, y_train, y_test, mswx_train, mswx_test = train_test_split(
            X_all, y_all, mswx_all, test_size=0.20, random_state=self.random_state, shuffle=True
        )

        # Prediksi
        train_preds = self.model.predict(X_train)
        test_preds = self.model.predict(X_test)
        full_preds = self.model.predict(X_all)

        def compute_metrics(y_true, y_pred, label):
            mae = float(mean_absolute_error(y_true, y_pred))
            rmse = float(root_mean_squared_error(y_true, y_pred))
            r2 = float(r2_score(y_true, y_pred))
            cc = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 0 and np.std(y_true) > 0 else 0.0
            bias = float(np.mean(y_pred - y_true))
            return {
                "Dataset": label,
                "MAE": round(mae, 4),
                "RMSE": round(rmse, 4),
                "R2": round(r2, 4),
                "Pearson_CC": round(cc, 4),
                "Mean_Bias": round(bias, 4),
                "Count": len(y_true)
            }

        eval_records = [
            compute_metrics(y_test, mswx_test, "Test Set - Raw MSWX (Baseline)"),
            compute_metrics(y_train, train_preds, "Train Set - Corrected ML Model"),
            compute_metrics(y_test, test_preds, "Test Set - Corrected ML Model"),
            compute_metrics(y_all, full_preds, "Full Set - Corrected ML Model"),
        ]

        df_eval = pl.DataFrame(eval_records)
        df_eval.write_csv(self.eval_output_csv)
        print(f"[✓] Ringkasan metrik evaluasi berhasil disimpan di: {self.eval_output_csv}")
        print("\n--- METRIK EVALUASI ---")
        print(df_eval)

        # Simpan hasil prediksi subset bersih ke CSV via Polars
        df_predictions = self.df_data.with_columns([
            pl.Series("rh_corrected", full_preds),
            pl.Series("error_raw_mswx", mswx_all - y_all),
            pl.Series("error_corrected", full_preds - y_all)
        ])
        df_predictions.write_csv(self.predictions_output_csv)
        print(f"[✓] File prediksi lengkap disimpan di: {self.predictions_output_csv}")

        # =====================================================================
        # VISUALISASI DIAGNOSTIK REGRESI
        # =====================================================================
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        plt.subplots_adjust(hspace=0.3, wspace=0.25)

        # Plot 1: Scatter Plot Observed vs Corrected (Test Set)
        ax1 = axes[0, 0]
        test_r2 = eval_records[2]["R2"]
        test_rmse = eval_records[2]["RMSE"]
        test_mae = eval_records[2]["MAE"]
        ax1.scatter(y_test, test_preds, alpha=0.35, color="royalblue", edgecolors="none", s=25, label="Test Observations")
        min_val = min(float(np.min(y_test)), float(np.min(test_preds)))
        max_val = max(float(np.max(y_test)), float(np.max(test_preds)))
        ax1.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="1:1 Perfect Fit")
        ax1.set_title(f"Observed vs Corrected RH (%) [Test Set]\n$R^2$: {test_r2:.4f} | RMSE: {test_rmse:.4f}% | MAE: {test_mae:.4f}%", fontsize=12, fontweight="bold")
        ax1.set_xlabel("Observed RH (%)", fontsize=11)
        ax1.set_ylabel("Corrected RH (%)", fontsize=11)
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(loc="upper left")

        # Plot 2: Scatter Plot Raw MSWX vs Observed (Baseline vs Correction)
        ax2 = axes[0, 1]
        raw_r2 = eval_records[0]["R2"]
        raw_rmse = eval_records[0]["RMSE"]
        ax2.scatter(y_test, mswx_test, alpha=0.35, color="gray", edgecolors="none", s=25, label="Raw MSWX Reanalysis")
        ax2.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="1:1 Perfect Fit")
        ax2.set_title(f"Raw MSWX vs Observed RH (%) [Baseline]\n$R^2$: {raw_r2:.4f} | RMSE: {raw_rmse:.4f}%", fontsize=12, fontweight="bold")
        ax2.set_xlabel("Observed RH (%)", fontsize=11)
        ax2.set_ylabel("Raw MSWX RH (%)", fontsize=11)
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(loc="upper left")

        # Plot 3: Distribusi Residual Error (Sebelum vs Sesudah Koreksi)
        ax3 = axes[1, 0]
        res_raw = mswx_test - y_test
        res_corr = test_preds - y_test
        ax3.hist(res_raw, bins=35, alpha=0.45, color="red", label=f"Raw MSWX (RMSE: {eval_records[0]['RMSE']:.2f}%)", density=True)
        ax3.hist(res_corr, bins=35, alpha=0.55, color="green", label=f"Corrected ML (RMSE: {eval_records[2]['RMSE']:.2f}%)", density=True)
        ax3.axvline(0, color="black", linestyle="--", lw=1.2)
        ax3.set_title("Residual Error Distribution (Predicted - Observed)", fontsize=12, fontweight="bold")
        ax3.set_xlabel("Error RH (%)", fontsize=11)
        ax3.set_ylabel("Density", fontsize=11)
        ax3.grid(True, linestyle=":", alpha=0.6)
        ax3.legend(loc="upper right")

        # Plot 4: Metrik Evaluasi Komparatif Bar Chart
        ax4 = axes[1, 1]
        labels = ["Raw MSWX", "Train (ML)", "Test (ML)", "Full (ML)"]
        maes = [r["MAE"] for r in eval_records]
        rmses = [r["RMSE"] for r in eval_records]
        r2s = [max(0.0, r["R2"]) for r in eval_records]

        x = np.arange(len(labels))
        width = 0.25
        ax4.bar(x - width, maes, width, label="MAE (%)", color="#3498db")
        ax4.bar(x, rmses, width, label="RMSE (%)", color="#e74c3c")
        ax4.bar(x + width, r2s, width, label="R²", color="#2ecc71")
        ax4.set_xticks(x)
        ax4.set_xticklabels(labels, fontsize=10)
        ax4.set_title("Performance Metrics Summary", fontsize=12, fontweight="bold")
        ax4.grid(True, axis="y", linestyle=":", alpha=0.6)
        ax4.legend(loc="upper right")

        plt.suptitle("S2S Pekalongan - Relative Humidity (RH) Bias Correction ML Evaluation (Standard Tabular Regression)", fontsize=14, fontweight="bold", y=0.98)
        plt.savefig(self.plot_output_png, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"[✓] Plot visualisasi diagnostik berhasil disimpan di: {self.plot_output_png}")

        # =====================================================================
        # PEMBUATAN DATASET LENGKAP: pekal_precip_raw.csv & pklg_rh_corrected.csv
        # =====================================================================
        self.generate_pekal_precip_raw()
        self.generate_pklg_rh_corrected()

        return df_eval

    def apply_model_to_dataset(
        self,
        input_csv_path: str,
        output_csv_path: str,
        dataset_label: str = "dataset"
    ) -> pl.DataFrame:
        """
        Fungsi umum untuk menerapkan model RH ke dataset CSV apa pun dan menambahkan kolom 'mswx_rh_corrected'.
        """
        if self.model is None:
            self.load_model()

        resolved_in = resolve_file_path(input_csv_path)
        print(f"\n[+] Menerapkan model RH ke '{os.path.basename(resolved_in)}' -> '{os.path.basename(output_csv_path)}' ({dataset_label})...")
        raw_df = load_tabular_data(resolved_in)

        exprs = []
        if "lon" in raw_df.columns and "Longitude" in self.predictors:
            exprs.append(pl.col("lon").cast(pl.Float64, strict=False).alias("Longitude"))
        elif "Longitude" in raw_df.columns:
            exprs.append(pl.col("Longitude").cast(pl.Float64, strict=False))

        if "lat" in raw_df.columns and "Latitude" in self.predictors:
            exprs.append(pl.col("lat").cast(pl.Float64, strict=False).alias("Latitude"))
        elif "Latitude" in raw_df.columns:
            exprs.append(pl.col("Latitude").cast(pl.Float64, strict=False))

        for col in ["mswx_relhum_pct", "elev", "dist_coast_km", "hillshade"]:
            if col in raw_df.columns:
                exprs.append(pl.col(col).cast(pl.Float64, strict=False))

        temp_df = raw_df.with_columns(exprs)

        valid_mask = pl.lit(True)
        for p in self.predictors:
            if p in temp_df.columns:
                valid_mask = valid_mask & temp_df[p].is_not_null()

        valid_subset = temp_df.with_row_index().filter(valid_mask)

        if len(valid_subset) > 0:
            X_infer = valid_subset.select(self.predictors).to_numpy()
            preds = self.model.predict(X_infer)
            preds_clipped = np.clip(preds, 0.0, 100.0)

            corrected_array = np.full(len(raw_df), np.nan, dtype=np.float64)
            row_indices = valid_subset.select("index").to_numpy().ravel()
            corrected_array[row_indices] = preds_clipped

            df_out = raw_df.with_columns([
                pl.Series("mswx_rh_corrected", corrected_array)
            ])
        else:
            df_out = raw_df.with_columns([
                pl.lit(None, dtype=pl.Float64).alias("mswx_rh_corrected")
            ])

        out_path = Path(output_csv_path)
        os.makedirs(out_path.parent, exist_ok=True)
        df_out.write_parquet(out_path.with_suffix(".parquet"), compression="zstd")
        print(f"[✓] File berhasil disimpan di: {out_path.with_suffix('.parquet')}")
        return df_out

    def generate_pekal_rh_raw(self, output_csv_path: Optional[str] = None) -> pl.DataFrame:
        """
        Menerapkan model RH terbaik ke seluruh baris data pekal_rh_raw.csv untuk mengkoreksi
        kelembapan relatif MSWX, menambahkan kolom baru 'mswx_rh_corrected', dan menyimpannya
        langsung ke 'pekal_rh_raw.csv'.
        """
        if output_csv_path is None:
            output_csv_path = self.data_path

        df_out = self.apply_model_to_dataset(
            input_csv_path=self.data_path,
            output_csv_path=output_csv_path,
            dataset_label="pekal_rh_raw.csv (In-Place Update with mswx_rh_corrected)"
        )
        return df_out

    # Alias untuk kompatibilitas mundur
    generate_pekal_precip_raw = generate_pekal_rh_raw

    def generate_pklg_rh_corrected(
        self,
        input_csv_path: Optional[str] = None,
        output_csv_path: Optional[str] = None
    ) -> Optional[pl.DataFrame]:
        """
        Menerapkan model RH terbaik ke data spasial 2,500 grid pklg_input_rh.csv
        dan menyimpannya sebagai pklg_rh_corrected.csv dengan kolom baru 'mswx_rh_corrected'.
        """
        if input_csv_path is None:
            input_csv_path = DEFAULT_PKLG_GRID_PATH
        if output_csv_path is None:
            output_csv_path = DEFAULT_PKLG_RH_CORRECTED_PATH

        resolved_in = resolve_file_path(input_csv_path)
        if not os.path.exists(resolved_in):
            print(f"[!] File pklg_input_rh tidak ditemukan di: {input_csv_path}. Melewati pklg_rh_corrected.")
            return None

        df_out = self.apply_model_to_dataset(
            input_csv_path=input_csv_path,
            output_csv_path=output_csv_path,
            dataset_label="pklg_rh_corrected.csv"
        )
        return df_out

