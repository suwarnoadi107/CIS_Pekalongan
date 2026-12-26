"""
Module: best_model_training
---------------------------
Modul ini memuat model ensemble terbaik yang telah terpilih (PrecipPredictorWrapper),
melakukan evaluasi performa komprehensif pada data latih, data uji (80/20 random split), dan data keseluruhan,
memvisualisasikan hasil diagnostik regresi (Scatter Plot 1:1, Baseline comparison, Residuals, Sample Time Series),
serta menghasilkan dataset 'pekal_result_raw.csv' dan 'pklg_ch_corrected.csv'
dengan kolom baru 'precip_corrected_mm'.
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
        DEFAULT_PKLG_CH_CORRECTED_PATH,
        PREDICTORS,
        PREDICTAND,
        LOG_VAL,
        MAX_PRECIP_MM,
        COLS_TO_LOG,
        COLS_TO_SCALE,
        UNSCALED_COLS,
        log_scale,
        inv_log_scale,
        PrecipDataTransformer,
        PrecipPredictorWrapper,
        load_tabular_data,
        resolve_file_path,
        DETECTION_INTERVALS,
        CUMULATIVE_THRESHOLDS,
        compute_all_detection_scores
    )
except (ImportError, ValueError):
    from model_config import (
        MODEL_RESULT_FOLDER,
        DEFAULT_DATA_PATH,
        DEFAULT_PEKAL_RESULT_RAW_PATH,
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_CH_CORRECTED_PATH,
        PREDICTORS,
        PREDICTAND,
        LOG_VAL,
        MAX_PRECIP_MM,
        COLS_TO_LOG,
        COLS_TO_SCALE,
        UNSCALED_COLS,
        log_scale,
        inv_log_scale,
        PrecipDataTransformer,
        PrecipPredictorWrapper,
        load_tabular_data,
        resolve_file_path,
        DETECTION_INTERVALS,
        CUMULATIVE_THRESHOLDS,
        compute_all_detection_scores
    )


class PrecipModelFullTrain:
    """
    Kelas untuk memuat model curah hujan terpilih, melakukan evaluasi metrik,
    menghasilkan plot diagnostik, serta menerapkan model ke dataset target
    (pekal_result_raw.csv dan pklg_ch_corrected.csv).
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
            self.model_result_path, "Ensemble_Precip_Correction_Model.pkl"
        )
        self.eval_output_csv = os.path.join(
            self.model_result_path, "PRECIP_Correction_evaluasi_model.csv"
        )
        self.detection_output_csv = os.path.join(
            self.model_result_path, "PRECIP_Correction_detection_scores.csv"
        )
        self.predictions_output_csv = os.path.join(
            self.model_result_path, "PRECIP_Correction_predictions.csv"
        )
        self.plot_output_png = os.path.join(
            self.model_result_path, "PRECIP_Correction_evaluation_plot.png"
        )

        self.df_data: Optional[pl.DataFrame] = None
        self.wrapper: Optional[PrecipPredictorWrapper] = None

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

        for col in [
            "mswep_precip_mm", "chirps_precip_mm", "mswep_precip_3d_acc_mm",
            "chirps_precip_3d_acc_mm", "elev", "relief_10km"
        ]:
            if col in raw_df.columns:
                exprs.append(pl.col(col).cast(pl.Float64, strict=False))

        if "mswx_rh_corrected" in raw_df.columns:
            exprs.append(pl.col("mswx_rh_corrected").cast(pl.Float64, strict=False))
        elif "mswx_relhum_pct" in raw_df.columns:
            exprs.append(pl.col("mswx_relhum_pct").cast(pl.Float64, strict=False).alias("mswx_rh_corrected"))

        if self.target_col in raw_df.columns:
            exprs.append(pl.col(self.target_col).cast(pl.Float64, strict=False))

        processed_df = raw_df.with_columns(exprs)

        null_filter = pl.col(self.target_col).is_not_null()
        for col in self.predictors:
            if col in processed_df.columns:
                null_filter = null_filter & pl.col(col).is_not_null()

        self.df_data = processed_df.filter(null_filter)
        return self.df_data

    def load_model(self) -> PrecipPredictorWrapper:
        """Memuat objek model pickle terbaik."""
        candidate_paths = [
            self.model_pickle_path,
            os.path.join(self.model_result_path, "best_model_precip.pkl"),
            os.path.join(os.path.dirname(self.model_result_path), "best_model_precip", "best_model_precip.pkl"),
            os.path.join(os.path.dirname(self.model_result_path), "best_model_precip", "Ensemble_Precip_Correction_Model.pkl")
        ]

        found_path = None
        for p in candidate_paths:
            if os.path.exists(p):
                found_path = p
                break

        if found_path is None:
            raise FileNotFoundError(f"File model tidak ditemukan di kandidat path: {candidate_paths}")

        with open(found_path, "rb") as f:
            raw_obj = pickle.load(f)

        if isinstance(raw_obj, PrecipPredictorWrapper):
            self.wrapper = raw_obj
        else:
            self.wrapper = PrecipPredictorWrapper(raw_obj)

        print(f"[✓] Model terbaik berhasil dimuat dari: {found_path}")
        return self.wrapper

    def evaluate_and_plot(self) -> pl.DataFrame:
        """
        Menghitung metrik performa komparatif, membuat visualisasi plot evaluasi regresi,
        dan secara otomatis menghasilkan 'pekal_result_raw.csv' serta 'pklg_ch_corrected.csv'.
        """
        if self.df_data is None:
            self.load_data()
        if self.wrapper is None:
            self.load_model()

        # Split 80/20 train/test dengan random shuffle yang konsisten
        indices = np.arange(len(self.df_data))
        train_idx, test_idx = train_test_split(
            indices, test_size=0.20, random_state=self.random_state, shuffle=True
        )

        train_df = self.df_data[train_idx]
        test_df = self.df_data[test_idx]

        # Target aktual (mm)
        y_train_mm = train_df.select(self.target_col).to_numpy().ravel()
        y_test_mm = test_df.select(self.target_col).to_numpy().ravel()
        y_all_mm = self.df_data.select(self.target_col).to_numpy().ravel()

        y_train_log = log_scale(y_train_mm, LOG_VAL)
        y_test_log = log_scale(y_test_mm, LOG_VAL)
        y_all_log = log_scale(y_all_mm, LOG_VAL)

        # Baseline satelit mentah (mm)
        mswep_test = test_df.select("mswep_precip_mm").to_numpy().ravel()
        chirps_test = test_df.select("chirps_precip_mm").to_numpy().ravel()

        # Prediksi model (skala log dan mm)
        train_preds_mm = self.wrapper.predict(train_df)
        test_preds_mm = self.wrapper.predict(test_df)
        full_preds_mm = self.wrapper.predict(self.df_data)

        train_preds_log = self.wrapper.predict_log(train_df)
        test_preds_log = self.wrapper.predict_log(test_df)
        full_preds_log = self.wrapper.predict_log(self.df_data)

        def compute_metrics(y_true, y_pred, label):
            mae = float(mean_absolute_error(y_true, y_pred))
            rmse = float(root_mean_squared_error(y_true, y_pred))
            r2 = float(r2_score(y_true, y_pred))
            cc = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 0 and np.std(y_true) > 0 else 0.0
            bias = float(np.mean(y_pred - y_true))
            return {
                "Dataset": label,
                "MAE (mm)": round(mae, 4),
                "RMSE (mm)": round(rmse, 4),
                "R2": round(r2, 4),
                "Pearson_CC": round(cc, 4),
                "Mean_Bias (mm)": round(bias, 4),
                "Count": len(y_true)
            }

        eval_records = [
            compute_metrics(y_test_mm, mswep_test, "Test Set - Raw MSWEP (Baseline)"),
            compute_metrics(y_test_mm, chirps_test, "Test Set - Raw CHIRPS (Baseline)"),
            compute_metrics(y_train_mm, train_preds_mm, "Train Set - Corrected ML Model"),
            compute_metrics(y_test_mm, test_preds_mm, "Test Set - Corrected ML Model"),
            compute_metrics(y_all_mm, full_preds_mm, "Full Set - Corrected ML Model"),
        ]

        df_eval = pl.DataFrame(eval_records)
        df_eval.write_csv(self.eval_output_csv)
        print(f"[✓] Ringkasan metrik evaluasi berhasil disimpan di: {self.eval_output_csv}")
        print("\n--- METRIK EVALUASI CURAH HUJAN (mm) ---")
        print(df_eval)

        # Evaluasi Skor Deteksi Hujan & Matriks Kontingensi (BMKG / WMO)
        det_records = []
        det_records.extend(compute_all_detection_scores(y_test_mm, mswep_test, "Test Set - Raw MSWEP (Baseline)"))
        det_records.extend(compute_all_detection_scores(y_test_mm, chirps_test, "Test Set - Raw CHIRPS (Baseline)"))
        det_records.extend(compute_all_detection_scores(y_train_mm, train_preds_mm, "Train Set - Corrected ML Model"))
        det_records.extend(compute_all_detection_scores(y_test_mm, test_preds_mm, "Test Set - Corrected ML Model"))
        det_records.extend(compute_all_detection_scores(y_all_mm, full_preds_mm, "Full Set - Corrected ML Model"))

        df_det = pl.DataFrame(det_records)
        df_det.write_csv(self.detection_output_csv)
        print(f"[✓] Laporan detil skor deteksi hujan berhasil disimpan di: {self.detection_output_csv}")

        # Cetak Tabel Matriks Kontingensi ke Console (Ground Truth = precip_acc_mm)
        print("\n" + "=" * 118)
        print("🌧️ TABEL EVALUASI SKOR DETEKSI HUJAN TERHADAP GROUND TRUTH OBSERVASI (precip_acc_mm)")
        print(f"   Benchmark Test Set: {len(y_test_mm):,} sampel observasi stasiun AWS | Target: precip_acc_mm")
        print("   Catatan: Baseline MSWEP hanyalah data satelit mentah sebelum dikoreksi ML sebagai pembanding awal.")
        print("=" * 118)
        print(f"{'Kategori Curah Hujan':<36} | {'Obs (AWS)':<9} | {'Prediksi ML (H/F/M)':<21} | {'CSI ML':<8} | {'POD ML':<7} | {'FAR ML':<7} | {'MSWEP CSI':<9}")
        print("-" * 118)

        m_det = {r["threshold_code"]: r for r in compute_all_detection_scores(y_test_mm, test_preds_mm, "ML_Corrected") if r["threshold_type"] == "Interval"}
        b_det = {r["threshold_code"]: r for r in compute_all_detection_scores(y_test_mm, mswep_test, "Raw_MSWEP") if r["threshold_type"] == "Interval"}

        for item in DETECTION_INTERVALS:
            code = item["code"]
            lbl = item["label"]
            mr = m_det.get(code, {})
            br = b_det.get(code, {})
            h, f, m_cnt = mr.get("H", 0), mr.get("F", 0), mr.get("M", 0)
            pred_str = f"{mr.get('pred_count', 0)} ({h}/{f}/{m_cnt})"
            print(f"{lbl:<36} | {mr.get('obs_count', 0):<9} | {pred_str:<21} | {mr.get('CSI', 0.0):<8.3f} | {mr.get('POD', 0.0):<7.3f} | {mr.get('FAR', 0.0):<7.3f} | {br.get('CSI', 0.0):<9.3f}")

        print("-" * 118)
        m_cum = {r["threshold_code"]: r for r in compute_all_detection_scores(y_test_mm, test_preds_mm, "ML_Corrected") if r["threshold_code"] == ">=0.5mm"}.get(">=0.5mm", {})
        b_cum = {r["threshold_code"]: r for r in compute_all_detection_scores(y_test_mm, mswep_test, "Raw_MSWEP") if r["threshold_code"] == ">=0.5mm"}.get(">=0.5mm", {})
        pred_cum = f"{m_cum.get('pred_count', 0)} ({m_cum.get('H', 0)}/{m_cum.get('F', 0)}/{m_cum.get('M', 0)})"
        print(f"{'CH >= 0.5 mm (Deteksi Semua Hujan)':<36} | {m_cum.get('obs_count', 0):<9} | {pred_cum:<21} | {m_cum.get('CSI', 0.0):<8.3f} | {m_cum.get('POD', 0.0):<7.3f} | {m_cum.get('FAR', 0.0):<7.3f} | {b_cum.get('CSI', 0.0):<9.3f}")
        print("=" * 118)

        # Simpan hasil prediksi subset bersih ke CSV (Residual error = Observasi - Prediksi ML)
        df_predictions = self.df_data.with_columns([
            pl.Series("precip_corrected_mm", full_preds_mm),
            pl.Series("precip_corrected_log", full_preds_log),
            pl.Series("error_raw_mswep_mm", y_all_mm - self.df_data.select("mswep_precip_mm").to_numpy().ravel()),
            pl.Series("error_corrected_mm", y_all_mm - full_preds_mm)
        ])
        df_predictions.write_csv(self.predictions_output_csv)
        print(f"[✓] File prediksi lengkap disimpan di: {self.predictions_output_csv}")

        # =====================================================================
        # VISUALISASI DIAGNOSTIK REGRESI CURAH HUJAN (4 Panel)
        # =====================================================================
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        plt.subplots_adjust(hspace=0.32, wspace=0.25)

        # Plot 1: Scatter Plot Observed vs Corrected Precip (Test Set in mm)
        ax1 = axes[0, 0]
        test_r2 = eval_records[3]["R2"]
        test_rmse = eval_records[3]["RMSE (mm)"]
        test_mae = eval_records[3]["MAE (mm)"]
        ax1.scatter(y_test_mm, test_preds_mm, alpha=0.4, color="royalblue", edgecolors="none", s=25, label="Test Observations")
        max_val = max(float(np.max(y_test_mm)), float(np.max(test_preds_mm)), 50.0)
        ax1.plot([0, max_val], [0, max_val], "r--", lw=2, label="1:1 Perfect Fit")
        ax1.set_xlim([0, max_val * 1.05])
        ax1.set_ylim([0, max_val * 1.05])
        ax1.set_title(f"Observed vs Corrected Precip (mm) [Test Set]\n$R^2$: {test_r2:.4f} | RMSE: {test_rmse:.2f} mm | MAE: {test_mae:.2f} mm", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Observed Precipitation (mm)", fontsize=10)
        ax1.set_ylabel("Corrected Precipitation (mm)", fontsize=10)
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(loc="upper left")

        # Plot 2: Scatter Plot Raw MSWEP vs Observed (Baseline)
        ax2 = axes[0, 1]
        mswep_r2 = eval_records[0]["R2"]
        mswep_rmse = eval_records[0]["RMSE (mm)"]
        mswep_mae = eval_records[0]["MAE (mm)"]
        ax2.scatter(y_test_mm, mswep_test, alpha=0.4, color="darkorange", edgecolors="none", s=25, label="Raw MSWEP")
        max_b = max(float(np.max(y_test_mm)), float(np.max(mswep_test)), 50.0)
        ax2.plot([0, max_b], [0, max_b], "k--", lw=2, label="1:1 Reference")
        ax2.set_xlim([0, max_b * 1.05])
        ax2.set_ylim([0, max_b * 1.05])
        ax2.set_title(f"Raw MSWEP vs Observed Precip (mm) [Baseline]\n$R^2$: {mswep_r2:.4f} | RMSE: {mswep_rmse:.2f} mm | MAE: {mswep_mae:.2f} mm", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Observed Precipitation (mm)", fontsize=10)
        ax2.set_ylabel("Raw MSWEP Precipitation (mm)", fontsize=10)
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(loc="upper left")

        # Plot 3: Residuals Distribution (Error Histogram)
        ax3 = axes[1, 0]
        residuals_corrected = test_preds_mm - y_test_mm
        residuals_raw = mswep_test - y_test_mm
        ax3.hist(residuals_raw, bins=50, range=(-30, 30), alpha=0.5, color="orange", label=f"Raw MSWEP Error (MAE={mswep_mae:.2f})")
        ax3.hist(residuals_corrected, bins=50, range=(-30, 30), alpha=0.6, color="royalblue", label=f"Corrected ML Error (MAE={test_mae:.2f})")
        ax3.axvline(0, color="red", linestyle="--", lw=1.5)
        ax3.set_title("Precipitation Error Distribution (Residuals in mm)", fontsize=11, fontweight="bold")
        ax3.set_xlabel("Error (Predicted - Observed mm)", fontsize=10)
        ax3.set_ylabel("Frequency", fontsize=10)
        ax3.grid(True, linestyle=":", alpha=0.6)
        ax3.legend(loc="upper right")

        # Plot 4: Sample Comparison Sequence (First 60 test points)
        ax4 = axes[1, 1]
        sample_n = min(60, len(y_test_mm))
        x_axis = np.arange(sample_n)
        ax4.plot(x_axis, y_test_mm[:sample_n], "k-o", ms=4, lw=1.8, label="Observed AWS (Ground Truth)")
        ax4.plot(x_axis, test_preds_mm[:sample_n], "b--s", ms=4, lw=1.5, label="Corrected ML Model")
        ax4.plot(x_axis, mswep_test[:sample_n], "r:", ms=3, lw=1.2, alpha=0.7, label="Raw MSWEP")
        ax4.set_title(f"Sample Comparison (First {sample_n} Test Observations)", fontsize=11, fontweight="bold")
        ax4.set_xlabel("Sample Index", fontsize=10)
        ax4.set_ylabel("Precipitation (mm)", fontsize=10)
        ax4.grid(True, linestyle=":", alpha=0.6)
        ax4.legend(loc="upper right")

        plt.suptitle("S2S Pekalongan - Machine Learning Precipitation Bias Correction Evaluation", fontsize=14, fontweight="bold", y=0.98)
        fig.savefig(self.plot_output_png, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[✓] Visualisasi plot evaluasi tersimpan di: {self.plot_output_png}")

        # Otomatis hasilkan pekal_result_raw.csv dan pklg_ch_corrected.csv
        self.generate_pekal_result_raw()
        self.generate_pklg_ch_corrected()
        return df_eval

    def apply_model_to_dataset(
        self,
        input_csv_path: str,
        output_csv_path: str,
        dataset_label: str = "Dataset"
    ) -> pl.DataFrame:
        """
        Menerapkan model curah hujan ke dataset CSV apa pun dan menambahkan kolom 'precip_corrected_mm'.
        """
        if not os.path.exists(input_csv_path):
            raise FileNotFoundError(f"Berkas masukan tidak ditemukan: {input_csv_path}")

        if self.wrapper is None:
            self.load_model()

        resolved_in = resolve_file_path(input_csv_path)
        print(f"\n[+] Menerapkan model ke '{os.path.basename(resolved_in)}' -> '{os.path.basename(output_csv_path)}' ({dataset_label})...")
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

        for col in [
            "mswep_precip_mm", "chirps_precip_mm", "mswep_precip_3d_acc_mm",
            "chirps_precip_3d_acc_mm", "elev", "relief_10km"
        ]:
            if col in raw_df.columns:
                exprs.append(pl.col(col).cast(pl.Float64, strict=False))

        if "mswx_rh_corrected" in raw_df.columns:
            exprs.append(pl.col("mswx_rh_corrected").cast(pl.Float64, strict=False))
        elif "mswx_relhum_pct" in raw_df.columns:
            exprs.append(pl.col("mswx_relhum_pct").cast(pl.Float64, strict=False).alias("mswx_rh_corrected"))

        temp_df = raw_df.with_columns(exprs)

        valid_mask = pl.lit(True)
        for p in self.predictors:
            if p in temp_df.columns:
                valid_mask = valid_mask & temp_df[p].is_not_null()

        valid_subset = temp_df.with_row_index().filter(valid_mask)

        if len(valid_subset) > 0:
            preds_mm = self.wrapper.predict(valid_subset)
            corrected_array = np.full(len(raw_df), np.nan, dtype=np.float64)
            row_indices = valid_subset.select("index").to_numpy().ravel()
            corrected_array[row_indices] = preds_mm

            out_series = [
                pl.Series("precip_corrected_mm", corrected_array)
            ]

            # Kalkulasi Residual Error: Observasi Aktual (precip_acc_mm) - Prediksi ML (sehingga ML + Error = Observasi)
            if "precip_acc_mm" in raw_df.columns:
                actual_arr = raw_df.select(pl.col("precip_acc_mm").cast(pl.Float64, strict=False)).to_numpy().ravel()
                error_arr = actual_arr - corrected_array
                out_series.append(pl.Series("error_precip_mm", error_arr))

            df_out = raw_df.with_columns(out_series)
        else:
            out_series = [pl.lit(None, dtype=pl.Float64).alias("precip_corrected_mm")]
            if "precip_acc_mm" in raw_df.columns:
                out_series.append(pl.lit(None, dtype=pl.Float64).alias("error_precip_mm"))
            df_out = raw_df.with_columns(out_series)

        out_path = Path(output_csv_path)
        os.makedirs(out_path.parent, exist_ok=True)
        df_out.write_parquet(out_path.with_suffix(".parquet"), compression="zstd")
        print(f"[✓] File berhasil disimpan di: {out_path.with_suffix('.parquet')} ({len(df_out):,} baris)")
        return df_out

    def generate_pekal_result_raw(self, output_csv_path: Optional[str] = None) -> pl.DataFrame:
        """
        Menerapkan model curah hujan terbaik ke pekal_precip_raw dan menyimpannya sebagai pekal_result_raw.parquet.
        Hanya menyimpan kolom: date (waktu), lon (longitude), lat (latitude), precip_acc_mm, precip_corrected_mm, error_precip_mm.
        """
        if output_csv_path is None:
            dataset_dir = os.path.dirname(os.path.abspath(self.data_path))
            output_csv_path = os.path.join(dataset_dir, "pekal_result_raw.parquet")

        df_full = self.apply_model_to_dataset(
            input_csv_path=self.data_path,
            output_csv_path=output_csv_path,
            dataset_label="pekal_result_raw.parquet (Full Raw)"
        )

        # Filter hanya kolom: waktu, longitude, latitude, precip_acc_mm, hasil koreksi bias precip, error aktual
        selected_cols = []
        for col_name in ["date", "lon", "lat", "precip_acc_mm", "precip_corrected_mm", "error_precip_mm"]:
            if col_name in df_full.columns:
                selected_cols.append(col_name)

        df_filtered = df_full.select(selected_cols)
        out_p = Path(output_csv_path)
        df_filtered.write_parquet(out_p.with_suffix(".parquet"), compression="zstd")
        print(f"[✓] pekal_result_raw.parquet berhasil difilter ({len(selected_cols)} kolom: {selected_cols}) -> {out_p.with_suffix('.parquet')}")

        local_path = Path(self.model_result_path) / "pekal_result_raw.parquet"
        if local_path.resolve() != out_p.with_suffix(".parquet").resolve():
            df_filtered.write_parquet(local_path, compression="zstd")
            print(f"[✓] Salinan disimpan di: {local_path}")

        return df_filtered

    # Alias untuk kompatibilitas
    generate_pekal_precip_corrected = generate_pekal_result_raw

    def generate_pklg_ch_corrected(
        self,
        input_csv_path: Optional[str] = None,
        output_csv_path: Optional[str] = None
    ) -> Optional[pl.DataFrame]:
        """
        Menerapkan model curah hujan terbaik ke data grid 2,500 titik pklg_rh_corrected.parquet
        dan menyimpannya sebagai pklg_ch_corrected.parquet.
        Hanya menyimpan kolom: date (waktu), lon (longitude), lat (latitude), dan precip_corrected_mm.
        """
        if input_csv_path is None:
            input_csv_path = DEFAULT_PKLG_GRID_PATH
        if output_csv_path is None:
            output_csv_path = DEFAULT_PKLG_CH_CORRECTED_PATH

        resolved_in = resolve_file_path(input_csv_path)
        if not os.path.exists(resolved_in):
            print(f"[!] File masukan grid tidak ditemukan di: {resolved_in}. Melewati pklg_ch_corrected.")
            return None

        df_full = self.apply_model_to_dataset(
            input_csv_path=resolved_in,
            output_csv_path=output_csv_path,
            dataset_label="pklg_ch_corrected.parquet (Full Grid)"
        )

        # Filter hanya kolom: waktu, longitude, latitude, koreksi bias precip
        selected_cols = []
        for col_name in ["date", "lon", "lat", "precip_corrected_mm"]:
            if col_name in df_full.columns:
                selected_cols.append(col_name)

        df_filtered = df_full.select(selected_cols)
        out_p = Path(output_csv_path)
        df_filtered.write_parquet(out_p.with_suffix(".parquet"), compression="zstd")
        print(f"[✓] pklg_ch_corrected.parquet berhasil difilter ({len(selected_cols)} kolom: {selected_cols}) -> {out_p.with_suffix('.parquet')}")

        local_path = Path(self.model_result_path) / "pklg_ch_corrected.parquet"
        if local_path.resolve() != out_p.with_suffix(".parquet").resolve():
            df_filtered.write_parquet(local_path, compression="zstd")
            print(f"[✓] Salinan disimpan di: {local_path}")

        return df_filtered

    # Alias untuk kompatibilitas
    generate_pklg_precip_corrected = generate_pklg_ch_corrected


if __name__ == "__main__":
    trainer = PrecipModelFullTrain()
    trainer.evaluate_and_plot()
