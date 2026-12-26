"""
Module: best_model_training
---------------------------
Modul ini bertanggung jawab untuk memuat model ensemble terbaik yang telah terpilih,
melakukan evaluasi lengkap pada data uji (atau full dataset), serta melakukan visualisasi
prakiraan (nowcasting) 24 jam ke depan.

Fitur Utama:
- `NumpyPredictorWrapper`: Pembungkus model untuk memastikan masukan berorientasi NumPy array.
- `model_full_train`: Kelas penanggung jawab pemuatan model pickle, evaluasi metrik (MAE, RMSE, R2, CC),
  serta pembuatan plot prakiraan 24 jam.
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from datetime import datetime
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from model_config import *


class NumpyPredictorWrapper:
    """
    Wrapper class untuk memastikan masukan data ke method predict model berupa NumPy array
    (tanpa nama fitur DataFrame) guna mencegah konflik validasi scikit-learn / LightGBM.

    Attributes:
        model: Instance objek model regresi asli (scikit-learn, LightGBM, CatBoost, XGBoost, etc.).
    """

    def __init__(self, model):
        """
        Inisialisasi NumpyPredictorWrapper.

        Args:
            model: Objek model regresi yang akan dibungkus.
        """
        self.model = model

    def predict(self, X):
        """
        Menjalankan prediksi dengan mengonversi input X menjadi NumPy array jika berupa DataFrame/Series.

        Args:
            X (pd.DataFrame, pd.Series, atau np.ndarray): Data fitur input untuk prediksi.

        Returns:
            np.ndarray: Hasil prediksi dari model.
        """
        X_val = X.values if hasattr(X, "values") else X
        return self.model.predict(X_val)

    def __getattr__(self, name):
        """
        Meneruskan akses atribut/method yang tidak ada di wrapper langsung ke model terbungkus.

        Args:
            name (str): Nama atribut atau method.

        Returns:
            Any: Atribut dari model asli.
        """
        return getattr(self.model, name)


class ModelFullTrain:
    """
    Kelas untuk memuat model ensemble terbaik yang sudah di-train, melakukan evaluasi
    performa komparatif pada berbagai lead time, dan membuat plot prakiraan 24 jam ke depan.

    Attributes:
        df_data (pd.DataFrame): Dataframe input utama berisi data histori sensor & cuaca.
        awq_station (str): Kode stasiun pemantauan AWQ.
        variable (str): Nama variabel target kualitas air.
        lead_time_targets (list): Daftar integer lead time yang akan dievaluasi.
        safe_var (str): String nama variabel yang aman untuk path berkas.
        model_var_path (str): Direktori penampung file model dan hasil evaluasi.
        models (dict): Dictionary penampung wrapper model dan daftar fitur per lead time.
        all_evaluation_summary (list): List dictionary hasil evaluasi metrik performa model.
    """

    def __init__(
        self,
        df_data=pd.DataFrame(),
        awq_station=None,
        variable=None,
        lead_time_targets=active_lead_times,
        model_result_path=MODEL_RESULT_FOLDER,
    ):
        """
        Inisialisasi instance model_full_train.

        Args:
            df_data (pd.DataFrame, optional): Dataset input. Defaults to pd.DataFrame().
            awq_station (str, optional): Nama stasiun AWQ. Defaults to None.
            variable (str, optional): Nama variabel target. Defaults to None.
            lead_time_targets (list, optional): Target horizon prakiraan. Defaults to active_lead_times.
            model_result_path (str, optional): Root direktori output model. Defaults to MODEL_RESULT_FOLDER.
        """
        self.df_data = df_data
        self.awq_station = awq_station
        self.variable = variable
        self.lead_time_targets = lead_time_targets
        self.safe_var = str(variable).replace("/", "-") if variable else ""
        self.model_var_path = os.path.join(
            model_result_path, str(awq_station), self.safe_var
        )
        os.makedirs(self.model_var_path, exist_ok=True)

        self.models = {}
        self.all_evaluation_summary = []

    def train_model(self):
        """
        Memuat model pickle terbaik untuk setiap lead time, mengevaluasi performa
        metrik (MAE, RMSE, R2, Pearson Correlation) pada data train dan test,
        serta menyimpan ringkasan evaluasi ke file CSV.

        Returns:
            pd.DataFrame: DataFrame ringkasan hasil evaluasi seluruh lead time.
        """
        self.all_evaluation_summary = []

        for lead_time in self.lead_time_targets:
            lt_str = f"t+{lead_time}"

            # Pencarian file summary model terbaik (fleksibel terhadap beberapa opsi path)
            summary_csv_path = os.path.join(
                self.model_var_path,
                f"{self.awq_station}_{self.safe_var}_best_models_summary.csv",
            )
            if not os.path.exists(summary_csv_path):
                summary_csv_path = os.path.join(
                    self.model_var_path,
                    "selection_model",
                    f"{self.awq_station}_{self.safe_var}_{lead_time}_best_models_summary.csv",
                )

            if not os.path.exists(summary_csv_path):
                summary_csv_path = os.path.join(
                    self.model_var_path,
                    "selection_model",
                    f"{self.awq_station}_{self.safe_var}_best_models_summary.csv",
                )

            if not os.path.exists(summary_csv_path):
                print(
                    f"[Skip] File summary model terbaik tidak ditemukan untuk {lt_str} di path: {self.model_var_path}"
                )
                continue

            df_best_summary = pd.read_csv(summary_csv_path)
            row_summary = df_best_summary[
                df_best_summary["lead_time"] == lt_str
            ]

            if row_summary.empty:
                print(
                    f"[Skip] Lead time {lt_str} tidak ditemukan di summary file."
                )
                continue

            base_models_str = row_summary["base_models"].values[0]
            metode_ensemble = row_summary["metode_ensemble"].values[0]
            print(
                f"\nBase Model lt={lead_time}: {base_models_str} | Ensemble: {metode_ensemble}"
            )

            # -----------------------------------------------------------------
            # LOAD MODEL PICKLE TERLEBIH DAHULU
            # -----------------------------------------------------------------
            model_path = os.path.join(
                self.model_var_path, f"EnsembleForecast_LT-{lead_time}.pkl"
            )
            if not os.path.exists(model_path):
                model_path = os.path.join(
                    self.model_var_path, f"EnsembleNowcast_LT-{lead_time}.pkl"
                )
            if not os.path.exists(model_path):
                print(
                    f"  [Peringatan] File {model_path} tidak ditemukan! Skip {lt_str}."
                )
                continue

            print(f"  -> Memuat model dari: {model_path}")
            with open(model_path, "rb") as f:
                regressor = pickle.load(f)

            # -----------------------------------------------------------------
            # PREPROCESSING & PENYESUAIAN URUTAN FITUR DARI MODEL
            # -----------------------------------------------------------------
            self.df_model = self.df_data.copy()
            self.df_model["target"] = self.df_data[self.variable].shift(-lead_time)
            self.df_model = self.df_model.dropna(subset=["target"]).ffill().bfill().fillna(0.0)

            # Ekstrak fitur persis seperti saat model di-training
            # Mendukung sklearn (feature_names_in_), CatBoost (feature_names_), dan LGBM (feature_name_)
            if hasattr(regressor, "feature_names_in_"):
                expected_features = [
                    str(col) for col in regressor.feature_names_in_
                ]
            elif hasattr(regressor, "feature_names_"):
                expected_features = [
                    str(col) for col in regressor.feature_names_
                ]
            elif hasattr(regressor, "feature_name_"):
                expected_features = [
                    str(col) for col in regressor.feature_name_
                ]
            else:
                print(
                    f"  [Error] Model {lt_str} tidak memiliki informasi feature names."
                )
                continue

            # Map nama fitur yang termutasi oleh LightGBM (spasi diganti underscore) kembali ke nama di DataFrame
            actual_columns = []
            for col in expected_features:
                if col in self.df_model.columns:
                    actual_columns.append(col)
                else:
                    found = False
                    for orig_col in self.df_model.columns:
                        if (
                            orig_col.replace(" ", "_") == col
                            or orig_col.replace(" ", "_").replace("/", "_")
                            == col
                        ):
                            actual_columns.append(orig_col)
                            found = True
                            break
                    if not found:
                        actual_columns.append(col)  # Fallback

            missing_features = [
                col for col in actual_columns if col not in self.df_model.columns
            ]

            if missing_features:
                print(
                    f"  [Error] Fitur berikut tidak ditemukan di DataFrame: {missing_features}"
                )
                continue

            # Buat X dengan urutan kolom yang pasti sesuai dengan ekspektasi model
            X = self.df_model[actual_columns]
            y = self.df_model["target"]
            feature_selected = actual_columns

            split = int(len(self.df_model) * 0.8)
            X_train, X_test = X.iloc[:split], X.iloc[split:]
            y_train, y_test = y.iloc[:split], y.iloc[split:]

            # -----------------------------------------------------------------
            # EVALUASI METRIK
            # -----------------------------------------------------------------
            # Gunakan .values (NumPy Array) untuk mem-bypass konflik nama fitur
            train_preds = regressor.predict(X_train.values)
            test_preds = regressor.predict(X_test.values)

            train_mae = mean_absolute_error(y_train, train_preds)
            train_rmse = root_mean_squared_error(y_train, train_preds)
            train_r2 = r2_score(y_train, train_preds)
            train_cc = (
                pearsonr(y_train, train_preds)[0]
                if np.std(train_preds) > 0 and np.std(y_train) > 0
                else 0.0
            )

            test_mae = mean_absolute_error(y_test, test_preds)
            test_rmse = root_mean_squared_error(y_test, test_preds)
            test_r2 = r2_score(y_test, test_preds)
            test_cc = (
                pearsonr(y_test, test_preds)[0]
                if np.std(test_preds) > 0 and np.std(y_test) > 0
                else 0.0
            )

            sel_score = compute_selection_score(test_r2, train_r2, lead_time)

            self.all_evaluation_summary.append(
                {
                    "lead_time": lt_str,
                    "selection_score": sel_score,
                    "train_MAE": train_mae,
                    "train_RMSE": train_rmse,
                    "train_R2": train_r2,
                    "train_CC": train_cc,
                    "test_MAE": test_mae,
                    "test_RMSE": test_rmse,
                    "test_R2": test_r2,
                    "test_CC": test_cc,
                }
            )

            # Simpan model wrapper agar saat panggilan predict selanjutnya tetap aman
            self.models[lead_time] = {
                "model": NumpyPredictorWrapper(regressor),
                "features": feature_selected,
            }

            print(
                f"[SUKSES] Evaluasi {lt_str}. Test R2: {test_r2:.4f} | MAE: {test_mae:.4f}"
            )

        df_eval_summary = pd.DataFrame(self.all_evaluation_summary)
        csv_eval_path = os.path.join(
            self.model_var_path, "Ensemble_evaluasi_model.csv"
        )
        df_eval_summary.to_csv(csv_eval_path, index=False, mode="w")
        print(
            f"\n[SUKSES LOG] Seluruh hasil evaluasi komparatif disimpan di: {csv_eval_path}"
        )
        return df_eval_summary

    def plot_single_24h_forecast(self, start_idx=None):
        """
        Menampilkan dan menyimpan grafik perbandingan satu rangkaian 24 jam prakiraan:
        Nilai aktual sensor vs Prediksi dari 24 model ensemble per lead time.

        Args:
            start_idx (int, optional): Indeks baris basis pada `df_data` sebagai titik awal (t).
                Jika None atau melebihi batas, akan default ke 25 baris terakhir dataset.

        Returns:
            None: Menyimpan grafik ke file image PNG di `self.model_var_path`.
        """
        import matplotlib.pyplot as plt

        total_rows = len(self.df_data)
        available_lead_times = sorted(list(self.models.keys())) if self.models else active_lead_times
        max_lt = max(available_lead_times) if available_lead_times else 7

        if start_idx is None or start_idx > total_rows - (max_lt + 1) or start_idx < 0:
            start_idx = max(0, total_rows - (max_lt + 1))

        # 1. Container penampung hasil
        actual_values = []
        predicted_values = []
        time_labels = []

        # Ambil baris data pada waktu 't' sebagai basis input
        current_input = self.df_data.iloc[[start_idx]]

        # Ambil penanda waktu basis
        if "Waktu" in current_input.columns:
            base_time = current_input["Waktu"].iloc[0]
            if isinstance(base_time, (pd.Timestamp, datetime)):
                base_time_str = base_time.strftime("%Y-%m-%d")
            else:
                base_time_str = str(base_time)
        else:
            base_time = current_input.index[0]
            base_time_str = str(base_time)

        print(f"Membuat prakiraan harian berdasarkan kondisi pada: {base_time_str}")

        # 2. Iterasi melalui seluruh model lead time yang tersedia
        for i in available_lead_times:
            if i not in self.models:
                print(
                    f"[Peringatan] Model lead time t+{i} tidak tersedia. Plotting dihentikan."
                )
                break

            model_info = self.models[i]
            model = model_info["model"]
            features_for_this_model = model_info["features"]

            pred = model.predict(current_input[features_for_this_model])[0]
            predicted_values.append(pred)

            # Ambil nilai aktual t+i dari dataset jika tersedia
            if start_idx + i < total_rows:
                row_target = self.df_data.iloc[start_idx + i]
                actual_val = row_target[self.variable]
                actual_values.append(actual_val)

                if "Waktu" in self.df_data.columns:
                    target_time = row_target["Waktu"]
                    if isinstance(target_time, (pd.Timestamp, datetime)):
                        label_str = target_time.strftime("%Y-%m-%d")
                    else:
                        label_str = str(target_time)
                else:
                    label_str = f"H+{i}"
            else:
                actual_values.append(np.nan)
                label_str = f"H+{i}"

            time_labels.append(label_str)

        if not predicted_values:
            print("[Error] Tidak ada data prediksi yang dihasilkan untuk membuat plot.")
            return

        # 3. Visualisasi Grafis
        plt.figure(figsize=(12, 6))

        n_points = len(predicted_values)
        x_range = range(1, n_points + 1)

        if any(pd.notna(v) for v in actual_values):
            plt.plot(
                x_range,
                actual_values,
                marker="o",
                label="Aktual (Sensor)",
                color="#1f77b4",
                linewidth=2,
            )
        plt.plot(
            x_range,
            predicted_values,
            marker="s",
            label=f"Prakiraan ({len(predicted_values)} Hari)",
            color="#ff7f0e",
            linestyle="--",
            linewidth=2,
        )

        plt.title(
            f"Prakiraan {self.variable} Harian ({len(predicted_values)} Hari ke Depan)\n(Stasiun: {self.awq_station} | Basis: {base_time_str})",
            fontsize=14,
        )
        plt.xlabel("Hari ke- (Lead Time Harian)")
        plt.ylabel(f"Nilai {self.variable}")
        plt.xticks(x_range, time_labels[:n_points], rotation=45)
        plt.grid(True, linestyle=":", alpha=0.6)
        plt.legend()

        # Tambahkan anotasi error selisih absolut jika aktual tersedia
        for i, (act, pred) in enumerate(zip(actual_values, predicted_values)):
            if pd.notna(act):
                err = abs(act - pred)
                plt.text(
                    i + 1,
                    max(act, pred) + 0.05,
                    f"err:{err:.2f}",
                    ha="center",
                    fontsize=8,
                    color="red",
                )

        plt.tight_layout()
        save_path = os.path.join(
            self.model_var_path, "Daily_Ensemble_forecast.png"
        )
        plt.savefig(save_path, dpi=300)
        # Salin juga ke Single_Ensemble_24h_forecast.png untuk kompatibilitas
        legacy_path = os.path.join(
            self.model_var_path, "Single_Ensemble_24h_forecast.png"
        )
        plt.savefig(legacy_path, dpi=300)
        plt.close()
        print(f"[SUKSES PLOT] Grafis prakiraan berhasil disimpan di: {save_path}")

