"""
Module: model_comparator
-------------------------
Modul untuk membandingkan model koreksi bias RH (Relative Humidity) versi terbaru
dengan model-model versi terdahulu (previous models) guna menentukan model terbaik
yang akan diaplikasikan ke tahapan operasional berikutnya (next step).

Fitur & Mekanisme:
1. Pemindaian otomatis seluruh versi model RH (folder `RH_MODEL_YYYYMM`, `best_model_rh`, dll.).
2. Evaluasi performa metrik (R², RMSE, MAE, Pearson CC, Mean Bias) pada data uji patokan (benchmark test set) menggunakan Polars.
3. Penentuan model pemenang berdasarkan kriteria: Primary = R² tertinggi, Secondary = RMSE terendah.
4. Auto-Renaming System:
   - Model terbaik otomatis di-rename menjadi `best_model_rh`.
   - Jika ada model `best_model_rh` sebelumnya yang sudah tidak lagi menjadi yang terbaik, model tersebut otomatis di-rename kembali ke nama aslinya (misal: `RH_MODEL_YYYYMM`).
   - Riwayat nama dan performa dicatat persisten pada `model_version_registry.json`.
5. Menghasilkan dataset lengkap 'pekal_precip_raw.csv' dengan kolom baru 'mswx_rh_corrected' dari best model.
6. Ekspor laporan perbandingan CSV (`rh_model_comparison_report.csv`) dan grafik komparasi PNG (`rh_model_version_comparison_plot.png`).
"""

import os
import json
import shutil
import pickle
import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datetime import datetime
from typing import Optional, List, Dict, Any
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

try:
    from .model_config import (
        DEFAULT_DATA_PATH,
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_RH_CORRECTED_PATH,
        PREDICTORS,
        PREDICTAND,
        load_tabular_data,
        resolve_file_path
    )
    from .best_model_training import NumpyPredictorWrapper
except (ImportError, ValueError):
    from model_config import (
        DEFAULT_DATA_PATH,
        DEFAULT_PKLG_GRID_PATH,
        DEFAULT_PKLG_RH_CORRECTED_PATH,
        PREDICTORS,
        PREDICTAND,
        load_tabular_data,
        resolve_file_path
    )
    from best_model_training import NumpyPredictorWrapper




class RHModelVersionComparator:
    """
    Kelas pembanding versi model RH dan pengelola promosi versi aktif (`best_model_rh`).
    """

    def __init__(
        self,
        base_models_dir: Optional[str] = None,
        data_path: str = DEFAULT_DATA_PATH,
        predictors: List[str] = PREDICTORS,
        target_col: str = PREDICTAND,
        registry_file: str = "model_version_registry.json",
        random_state: int = 42
    ):
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.base_models_dir = os.path.abspath(base_models_dir or self.script_dir)
        self.data_path = os.path.abspath(data_path)
        self.predictors = list(predictors)
        self.target_col = target_col
        self.registry_path = os.path.join(self.base_models_dir, registry_file)
        self.random_state = random_state

        self.report_csv_path = os.path.join(
            self.base_models_dir, "rh_model_comparison_report.csv"
        )
        self.plot_png_path = os.path.join(
            self.base_models_dir, "rh_model_version_comparison_plot.png"
        )

        self.registry: Dict[str, Any] = self._load_registry()
        self.benchmark_df: Optional[pl.DataFrame] = None

    def _load_registry(self) -> Dict[str, Any]:
        """Memuat registry JSON jika ada, atau menginisialisasi registry baru."""
        if os.path.exists(self.registry_path):
            try:
                with open(self.registry_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"[!] Gagal membaca registry {self.registry_path}: {e}. Membuat registry baru.")
        return {"current_best": None, "models": {}}

    def _save_registry(self):
        """Menyimpan pembaruan registry ke file JSON."""
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(self.registry, f, indent=2)

    def load_benchmark_data(self) -> pl.DataFrame:
        """
        Memuat dataset benchmark evaluasi menggunakan Polars (20% test split dengan random shuffle).
        """
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Dataset benchmark tidak ditemukan: {self.data_path}")

        raw_df = pl.read_csv(self.data_path)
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

        self.benchmark_df = processed_df.filter(null_filter)
        return self.benchmark_df

    def discover_model_versions(self) -> List[Dict[str, str]]:
        """
        Memindai seluruh direktori versi model di direktori dasar:
        Mencari folder seperti `RH_MODEL_YYYYMM` atau `best_model_rh`.
        """
        discovered = []
        entries = os.listdir(self.base_models_dir)

        for entry in entries:
            entry_path = os.path.join(self.base_models_dir, entry)
            if not os.path.isdir(entry_path):
                continue

            if entry.startswith("RH_MODEL_") or entry == "best_model_rh":
                pkl_candidates = [
                    f for f in os.listdir(entry_path)
                    if f.endswith(".pkl")
                ]

                if not pkl_candidates:
                    continue

                best_pkl = None
                for candidate in pkl_candidates:
                    if "Ensemble" in candidate or "best_model" in candidate or "Model" in candidate:
                        best_pkl = candidate
                        break
                if best_pkl is None:
                    best_pkl = pkl_candidates[0]

                pkl_path = os.path.join(entry_path, best_pkl)

                original_name = entry
                if entry == "best_model_rh":
                    recorded_orig = self.registry.get("current_best_original_name")
                    if recorded_orig:
                        original_name = recorded_orig
                    else:
                        original_name = "RH_MODEL_ORIGINAL"

                discovered.append({
                    "current_folder_name": entry,
                    "folder_path": entry_path,
                    "model_pkl_path": pkl_path,
                    "original_name": original_name
                })

        return discovered

    def evaluate_model_version(
        self,
        model_info: Dict[str, str],
        X_test: np.ndarray,
        y_test: np.ndarray,
        mswx_test: np.ndarray
    ) -> Dict[str, Any]:
        """Mengevaluasi satu versi model pada dataset uji benchmark."""
        pkl_path = model_info["model_pkl_path"]
        folder_name = model_info["current_folder_name"]
        orig_name = model_info["original_name"]

        try:
            with open(pkl_path, "rb") as f:
                raw_model = pickle.load(f)
            wrapper = NumpyPredictorWrapper(raw_model)

            preds = wrapper.predict(X_test)

            mae = float(mean_absolute_error(y_test, preds))
            rmse = float(root_mean_squared_error(y_test, preds))
            r2 = float(r2_score(y_test, preds))
            cc = float(pearsonr(y_test, preds)[0]) if np.std(preds) > 0 and np.std(y_test) > 0 else 0.0
            mean_bias = float(np.mean(preds - y_test))

            return {
                "folder_name": folder_name,
                "original_name": orig_name,
                "model_pkl_path": pkl_path,
                "test_R2": round(r2, 4),
                "test_RMSE": round(rmse, 4),
                "test_MAE": round(mae, 4),
                "test_Pearson_CC": round(cc, 4),
                "test_Mean_Bias": round(mean_bias, 4),
                "eval_status": "SUCCESS"
            }
        except Exception as e:
            print(f"[!] Gagal mengevaluasi model pada {folder_name}: {e}")
            return {
                "folder_name": folder_name,
                "original_name": orig_name,
                "model_pkl_path": pkl_path,
                "test_R2": -999.0,
                "test_RMSE": 999.0,
                "test_MAE": 999.0,
                "test_Pearson_CC": 0.0,
                "test_Mean_Bias": 0.0,
                "eval_status": f"ERROR: {str(e)}"
            }

    def compare_and_promote_best_model(self, dry_run: bool = False) -> pl.DataFrame:
        """
        Membandingkan seluruh versi model yang terdeteksi, menentukan pemenang,
        melakukan auto-rename, dan menghasilkan 'pekal_precip_raw.csv' dari best model.
        """
        print("================================================================================")
        print("     S2S PEKALONGAN - RELATIVE HUMIDITY (RH) MODEL VERSION COMPARATOR & SELECTION")
        print("================================================================================")

        # Step 1: Muat data uji benchmark
        if self.benchmark_df is None:
            self.load_benchmark_data()

        X_all = self.benchmark_df.select(self.predictors).to_numpy()
        y_all = self.benchmark_df.select(self.target_col).to_numpy().ravel()
        mswx_all = self.benchmark_df.select("mswx_relhum_pct").to_numpy().ravel()

        _, X_test, _, y_test, _, mswx_test = train_test_split(
            X_all, y_all, mswx_all, test_size=0.20, random_state=self.random_state, shuffle=True
        )

        base_mae = float(mean_absolute_error(y_test, mswx_test))
        base_rmse = float(root_mean_squared_error(y_test, mswx_test))
        base_r2 = float(r2_score(y_test, mswx_test))

        print(f"[+] Dataset Benchmark: {len(X_test)} sampel uji independen.")
        print(f"[+] Baseline Raw MSWX: R² = {base_r2:.4f} | RMSE = {base_rmse:.4f} | MAE = {base_mae:.4f}")

        # Step 2: Deteksi seluruh model
        models_found = self.discover_model_versions()
        if not models_found:
            print("[!] Tidak ditemukan model RH pada direktori:", self.base_models_dir)
            return pl.DataFrame()

        print(f"\n[+] Terdeteksi {len(models_found)} versi model untuk dievaluasi komparatif:")
        for m in models_found:
            print(f"    - Folder: {m['current_folder_name']} (Asal: {m['original_name']})")

        # Step 3: Evaluasi seluruh model
        evaluation_results = []
        for m in models_found:
            res = self.evaluate_model_version(m, X_test, y_test, mswx_test)
            evaluation_results.append(res)

        sorted_results = sorted(
            evaluation_results,
            key=lambda x: (x["test_R2"], -x["test_RMSE"]),
            reverse=True
        )

        df_comparison = pl.DataFrame(sorted_results)
        df_comparison.write_csv(self.report_csv_path)
        print(f"\n[✓] Laporan komparasi versi disimpan di: {self.report_csv_path}")

        winner = sorted_results[0]
        winner_orig_name = winner["original_name"]

        print("\n================================================================================")
        print("                           HASIL KOMPARASI MODEL RH                            ")
        print("================================================================================")
        print(df_comparison.select(["original_name", "folder_name", "test_R2", "test_RMSE", "test_MAE", "test_Pearson_CC"]))
        print("================================================================================")
        print(f"  [★ MODEL PEMENANG TERPILIH]: {winner_orig_name}")
        print(f"  Test R²: {winner['test_R2']:.4f} | Test RMSE: {winner['test_RMSE']:.4f} | Test MAE: {winner['test_MAE']:.4f}")
        print("================================================================================")

        # Step 4: Eksekusi Auto-Renaming
        if not dry_run:
            self._apply_autorenaming(winner, models_found)
            # Step 5: Terapkan best model untuk membuat pekal_precip_raw.csv & pklg_rh_corrected.csv
            self.generate_pekal_precip_raw()
            self.generate_pklg_rh_corrected()
        else:
            print("[INFO] Mode dry-run aktif. Folder tidak diubah namanya.")

        # Step 6: Visualisasi Plot Perbandingan
        self._plot_version_comparison(sorted_results, base_r2, base_rmse, base_mae)

        return df_comparison

    def _apply_autorenaming(self, winner: Dict[str, Any], all_models: List[Dict[str, str]]):
        """
        Menjalankan mekanisme auto-rename:
        1. Kembalikan folder `best_model_rh` lama ke nama aslinya jika bukan pemenang.
        2. Ubah nama folder model pemenang menjadi `best_model_rh`.
        3. Perbarui registry metadata JSON.
        """
        best_target_path = os.path.join(self.base_models_dir, "best_model_rh")
        winner_orig_name = winner["original_name"]
        winner_curr_folder = winner["folder_name"]
        winner_curr_path = os.path.join(self.base_models_dir, winner_curr_folder)

        print("\n[+] Menjalankan mekanisme Auto-Renaming Model...")

        if winner_curr_folder == "best_model_rh":
            print(f"[✓] Model '{winner_orig_name}' sudah berstatus 'best_model_rh'. Tidak perlu rename.")
            self.registry["current_best"] = "best_model_rh"
            self.registry["current_best_original_name"] = winner_orig_name
            self.registry["last_evaluated_at"] = datetime.now().isoformat()
            self._save_registry()
            return

        if os.path.exists(best_target_path):
            old_best_orig = self.registry.get("current_best_original_name", "RH_MODEL_PREVIOUS")
            old_best_target_path = os.path.join(self.base_models_dir, old_best_orig)

            if os.path.exists(old_best_target_path) and old_best_target_path != best_target_path:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                old_best_target_path = os.path.join(self.base_models_dir, f"{old_best_orig}_{ts}")

            print(f"--> [RESTORE] Mengembalikan model best lama: '{best_target_path}' -> '{old_best_target_path}'")
            shutil.move(best_target_path, old_best_target_path)

        print(f"--> [PROMOTE] Menjadikan model pemenang: '{winner_curr_path}' -> '{best_target_path}'")
        shutil.move(winner_curr_path, best_target_path)

        target_pkl = os.path.join(best_target_path, "best_model_rh.pkl")
        src_pkl = os.path.join(best_target_path, os.path.basename(winner["model_pkl_path"]))
        if os.path.exists(src_pkl) and src_pkl != target_pkl:
            shutil.copy2(src_pkl, target_pkl)

        self.registry["current_best"] = "best_model_rh"
        self.registry["current_best_original_name"] = winner_orig_name
        self.registry["last_promoted_at"] = datetime.now().isoformat()
        self.registry["winner_metrics"] = {
            "test_R2": winner["test_R2"],
            "test_RMSE": winner["test_RMSE"],
            "test_MAE": winner["test_MAE"],
            "test_Pearson_CC": winner["test_Pearson_CC"]
        }
        self._save_registry()
        print(f"[✓] Status best_model_rh berhasil dialihkan ke: '{winner_orig_name}'!")

    def load_benchmark_data(self) -> pl.DataFrame:
        """
        Memuat dataset benchmark evaluasi menggunakan Polars (20% test split dengan random shuffle).
        """
        resolved = resolve_file_path(self.data_path)
        if not os.path.exists(resolved):
            raise FileNotFoundError(f"Dataset benchmark tidak ditemukan: {self.data_path}")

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

        clean_df = processed_df.filter(null_filter)

        # 80/20 train/test split konsisten dengan model training
        df_train, df_test = train_test_split(clean_df.to_pandas(), test_size=0.2, random_state=42, shuffle=True)
        self.benchmark_df = pl.DataFrame(df_test)
        return self.benchmark_df

    def apply_model_to_dataset(
        self,
        input_csv_path: str,
        output_csv_path: str,
        model_pkl_path: Optional[str] = None,
        dataset_label: str = "dataset"
    ) -> pl.DataFrame:
        """
        Fungsi umum untuk menerapkan model RH ke dataset dan menambahkan kolom 'mswx_rh_corrected'.
        """
        if model_pkl_path is None or not os.path.exists(model_pkl_path):
            model_pkl_path = os.path.join(self.base_models_dir, "best_model_rh.pkl")
            if not os.path.exists(model_pkl_path):
                model_pkl_path = os.path.join(self.base_models_dir, "best_model_rh", "Ensemble_RH_Correction_Model.pkl")

        if not os.path.exists(model_pkl_path):
            print(f"[!] File model pickle tidak ditemukan di: {model_pkl_path}")
            return pl.DataFrame()

        resolved_in = resolve_file_path(input_csv_path)
        print(f"\n[+] Menerapkan model '{os.path.basename(model_pkl_path)}' ke '{os.path.basename(resolved_in)}' -> '{os.path.basename(output_csv_path)}' ({dataset_label})...")

        with open(model_pkl_path, "rb") as f:
            raw_model = pickle.load(f)
        model = NumpyPredictorWrapper(raw_model)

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
            preds = model.predict(X_infer)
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

        out_p = Path(output_csv_path)
        os.makedirs(out_p.parent, exist_ok=True)
        df_out.write_parquet(out_p.with_suffix(".parquet"), compression="zstd")
        print(f"[✓] File berhasil disimpan di: {out_p.with_suffix('.parquet')}")
        return df_out

    def generate_pekal_rh_raw(
        self,
        model_pkl_path: Optional[str] = None,
        output_csv_path: Optional[str] = None
    ) -> pl.DataFrame:
        """
        Menerapkan model RH pemenang (best_model_rh) ke dataset pekal_rh_raw.parquet,
        menambahkan kolom baru 'mswx_rh_corrected', dan menyimpannya langsung ke 'pekal_rh_raw.parquet'.
        """
        if output_csv_path is None:
            output_csv_path = self.data_path

        df_out = self.apply_model_to_dataset(
            input_csv_path=self.data_path,
            output_csv_path=output_csv_path,
            model_pkl_path=model_pkl_path,
            dataset_label="pekal_rh_raw.parquet (In-Place Update with mswx_rh_corrected)"
        )
        return df_out

    # Alias untuk kompatibilitas mundur
    generate_pekal_precip_raw = generate_pekal_rh_raw

    def generate_pklg_rh_corrected(
        self,
        model_pkl_path: Optional[str] = None,
        input_csv_path: Optional[str] = None,
        output_csv_path: Optional[str] = None
    ) -> Optional[pl.DataFrame]:
        """
        Menerapkan model RH pemenang (best_model_rh) ke data spasial 2,500 grid pklg_input_rh.parquet
        dan menyimpannya sebagai pklg_rh_corrected.parquet dengan kolom baru 'mswx_rh_corrected'.
        """
        if input_csv_path is None:
            input_csv_path = DEFAULT_PKLG_GRID_PATH
        if output_csv_path is None:
            output_csv_path = DEFAULT_PKLG_RH_CORRECTED_PATH

        resolved_grid = resolve_file_path(input_csv_path)
        if not os.path.exists(resolved_grid):
            print(f"[!] File masukan grid tidak ditemukan di: {resolved_grid}. Melewati pklg_rh_corrected.")
            return None

        df_out = self.apply_model_to_dataset(
            input_csv_path=resolved_grid,
            output_csv_path=output_csv_path,
            model_pkl_path=model_pkl_path,
            dataset_label="pklg_rh_corrected.parquet"
        )
        return df_out

    def _plot_version_comparison(
        self,
        sorted_results: List[Dict[str, Any]],
        base_r2: float,
        base_rmse: float,
        base_mae: float
    ):
        """Membuat visualisasi grafik batang komparasi performa seluruh versi model."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        plt.subplots_adjust(wspace=0.3)

        model_labels = [r["original_name"] for r in sorted_results]
        r2_vals = [r["test_R2"] for r in sorted_results]
        rmse_vals = [r["test_RMSE"] for r in sorted_results]
        mae_vals = [r["test_MAE"] for r in sorted_results]

        # 1. R2 Score
        ax1 = axes[0]
        bars1 = ax1.bar(model_labels, r2_vals, color="#2ecc71", alpha=0.85, width=0.45)
        ax1.axhline(base_r2, color="red", linestyle="--", label=f"Baseline Raw MSWX ({base_r2:.3f})")
        ax1.set_title("Test $R^2$ Score (Higher = Better)", fontweight="bold")
        ax1.set_ylabel("$R^2$")
        ax1.set_xticks(range(len(model_labels)))
        ax1.set_xticklabels(model_labels, rotation=25, ha="right")
        ax1.grid(True, axis="y", linestyle=":", alpha=0.6)
        ax1.legend(loc="lower right")
        for bar in bars1:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., h + 0.01, f"{h:.4f}", ha="center", va="bottom", fontsize=9)

        # 2. RMSE
        ax2 = axes[1]
        bars2 = ax2.bar(model_labels, rmse_vals, color="#e74c3c", alpha=0.85, width=0.45)
        ax2.axhline(base_rmse, color="red", linestyle="--", label=f"Baseline Raw MSWX ({base_rmse:.2f}%)")
        ax2.set_title("Test RMSE (%) (Lower = Better)", fontweight="bold")
        ax2.set_ylabel("RMSE (%)")
        ax2.set_xticks(range(len(model_labels)))
        ax2.set_xticklabels(model_labels, rotation=25, ha="right")
        ax2.grid(True, axis="y", linestyle=":", alpha=0.6)
        ax2.legend(loc="upper right")
        for bar in bars2:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., h + 0.05, f"{h:.2f}%", ha="center", va="bottom", fontsize=9)

        # 3. MAE
        ax3 = axes[2]
        bars3 = ax3.bar(model_labels, mae_vals, color="#3498db", alpha=0.85, width=0.45)
        ax3.axhline(base_mae, color="red", linestyle="--", label=f"Baseline Raw MSWX ({base_mae:.2f}%)")
        ax3.set_title("Test MAE (%) (Lower = Better)", fontweight="bold")
        ax3.set_ylabel("MAE (%)")
        ax3.set_xticks(range(len(model_labels)))
        ax3.set_xticklabels(model_labels, rotation=25, ha="right")
        ax3.grid(True, axis="y", linestyle=":", alpha=0.6)
        ax3.legend(loc="upper right")
        for bar in bars3:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., h + 0.05, f"{h:.2f}%", ha="center", va="bottom", fontsize=9)


        plt.suptitle("S2S Pekalongan - RH Model Versions Benchmark Performance Comparison", fontsize=14, fontweight="bold", y=1.02)
        plt.savefig(self.plot_png_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"[✓] Grafik komparasi performa versi disimpan di: {self.plot_png_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="S2S Pekalongan RH Model Version Comparator & Selection CLI"
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default=None,
        help="Direktori root tempat folder versi-versi model berada"
    )
    parser.add_argument(
        "--benchmark-data",
        type=str,
        default=DEFAULT_DATA_PATH,
        help="Path ke dataset CSV evaluasi benchmark"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Jalankan evaluasi tanpa merename folder model"
    )

    args = parser.parse_args()

    comparator = RHModelVersionComparator(
        base_models_dir=args.models_dir,
        data_path=args.benchmark_data
    )
    comparator.compare_and_promote_best_model(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
