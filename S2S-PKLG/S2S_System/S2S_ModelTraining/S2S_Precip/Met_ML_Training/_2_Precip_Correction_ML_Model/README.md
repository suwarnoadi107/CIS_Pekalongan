# S2S Pekalongan - Precipitation (CH) Bias Correction Machine Learning Model

Modul ini melakukan pelatihan, pencarian hyperparameter (*GridSearchCV 5-Fold CV*), seleksi model dasar (*base model selection*), pembuatan model *Ensemble Stacking (MLP)* dengan transformasi **log-scale** dan **Min-Max Normalization**, serta **pembandingan berkala antar-versi model (Model Version Comparator & Auto-Renaming `best_model_precip`)** untuk koreksi bias data curah hujan harian (**Precipitation Correction**) di wilayah Pekalongan.

Model ini dibangun sebagai **Machine Learning Regresi Tabular Standar** (*non-time series*, tanpa fitur lag/lead) dengan data splitting acak (*shuffle*) dan validasi silang 5-Fold KFold CV. Seluruh operasi data menggunakan **Polars**.

---

## 📌 Spesifikasi & Ketentuan Model

1. **Dataset Latih**:
   - [`Met_ML_Training/_DATASET_NEW/_ML_DATA/pekal_precip_raw.csv`](file:///mnt/c/Users/adwar/Downloads/S2S-PKLG/S2S_System/Met_ML_Training/_DATASET_NEW/_ML_DATA/pekal_precip_raw.csv)

2. **Prediktor (9 Fitur Tetap)**:
   - `mswep_precip_mm` : Curah hujan harian reanalisis MSWEP V2.80 (mm) *(dikenakan `log_scale` & `MinMaxScaler`)*
   - `chirps_precip_mm` : Curah hujan harian satelit CHIRPS V3 (mm) *(dikenakan `log_scale` & `MinMaxScaler`)*
   - `mswep_precip_3d_acc_mm` : Akumulasi curah hujan 3 hari MSWEP (mm) *(dikenakan `MinMaxScaler`)*
   - `chirps_precip_3d_acc_mm` : Akumulasi curah hujan 3 hari CHIRPS (mm) *(dikenakan `MinMaxScaler`)*
   - `mswx_rh_corrected` : Kelembapan relatif hasil koreksi model RH ML (%) *(dikenakan `MinMaxScaler`)*
   - `Longitude` : Bujur koordinat lokasi (°E) *(tanpa scaling)*
   - `Latitude` : Lintang koordinat lokasi (°S) *(tanpa scaling)*
   - `elev` : Elevasi topografi DEM SRTM 30m (meter) *(dikenakan `MinMaxScaler`)*
   - `relief_10km` : Kekasaran medan/relief radius 10 km (meter) *(dikenakan `MinMaxScaler`)*

3. **Prediktan (Target Pelatihan)**:
   - `precip_acc_mm` : Observasi akumulasi curah hujan harian aktual stasiun cuaca AWS BMKG (mm) *(dikenakan `log_scale`, tanpa Min-Max scaling)*

4. **Rumus Log-Scale & Normalisasi**:
   ```python
   log_val = 0.01

   def log_scale(kol, log_val=0.01):
       kol = np.log(kol + log_val) - np.log(log_val)
       return kol

   def inv_log_scale(kol, log_val=0.01):
       return np.maximum(0.0, np.exp(kol + np.log(log_val)) - log_val)
   ```
   - **Log-Scale**: Diterapkan pada target `precip_acc_mm` serta prediktor `mswep_precip_mm` dan `chirps_precip_mm`.
   - **Min-Max Normalization**: Dilakukan setelah tahap `log_scale` pada seluruh fitur prediktor kecuali `Longitude` dan `Latitude`.

5. **Metode Ensemble**:
   - **Stacking Regressor** dengan **Multi-Layer Perceptron (`MLPRegressor`)** sebagai *final estimator / meta-learner* (`hidden_layer_sizes=(128, 64, 32)`).
   - Validasi internal stacking menggunakan **5-Fold KFold Cross Validation**.

6. **Mekanisme Version Comparator & Auto-Rename**:
   - Modul `model_comparator.py` memindai seluruh folder model (`PRECIP_MODEL_YYYYMM`, `best_model_precip`, dll.).
   - Seluruh model diuji pada data uji patokan (*benchmark test set*) yang sama secara independen dalam skala log dan skala milimeter aktual.
   - **Kriteria Pemenang**: $R^2$ tertinggi (primer) dan $RMSE$ terendah (sekunder).
   - **Auto-Rename**:
     - Model terbaik otomatis dinamai menjadi **`best_model_precip`** (folder dan model pickle siap pakai).
     - Jika model `best_model_precip` sebelumnya tergeser posisinya, folder tersebut otomatis di-restore kembali ke nama aslinya (misal: `PRECIP_MODEL_202607`).
     - Histori dicatat secara persisten pada `model_version_registry.json`.

---

## 📁 Struktur Berkas

```text
_2_Precip_Correction_ML_Model/
├── __init__.py                  # Inisialisasi package dan ekspor modul
├── model_config.py              # Konfigurasi model, log_scale, transformer, & pool algoritma
├── base_model_selection.py      # Seleksi backward elimination Stacking MLP & cross-validation
├── best_model_training.py       # Evaluasi metrik lengkap & visualisasi diagnostik (plot 2x2)
├── model_comparator.py          # Pembanding versi model & auto-renaming best_model_precip
├── apply_best_precip_model.py   # CLI inferensi model terbaik ke pekal_precip & grid pklg
├── main.py                      # Script eksekusi utama (CLI orchestrator)
├── model_version_registry.json  # Registry pelacak histori & status versi model
└── README.md                    # Dokumentasi modul
```

---

## 🚀 Panduan Penggunaan Script (CLI)

### 1. Menjalankan Pelatihan Model Terbaru
```bash
python Met_ML_Training/_2_Precip_Correction_ML_Model/main.py
```

### 2. Menjalankan Pelatihan Sekaligus Membandingkan & Update `best_model_precip`
```bash
python Met_ML_Training/_2_Precip_Correction_ML_Model/main.py --compare
```

### 3. Menjalankan dengan Hyperparameter Tuning (GridSearchCV KFold) + Compare
```bash
python Met_ML_Training/_2_Precip_Correction_ML_Model/main.py --tune --compare
```

### 4. Menjalankan HANYA Pembandingan Antar-Versi Model yang Sudah Ada
```bash
python Met_ML_Training/_2_Precip_Correction_ML_Model/model_comparator.py
```

### 5. Mengaplikasikan Model Terbaik ke Dataset
```bash
python Met_ML_Training/_2_Precip_Correction_ML_Model/apply_best_precip_model.py
```

---

## 📊 Keluaran Pipeline

1. **`best_model_precip/`**: Folder aktif berisi model terbaik terpilih (`best_model_precip.pkl`, wrapper transformer, dan ringkasan metrik).
2. **`pekal_result_raw.parquet`**: Dataset stasiun lapangan dengan kolom baru hasil koreksi `precip_corrected_mm` dan `error_precip_mm`.
3. **`pklg_ch_corrected.parquet`**: Dataset grid spasial 2.500 titik Pekalongan dengan kolom baru hasil koreksi `precip_corrected_mm`.
4. **`precip_model_comparison_report.csv`**: Tabel perbandingan metrik seluruh versi model yang terdeteksi (termasuk skor CSI dan POD per ambang batas).
5. **`precip_detection_scores_report.csv`**: Laporan matriks kontingensi lengkap (N, Obs, Pred, Hits, FA, Miss, POD, FAR, CSI, HSS, ETS, FBI) pada 6 rentang intensitas hujan ($[0.5, 1.0)$, $[1.0, 2.5)$, $[2.5, 10.0)$, $[10.0, 20.0)$, $[20.0, 50.0)$, $\ge 50.0\text{ mm}$) dan ambang kumulatif ($\ge 0.5\text{ mm}$).
6. **`precip_model_version_comparison_plot.png`**: Grafik batang perbandingan $R^2$, $RMSE$, dan $MAE$ antar versi vs baseline satelit MSWEP.
7. **`precip_detection_scores_plot.png`**: Grafik khusus perbandingan kemampuan deteksi hujan (CSI, POD, dan FAR) antar versi model vs baseline MSWEP.
8. **`model_version_registry.json`**: File JSON pelacak metadata model terbaik dan riwayat pembaruan nama.
