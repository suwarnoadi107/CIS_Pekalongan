# S2S Pekalongan - Relative Humidity (RH) Bias Correction Machine Learning Model

Modul ini melakukan pelatihan, pencarian parameter (*hyperparameter tuning*), seleksi model dasar (*base model selection*), pembuatan model *Ensemble Stacking (MLP)*, serta **pembandingan berkala antar-versi model (Model Version Comparator & Auto-Renaming `best_model_rh`)** untuk koreksi bias data kelembapan relatif harian (**RH Correction**) di wilayah Pekalongan.

Model ini dibangun sebagai **Machine Learning Regresi Tabular Standar** (*non-time series*, tanpa fitur lag/lead) dengan data splitting acak (*shuffle*) dan validasi silang 5-Fold KFold CV. Seluruh operasi data menggunakan **Polars**.

---

## 📌 Spesifikasi & Ketentuan Model

1. **Prediktor (Fitur Tetap)**:
   - `Longitude` : Bujur koordinat lokasi (°E)
   - `Latitude` : Lintang koordinat lokasi (°S)
   - `mswx_relhum_pct` : Kelembapan relatif dari reanalisis MSWX (%)
   - `elev` : Elevasi topografi (meter)
   - `dist_coast_km` : Jarak ke garis pantai (km)
   - `hillshade` : Indeks pencahayaan bayangan topografi

2. **Prediktan (Target)**:
   - `rh_percent` : Observasi kelembapan relatif in-situ AWS/PWS (%)

3. **Metode Ensemble**:
   - **Stacking Regressor** dengan **Multi-Layer Perceptron (`MLPRegressor`)** sebagai *final estimator / meta-learner* (`hidden_layer_sizes=(128, 64, 32)`).
   - Validasi internal stacking menggunakan **5-Fold KFold Cross Validation**.
   - Tanpa menyertakan `VotingRegressor` pada seleksi model.

4. **Sifat Regresi & Pra-pemrosesan Data**:
   - **Regresi Tabular Standar**: Tidak menerapkan unsur time series (tanpa lag/lead).
   - Pembagian data latih/uji acak (80% Train, 20% Test dengan `shuffle=True`).
   - **Tanpa Normalisasi / Standarisasi** (*no feature scaling*).
   - Seluruh operasi ingest, filtering, slicing, dan logging tabel menggunakan **Polars** (`polars.DataFrame`).

5. **Mekanisme Version Comparator & Auto-Rename**:
   - Modul `model_comparator.py` memindai seluruh folder model (`RH_MODEL_YYYYMM`, `best_model_rh`, dll.).
   - Seluruh model diuji pada data uji patokan (*benchmark test set*) yang sama secara independen.
   - **Kriteria Pemenang**: $R^2$ tertinggi (primer) dan $RMSE$ terendah (sekunder).
   - **Auto-Rename**:
     - Model terbaik otomatis dinamai menjadi **`best_model_rh`** (folder dan model pickle siap pakai untuk *next step*).
     - Jika model `best_model_rh` sebelumnya tergeser posisinya, folder tersebut otomatis di-rename kembali ke **nama aslinya** (misal: `RH_MODEL_202607`).
     - Histori dan status dicatat secara persisten pada `model_version_registry.json`.

---

## 📁 Struktur Berkas

```text
_1_RH_Correction_ML_Model/
├── __init__.py               # Inisialisasi package dan ekspor modul
├── model_config.py           # Konfigurasi model, pool algoritma, KFold CV, & direktori
├── base_model_selection.py   # Seleksi backward elimination Stacking MLP & checkpoint recovery
├── best_model_training.py    # Evaluasi metrik lengkap & visualisasi diagnostik (plot 2x2)
├── model_comparator.py       # Pembanding versi model & auto-renaming best_model_rh
├── main.py                   # Script eksekusi utama (CLI orchestrator)
├── model_version_registry.json # Registry pelacak histori & status versi model
└── README.md                 # Dokumentasi modul
```

---

## 🚀 Panduan Penggunaan Script (CLI)

### 1. Menjalankan Pelatihan Model Terbaru
```bash
python main.py
```

### 2. Menjalankan Pelatihan Sekaligus Membandingkan & Update `best_model_rh`
```bash
python main.py --compare
```

### 3. Menjalankan dengan Hyperparameter Tuning (GridSearchCV KFold) + Compare
```bash
python main.py --tune --compare
```

### 4. Menjalankan HANYA Pembandingan Antar-Versi Model yang Sudah Ada
```bash
python model_comparator.py
```

### 5. Mode Simulasi Komparasi Tanpa Mengubah Nama Folder (*Dry-Run*)
```bash
python model_comparator.py --dry-run
```

---

## 📊 Keluaran Pipeline

1. **`best_model_rh/`**: Folder aktif berisi model terbaik terpilih (`best_model_rh.pkl` dan ringkasan metrik).
2. **`rh_model_comparison_report.csv`**: Tabel perbandingan metrik seluruh versi model yang terdeteksi.
3. **`rh_model_version_comparison_plot.png`**: Grafik batang perbandingan $R^2$, $RMSE$, dan $MAE$ antar versi vs baseline MSWX.
4. **`model_version_registry.json`**: File JSON pelacak metadata model terbaik dan riwayat pembaruan nama.
