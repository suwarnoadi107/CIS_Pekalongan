# AWQM Model Training Automatic (Daily Forecasting Pipeline)

Modul otomatisasi pengolahan data, kontrol kualitas, rekayasa fitur, dan pelatihan model *Machine Learning* untuk sistem prakiraan harian (*daily forecasting*) kualitas air dan meteorologi pesisir Pekalongan, Jawa Tengah berbasis stasiun **AWQ (Automatic Water Quality)**, **AWS (Automatic Weather Station)**, dan data kelautan **Copernicus Marine Service (CMEMS)**.

---

## 📌 Deskripsi Arsitektur Pipeline

Pipeline ini terbagi menjadi 4 modul utama yang berjalan secara sekuensial dan terotomatisasi:

```text
AWQM_MODEL_TRAINING_AUTOMATIC/
├── _0_DATA_RETRIEVAL/             # Stage 0: Pengambilan data berkala ZCRA & Copernicus Marine
│   ├── awqs_retrieval.py                 # Scraper observasi HTTP & CSRF
│   ├── automate_retrieval.py             # Unduh berkas batch ZCRA
│   ├── automate_merge.py                 # Penggabung dataset ke _1_DATA_QC/DATASET
│   ├── run_retrieval_and_merge.py        # Runner integrasi observasi & kelautan
│   ├── DATASET_V0/                       # Data baseline AWQ, AWS & Marine
│   └── _0_COPERNICUS_RETRIEVAL/          # Modul ekstraksi data laut Copernicus CMEMS
│       ├── config.py                     # Konfigurasi stasiun, variabel & konversi unit
│       ├── automate_marine_model_retrieval.py # In-memory cloud streaming (Tanpa NetCDF)
│       └── ARCHIVE/                      # Arsip berkas kelautan berlabel rentang tanggal
├── _1_DATA_QC/                    # Stage 1: Quality Control data harian & imputasi cerdas
│   ├── rules.py                          # Batas fisik domain, threshold MAD & flatline
│   ├── run_pipeline.py                   # Runner eksekusi QC harian
│   ├── DATASET/                          # Folder masukan dataset mentah
│   └── CLEAN_DATASET/                    # Folder keluaran dataset terverifikasi bersih
├── _2_DATA_PREPROCESS/            # Stage 2: Feature engineering harian (lags, siklis kalender, rolling)
│   ├── data_preprocessing.py             # Script komputasi fitur lag harian (t-1 s.d. t-7)
│   └── PROCESSED_DATA/                   # Matriks fitur siap latih & inferensi
├── _3_MODEL_TRAIN/                # Stage 3: Seleksi ensemble model, TimeSeriesSplit & evaluasi lead time
│   ├── base_model_selection.py           # Komparasi model dasar per lead time
│   ├── best_model_training.py            # Pelatihan ensemble terbaik & penyimpanan model (.pkl)
│   └── NOWCAST_MODEL_*/                  # Folder arsip artefak model & metrik performa
├── scripts/                       # Shell runners per-variabel & per-stasiun
├── config.py                      # Konfigurasi pasangan stasiun target & fitur cuaca
├── main.py                        # Runner modul preprocessing & model training (CLI)
├── requirements.txt               # Daftar dependensi modul
└── .gitignore                     # Aturan ignoransi Git
```

---

## 🌊 Integrasi Data Kelautan Copernicus Marine (`_0_COPERNICUS_RETRIEVAL`)

Modul pengambilan data laut Copernicus CMEMS secara otomatis mengunduh dan menyusun berkas:
1. `MARINE_AWQ1_AWQ2.csv` (Bujur: 109.6610, Lintang: -6.8470)
2. `MARINE_AWQ3.csv` (Bujur: 109.7090, Lintang: -6.8590)

### 10 Parameter Standar Luaran:
`time`, `lon`, `lat`, `salinitas`, `do`, `tide_min`, `tide_avg`, `tide_max`, `sea_water_temp`, `ph`

- **Nol Jejak NetCDF**: Pengambilan data dilakukan secara *streaming in-memory* Zarr dari cloud Copernicus, sehingga **tidak meninggalkan berkas biner `.nc` di hard disk**.
- **Sinkronisasi Otomatis**: Data disimpan serentak di `_0_DATA_RETRIEVAL/DATASET_V0/`, `_1_DATA_QC/DATASET/`, dan salinan arsip berstempel waktu di `_0_COPERNICUS_RETRIEVAL/ARCHIVE/`.

---

## ⚙️ Rincian Modul & Alur Kerja

### 1. Data Retrieval (`_0_DATA_RETRIEVAL`)
- Mengunduh data berkala observasi ZCRA (AWQ1, AWQ2, AWQ3, AWS1, AWS2).
- Mengunduh data kelautan Copernicus harian (Fisika, Biokimia DO, Biokimia pH, dan Pasang Surut).
- Menggabungkan baseline `DATASET_V0` dengan log observasi baru ke folder `_1_DATA_QC/DATASET`.

### 2. Data Quality Control (`_1_DATA_QC`)
- **Validasi Batas Fisik**: Memeriksa batas domain fisik variabel lingkungan perairan dan cuaca.
- **Deteksi Anomali**: Menggunakan *Filter Hampel* (rolling median + MAD), penanganan sensor macet (*flatline*), dan lonjakan mendadak (*step jump*).
- **Imputasi Cerdas Berbasis Waktu**: Pengisian nilai hilang (*missing values*) untuk jeda pendek menggunakan interpolasi linier.
- Menyimpan hasil ke `_1_DATA_QC/CLEAN_DATASET`.

### 3. Data Preprocessing (`_2_DATA_PREPROCESS`)
- **Encoding Siklis Kalender**: Komponen $\sin$ dan $\cos$ untuk hari dalam tahun (*day of year*) dan bulan.
- **Daily Lag Features**: Ekstrak riwayat nilai variabel target dan cuaca harian ($t-1$ hingga $t-7$).
- **Rolling Window Statistics**: Rata-rata bergerak, nilai minimum, dan nilai maksimum harian (rentang 3 hari dan 7 hari).
- Menghasilkan matriks siap latih di `_2_DATA_PREPROCESS/PROCESSED_DATA/`.

### 4. Model Training & Selection (`_3_MODEL_TRAIN`)
- **Model Pool**: Random Forest, Gradient Boosting, LightGBM, XGBoost, CatBoost, AdaBoost, Bagging, Ridge/Lasso Regression.
- **Evaluasi Multi-Horizon**: Model dilatih untuk memprediksi rentang harian ke depan ($t+1, t+2, \dots, t+7$).
- **Backward Elimination Ensemble**: Memilih kombinasi regressor paling optimal untuk tiap horizon waktu.
- **Metrik Evaluasi**: Mengukur MAE, RMSE, $R^2$, dan Pearson Correlation ($CC$). Model disimpan dalam format `.pkl`.

---

## 🚀 Panduan Eksekusi

### 1. Menjalankan Pipeline Lengkap via Main Runner
```bash
# Menjalankan preprocessing dan pelatihan model untuk seluruh stasiun
python3 main.py --action all

# Hanya menjalankan preprocessing
python3 main.py --action preprocess

# Hanya melatih model Machine Learning
python3 main.py --action train
```

### 2. Menjalankan Retrieval Data Kelautan Copernicus Saja
```bash
cd _0_DATA_RETRIEVAL/_0_COPERNICUS_RETRIEVAL
python3 automate_marine_model_retrieval.py --start-date 2025-09-04 --end-date 2026-04-23
```

### 3. Menjalankan Daily Quality Control Saja
```bash
cd _1_DATA_QC
python3 run_pipeline.py
```

### 4. Menjalankan Eksekusi Modular Per Stasiun
```bash
# Training AWQ1
./scripts/run_preprocess_and_train_awq1.sh

# Training AWQ2
./scripts/run_preprocess_and_train_awq2.sh

# Training AWQ3
./scripts/run_preprocess_and_train_awq3.sh
```

---

## ⏰ Konfigurasi Crontab Otomatisasi

Untuk mengotomatisasi siklus data dan pelatihan model pada lingkungan Linux:

```cron
# 1. Retrieval & Merge Harian (Setiap Hari Jam 06:00 Pagi)
0 6 * * * cd /mnt/c/Users/adwar/Downloads/AWQM_FORECAST_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/_0_DATA_RETRIEVAL && /usr/bin/python3 run_retrieval_and_merge.py --with-marine >> pipeline.log 2>&1

# 2. Daily Quality Control (Setiap Hari Jam 06:30 Pagi)
30 6 * * * cd /mnt/c/Users/adwar/Downloads/AWQM_FORECAST_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/_1_DATA_QC && /usr/bin/python3 run_pipeline.py >> pipeline.log 2>&1

# 3. Retraining Siklus Model (Tanggal 1 Bulan Juni & Desember Jam 01:00 Pagi)
0 1 1 6,12 * cd /mnt/c/Users/adwar/Downloads/AWQM_FORECAST_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC && /bin/bash run_preprocess_and_train.sh >> cron_training.log 2>&1
```
