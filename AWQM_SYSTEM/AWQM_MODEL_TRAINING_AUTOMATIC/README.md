# AWQM Model Training Automatic (Nowcasting System)

Sistem otomatisasi pelatihan model *Machine Learning* untuk prakiraan (*nowcasting*) kualitas air dan meteorologi pesisir (Pekalongan, Jawa Tengah) berbasis stasiun pemantauan **AWQ (Automatic Water Quality)** dan **AWS (Automatic Weather Station)**.

---

## 📌 Deskripsi Arsitektur Pipeline

Pipeline ini terbagi menjadi 4 tahap utama yang berjalan secara sekuensial dan terotomatisasi:

```text
AWQM_MODEL_TRAINING_AUTOMATIC/
├── _0_DATA_RETRIEVAL/             # Stage 0: Pengambilan data triwulanan dari ZCRA & penggabungan dataset
├── _1_DATA_QC/                    # Stage 1: Preprocessing, deteksi anomali, & imputasi data bersih
├── _2_DATA_PREPROCESS/            # Stage 2: Feature engineering, siklis waktu, lag features, & rolling stats
├── _3_MODEL_TRAIN/                # Stage 3: Seleksi ensemble model, TimeSeriesSplit, & evaluasi lead time (t+1 .. t+24)
├── scripts/                       # Directory penyimpanan seluruh script shell runner (Per-Variabel, Per-Stasiun, & Master)
│   ├── run_preprocess_and_train.sh       # Master runner orchestrator (AWQ1 + AWQ2 + AWQ3 + Selection)
│   ├── run_preprocess_and_train_awq1.sh  # Orchestrator per stasiun AWQ1 - AWS2
│   ├── run_preprocess_and_train_awq2.sh  # Orchestrator per stasiun AWQ2 - AWS2
│   ├── run_preprocess_and_train_awq3.sh  # Orchestrator per stasiun AWQ3 - AWS1
│   ├── run_awq1_*.sh                     # Script runner per-variabel granular AWQ1 (9 script .sh)
│   └── run_awq2_*.sh                     # Script runner per-variabel granular AWQ2 (8 script .sh)
├── config.py                      # Definisi variabel stasiun & predictor cuaca
├── main.py                        # Runner modul preprocessing & model training (CLI & Fallback mode)
├── run_preprocess_and_train.sh    # Root wrapper script (Meneruskan ke scripts/run_preprocess_and_train.sh)
├── requirements.txt               # Daftar dependensi Python
└── .gitignore                     # Konfigurasi ignoransi berkas git
```

---

## 🔗 Pasangan Stasiun & Script Shell Per Variabel (`scripts/`)

Untuk mencegah terjadinya *timeout* atau *Out-of-Memory (OOM)* pada lingkungan dengan eksekusi terbatas (seperti GitHub Actions, Crontab, atau CI/CD Runner), eksekusi training dipisah secara granular per variabel dan per stasiun di dalam folder [`scripts/`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts):

### 1. Pasangan Stasiun AWQ1 - AWS2
| Variabel Target | Script Shell Runner Per Variabel |
|---|---|
| Pasang Surut (cm) | [`scripts/run_awq1_pasang_surut.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_awq1_pasang_surut.sh) |
| Suhu Air (C) | [`scripts/run_awq1_suhu_air.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_awq1_suhu_air.sh) |
| pH | [`scripts/run_awq1_ph.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_awq1_ph.sh) |
| DO (mg/L) | [`scripts/run_awq1_do.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_awq1_do.sh) |
| BOD5 (mg/L) | [`scripts/run_awq1_bod5.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_awq1_bod5.sh) |
| COD (mg/L) | [`scripts/run_awq1_cod.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_awq1_cod.sh) |
| Salinitas (ppt) | [`scripts/run_awq1_salinitas.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_awq1_salinitas.sh) |
| TDS (ppm) | [`scripts/run_awq1_tds.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_awq1_tds.sh) |
| EC (µS/cm) | [`scripts/run_awq1_ec.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_awq1_ec.sh) |
| **All AWQ1 Vars** | [`scripts/run_preprocess_and_train_awq1.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_preprocess_and_train_awq1.sh) |

### 2. Pasangan Stasiun AWQ2 - AWS2
| Variabel Target | Script Shell Runner Per Variabel |
|---|---|
| Suhu Air (C) | [`scripts/run_awq2_suhu_air.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_awq2_suhu_air.sh) |
| pH | [`scripts/run_awq2_ph.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_awq2_ph.sh) |
| DO (mg/L) | [`scripts/run_awq2_do.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_awq2_do.sh) |
| BOD5 (mg/L) | [`scripts/run_awq2_bod5.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_awq2_bod5.sh) |
| COD (mg/L) | [`scripts/run_awq2_cod.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_awq2_cod.sh) |
| Salinitas (ppt) | [`scripts/run_awq2_salinitas.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_awq2_salinitas.sh) |
| TDS (ppm) | [`scripts/run_awq2_tds.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_awq2_tds.sh) |
| EC (µS/cm) | [`scripts/run_awq2_ec.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_awq2_ec.sh) |
| **All AWQ2 Vars** | [`scripts/run_preprocess_and_train_awq2.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_preprocess_and_train_awq2.sh) |

### 3. Pasangan Stasiun AWQ3 - AWS1
- [`scripts/run_preprocess_and_train_awq3.sh`](file:///mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_preprocess_and_train_awq3.sh)

---

## ⚙️ Modul & Alur Kerja

### 1. Data Retrieval (`_0_DATA_RETRIEVAL`)
- Mengunduh data berkala telemetri sensor dari sistem ZCRA (AWQ1, AWQ2, AWQ3, AWS1..AWS4, SRGI).
- Mengunduh data numerik kelautan resolusi per jam **Copernicus Marine Hourly (CMEMS)** via `_0_COPERNICUS_RETRIEVAL`:
  - `so`: Salinitas air laut (ppt).
  - `thetao`: Suhu potensial air laut (°C).
  - `ocean_tide`: Elevasi pasang surut astronomis (dikonversi dari meter ke cm).
  - Mengadopsi prinsip **Zero-NetCDF** (in-memory streaming langsung ke DataFrame tanpa sisa berkas .nc di disk).
- Menggabungkan baseline `DATASET_V0` dengan log observasi baru ke folder `_1_DATA_QC/DATASET`.

### 2. Data Quality Control (`_1_DATA_QC`)
- **Validasi Fisik**: Memeriksa batas domain fisik variabel lingkungan perairan dan meteorologi.
- **Logika Kimia Air Mutlak**: Menjaga integritas hubungan $\text{BOD}_5 \le \text{COD}$, titik embun $T_{dew} \le T_{dry} + 0.5$, dan radiasi malam hari.
- **Deteksi Anomali**: Menggunakan Filter Hampel (rolling median + MAD), deteksi sensor macet (*flatline* $\ge 12$ jam), dan penanganan lonjakan (*step jump*).
- **Imputasi Cerdas Berbasis Waktu**: Pengisian nilai hilang (*missing values*) untuk jeda pendek menggunakan interpolasi linier.
- Menyimpan hasil ke `_1_DATA_QC/CLEAN_DATASET`.

### 3. Data Preprocessing (`_2_DATA_PREPROCESS`)
- **Encoding Waktu Siklis**: Komponen $\sin(2\pi \cdot \text{hour}/24)$ dan $\cos(2\pi \cdot \text{hour}/24)$.
- **Lag Features**: Ekstrak histori variabel hingga 24 jam ke belakang ($t-1 \dots t-24$).
- **Konstituen Pasut Astronomis**: Harmonik semi-diurnal $M_2$, $S_2$, dan diurnal $K_1$ serta tendensi pasut 1h & 3h.
- **Kelarutan Oksigen & Hipoksia**: Benson-Krause $DO_{sat}$, rasio kejenuhan, integral radiasi harian hari ini, indikator fase respirasi/fotosintesis, dan bendera risiko hipoksia ($DO < 3.0\text{ mg/L}$).
- **First-Flush & Kinetika Arrhenius**: Akumulasi hujan (3h, 6h, 24h), durasi jam kering, indeks bilasan pertama ($\text{Rain} \times \text{DryHours}$), dan pengali kinetika dekomposisi organik $1.047^{(T_{air}-20)}$.
- **Gaya Geser & Resuspensi Sedimen**: Kecepatan pasut $|d\text{tide}/dt|$, proksi gaya geser dasar $v^2$, dan gaya geser gelombang angin $U^2$ untuk pemodelan kekeruhan.
- **Konduktivitas EC25 & Fluks Garam**: Standardisasi konduktivitas pada temperatur referensi 25°C ($EC_{25}$), rasio ionik $TDS/EC$, dan proksi adveksi garam ($\Delta\text{tide} \times \text{salinitas}$).
- **Kebijakan Safe Dropna**: Menghapus baris hilang secara ketat hanya pada target dan lag target langsung, sedangkan seluruh prediktor diisi forward/backward/zero guna melindungi 100% sampel observasi sensor valid.

### 4. Model Training (`_3_MODEL_TRAIN`)
- **Base Models Pool**: Random Forest, Gradient Boosting, LightGBM, XGBoost, CatBoost, AdaBoost, Bagging, Linear Regression.
- **Backward Elimination Ensemble**: Seleksi kombinasi regressor terbaik untuk tiap *lead time* ($t+1$ hingga $t+24$).
- **Evaluasi & Plotting**: Mengukur MAE, RMSE, $R^2$, dan Pearson Correlation ($CC$) serta mengekspor grafik prakiraan 24 jam ke `NOWCAST_MODEL/`.

---

## 🚀 Panduan Eksekusi

### 1. Eksekusi Per Variabel Granular (Anti-Timeout Maksimal)
Jalankan script `.sh` per-variabel secara spesifik dari folder `scripts/`:

```bash
chmod +x scripts/*.sh

# Contoh Training AWQ1 - Suhu Air
./scripts/run_awq1_suhu_air.sh

# Contoh Training AWQ2 - pH
./scripts/run_awq2_ph.sh
```

### 2. Eksekusi Per Stasiun
Untuk menjalankan seluruh variabel pada satu stasiun tertentu:

```bash
# Training seluruh variabel AWQ1
./scripts/run_preprocess_and_train_awq1.sh

# Training seluruh variabel AWQ2
./scripts/run_preprocess_and_train_awq2.sh

# Training AWQ3
./scripts/run_preprocess_and_train_awq3.sh
```

### 3. Eksekusi Master Runner (Semua Stasiun & Model Selection)
Untuk mengeksekusi seluruh pipeline secara sekuensial dan otomatis melakukan promosi model:

```bash
# Menggunakan root wrapper (atau ./scripts/run_preprocess_and_train.sh):
./run_preprocess_and_train.sh
```

---

## ⏰ Konfigurasi Crontab Otomatisasi Terintegrasi

Berikut susunan baris `crontab` untuk masing-masing modul di `AWQM_MODEL_TRAINING_AUTOMATIC`:

```cron
# 1. Retrieval & Merge Triwulanan (Bulan 1, 4, 7, 10 Tgl 1 Jam 06:00 Pagi)
0 6 1 1,4,7,10 * /usr/bin/python3 /mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/_0_DATA_RETRIEVAL/run_retrieval_and_merge.py >> /mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/_0_DATA_RETRIEVAL/pipeline.log 2>&1

# 2. Data Quality Control / Clean Dataset (Bulan 6 & 12 Tgl 1 Jam 09:00 Pagi)
0 9 1 6,12 * /usr/bin/python3 /mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/_1_DATA_QC/run_pipeline.py >> /mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/_1_DATA_QC/pipeline.log 2>&1

# 3. Option A: Master Runner Pipeline (Bulan 6 & 12 Tgl 1 Jam 12:00 Siang)
0 12 1 6,12 * /bin/bash /mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/run_preprocess_and_train.sh >> /mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/cron_training.log 2>&1

# 3. Option B: Modular Execution per Stasiun
0 12 1 6,12 * /bin/bash /mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_preprocess_and_train_awq1.sh >> /mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/cron_awq1.log 2>&1
0 14 1 6,12 * /bin/bash /mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_preprocess_and_train_awq2.sh >> /mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/cron_awq2.log 2>&1
0 16 1 6,12 * /bin/bash /mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/scripts/run_preprocess_and_train_awq3.sh >> /mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/cron_awq3.log 2>&1
0 17 1 6,12 * /bin/bash /mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_SELECTION/run_model_selection.sh >> /mnt/c/Users/adwar/Downloads/AWQM_SYSTEM/AWQM_MODEL_SELECTION/cron_selection.log 2>&1
```
