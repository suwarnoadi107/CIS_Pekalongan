# AWQM Model Selection & Production Promotion System

Modul ini bertanggung jawab untuk membandingkan dan mempromosikan hasil pelatihan model *Machine Learning* terbaru dari proyek **`AWQM_MODEL_TRAINING_AUTOMATIC`** ke folder model aktif produksi di **`AWQM_NOWCAST/NOWCAST_MODEL`**.

---

## 📌 Alur Kerja Utama

```text
  [ AWQM_MODEL_TRAINING_AUTOMATIC ]
       _3_MODEL_TRAIN/NOWCAST_MODEL_YYYYMM/
                       │
                       ▼
             [ AWQM_MODEL_SELECTION ]
      (Perbandingan Per-Lead Time t+1 .. t+24)
        - Primary Metric   : test_R2 (Higher is better)
        - Secondary Metric : test_RMSE (Lower is better)
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
    Kandidat Lebih Unggul    Existing Lebih Unggul
  (Replace .pkl, .json, csv)      (Retain Existing)
             │                   │
             └─────────┬─────────┘
                       ▼
             [ AWQM_NOWCAST ]
             NOWCAST_MODEL/ (Produksi Aktif)
```

---

## 📁 Struktur Berkas

```text
AWQM_MODEL_SELECTION/
├── config.py                 # Konfigurasi path kandidat, path produksi, & metrik evaluasi
├── best_model_selection.py   # Logika pembandingan & pembaharuan model per lead-time
├── main.py                   # Entry point CLI (Mendukung parameter stasiun & variabel)
├── run_model_selection.sh    # Script runner sekuensial per stasiun & variabel
├── requirements.txt          # Dependensi library Python (pandas, numpy)
├── .gitignore                # Konfigurasi ignoransi berkas git
└── README.md                 # Dokumentasi proyek
```

---

## ⚙️ Kriteria Evaluasi & Promosi Model

Untuk setiap stasiun (`AWQ1`, `AWQ2`, `AWQ3`, `SRGI`) dan variabel target (`Suhu Air (C)`, `pH`, `DO (mg/L)`, dll):

1. **Auto Copy (Stasiun / Variabel Baru)**:
   - Jika stasiun/variabel belum pernah ada di `AWQM_NOWCAST/NOWCAST_MODEL`, seluruh file kandidat (`.pkl`, `.json`, `.csv`, `.png`) otomatis disalin ke direktori produksi.
2. **Perbandingan Per Lead-Time ($t+1 \dots t+24$)**:
   - **Metrik Utama (`PRIMARY_METRIC`)**: `test_R2` (Semakin mendekati 1, semakin baik).
   - **Metrik Sekunder (`SECONDARY_METRIC`)**: `test_RMSE` (Jika $R^2$ sama, nilai RMSE lebih kecil yang dipilih).
3. **Pembaruan Berkas Ringkasan**:
   - Mengombinasikan ringkasan performa model terbaik ke `Ensemble_evaluasi_model.csv`, `BestParams_LT-*.json`, dan `selection_model/*_best_models_summary.csv`.

---

## 🚀 Panduan Eksekusi

### Catatan Penting:
Modul ini **tidak memerlukan konfigurasi Crontab sendiri**. Modul ini dipanggil dan dijalankan secara otomatis segera setelah script pelatihan `AWQM_MODEL_TRAINING_AUTOMATIC/run_preprocess_and_train.sh` selesai.

### 1. Menjalankan secara Manual via Shell Script
```bash
cd /mnt/c/Users/adwar/Downloads/AWQM_MODEL_SELECTION
chmod +x run_model_selection.sh
./run_model_selection.sh
```

### 2. Menjalankan via Python CLI (Per Stasiun / Variabel Spesoifik)
```bash
# Jalankan seleksi untuk seluruh stasiun & variabel:
python3 main.py

# Jalankan seleksi untuk stasiun AWQ1 saja:
python3 main.py AWQ1

# Jalankan seleksi untuk stasiun AWQ1 dan variabel "Suhu Air (C)":
python3 main.py AWQ1 "Suhu Air (C)"
# ATAU menggunakan flag:
python3 main.py --station AWQ1 --var "pH"
```
