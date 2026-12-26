# AWS & AWQ Data Preprocessing & Quality Control Pipeline
### (Pesisir & Tambak Pekalongan, Jawa Tengah)

Proyek ini merupakan pipeline automatisasi preprocessing data dan kontrol kualitas (*data quality control*) untuk dataset sensor **AWS (Automatic Weather Station)** dan **AWQ (Automatic Water Quality)** yang berlokasi di kawasan pesisir Pekalongan dan Laut Jawa.

Pipeline ini dirancang untuk menangani penambahan data baru secara berkala (bulanan) serta secara otomatis membersihkan anomali data seperti *sensor drift*, *stuck sensor (flatline)*, *out-of-bounds*, *step jump*, dan *missing values* agar data siap digunakan untuk pelatihan model Machine Learning (ML).

---

## 📌 Konteks Lokasi Sensor

1. **AWS1 & AWS2 (Pesisir Pekalongan)**:
   - Mengukur kondisi meteorologi kawasan pesisir Pekalongan (curah hujan, suhu udara, kelembapan, radiasi matahari, kecepatan & arah angin).
2. **AWQ1 & AWQ3 (Tepi Laut Jawa Pekalongan)**:
   - Mengukur kualitas air laut dan pasang surut di perairan pantai Laut Jawa Pekalongan (pasang surut, suhu air, pH, DO, BOD5, COD, salinitas, TDS, EC, kekeruhan).
3. **AWQ2 (Tambak Pesisir Pekalongan)**:
   - Mengukur kualitas air pada kolam tambak budidaya air payau dekat pantai Pekalongan (salinitas payau, kekeruhan tambak, pH, DO, BOD5, COD, TDS, EC).

---

## 📁 Struktur Direktori Proyek

```text
AWQM_MODEL_TRAIN/
├── config/
│   └── rules.py                 # Konfigurasi batas fisik, threshold rate of change, & batas domain
├── src/
│   ├── __init__.py
│   ├── schema.py                # Standardisasi header, pembetulan typo, & time-grid 1 jam
│   ├── validation.py            # Validasi batas fisik, aturan logika domain, & deteksi flatline
│   ├── anomaly.py               # Filter Hampel (rolling median + MAD) & deteksi lonjakan (step jump)
│   ├── imputation.py            # Imputasi berbasis waktu (time-aware interpolation) dengan limit gap
│   └── pipeline.py              # Orchestrator utama & pembuatan laporan audit JSON
├── run_pipeline.py              # Script runner utama (CLI)
├── DATASET/                     # Folder masukan data CSV mentah
├── CLEAN_DATASET/               # Folder keluaran data CSV bersih (Siap untuk ML)
└── README.md                    # Dokumentasi proyek
```

---

## 🔄 Tahapan Preprocessing Data

Pipeline menjalankan 6 tahapan pembersihan secara otomatis:

```text
Data Mentah (CSV) ➔ Standardisasi Schema ➔ Validasi Batas Fisik ➔ Aturan Logika Domain ➔ Deteksi Sensor Macet ➔ Pembersihan Spike & Lonjakan ➔ Imputasi Cerdas ➔ Data Bersih (ML Ready)
```

1. **Schema & Time-Grid Standardizer**:
   - Memperbaiki kesalahan penulisan header (misal: `Kecapatan Angin` $\rightarrow$ `Kecepatan Angin`).
   - Menghapus kolom indeks redundan (`Unnamed: 0`, `hour`, `count`).
   - Memastikan urutan timestamp kontinu per 1 jam (*hourly frequency*).
2. **Validasi Batas Fisik (*Physical Bounds*)**:
   - Mengeliminasi nilai tidak masuk akal (misal: Pasang Surut $> 200\text{ cm}$, Salinitas $> 45\text{ ppt}$, pH di luar $4.5 - 10.0$).
3. **Aturan Logika Domain (*Cross-Variable Logic*)**:
   - Memastikan $\text{BOD}_5 \le \text{COD}$.
   - Mengisi nilai $0.0\text{ W/m}^2$ untuk radiasi matahari pada malam hari (18:00 - 05:00).
   - Memastikan Suhu Titik Embun $\le$ Suhu Udara.
4. **Deteksi Sensor Macet (*Stuck Sensor / Flatline Detector*)**:
   - Mendeteksi pembekuan pembacaan sensor jika bernilai konstan persis sama selama $\ge 12\text{ jam}$ berturut-turut.
5. **Pembersihan Spike & Lonjakan (*Hampel Filter & Step Jump*)**:
   - Menggunakan *Hampel Filter* (Rolling Median + MAD) dan ambang batas *rate of change* per jam untuk menyaring lonjakan akibat gangguan sinyal/alat.
6. **Imputasi Cerdas Berbasis Waktu (*Smart Imputation*)**:
   - Melakukan interpolasi linier berbasis waktu untuk gap pendek ($\le 6\text{ jam}$).
   - Membiarkan gap panjang ($> 6\text{ jam}$) sebagai NaN / flag agar model ML tidak mendapat data sintetis yang menyesatkan.

---

## 🚀 Cara Menjalankan Pipeline

### 1. Menjalankan Pembersihan Data

Untuk memproses seluruh file data di folder `DATASET/`, jalankan perintah berikut di terminal:

```bash
/home/suwarnoadi/miniconda3/envs/nowcast_py/bin/python /mnt/c/Users/adwar/Downloads/AWQM_MODEL_TRAINING_AUTOMATIC/_1_DATA_QC/run_pipeline.py
```

### 2. Output Pembersihan

Setelah script selesai dieksekusi:
- File CSV data bersih akan disimpan di folder **`CLEAN_DATASET/`** (`AWQ1.csv`, `AWQ2.csv`, `AWQ3.csv`, `AWS1.csv`, `AWS2.csv`).
- Laporan audit kualitas data disimpan dalam format JSON di **`CLEAN_DATASET/data_quality_audit_report.json`**.

---

## 📅 Otomatisasi Penjadwalan (Cron Job)

Pipeline dapat diatur untuk berjalan otomatis **setiap bulan 6 (Juni) dan bulan 12 (Desember) pada pukul 09:00 Pagi** (tanggal 1).

Tambahkan baris berikut ke dalam `crontab` pengguna:

```cron
0 9 1 6,12 * /home/suwarnoadi/miniconda3/envs/nowcast_py/bin/python /mnt/c/Users/adwar/Downloads/AWQM_MODEL_TRAINING_AUTOMATIC/_1_DATA_QC/run_pipeline.py >> /mnt/c/Users/adwar/Downloads/AWQM_MODEL_TRAINING_AUTOMATIC/_1_DATA_QC/pipeline.log 2>&1
```

### Cara Memasang / Mengatur Crontab:
1. Buka terminal dan ketik perintah:
   ```bash
   crontab -e
   ```
2. Tambahkan baris ekspresi cron di atas pada bagian paling bawah file.
3. Simpan dan keluar dari editor.

