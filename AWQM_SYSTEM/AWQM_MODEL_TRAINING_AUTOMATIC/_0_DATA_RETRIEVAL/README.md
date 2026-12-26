# 0_DATA_RETRIEVAL: Automated Data Retrieval & Dataset Merging Pipeline

Modul ini bertanggung jawab untuk pengambilan (*retrieval*) data triwulanan (setiap 3 bulan) dari sistem ZCRA serta penggabungan (*merging*) data baseline `DATASET_V0` dengan seluruh folder `DATASET_startdate_enddate` baru ke dalam folder `1_DATA_QC/DATASET`.

---

## 📅 Skema Jadwal Retrieval Triwulan (Quarterly Schedule)

Secara default, script didesain untuk berjalan pada awal triwulan dan mengunduh data 3 bulan penuh sebelumnya:

| Waktu Eksekusi | Periode Data Terunduh | Nama Folder Terbentuk |
|---|---|---|
| **1 April** (Awal Bulan 4) | 1 Jan – 31 Mar (Triwulan 1 / Q1) | `DATASET_2026-01-01_2026-03-31` |
| **1 Juli** (Awal Bulan 7) | 1 Apr – 30 Jun (Triwulan 2 / Q2) | `DATASET_2026-04-01_2026-06-30` |
| **1 Oktober** (Awal Bulan 10) | 1 Jul – 30 Sep (Triwulan 3 / Q3) | `DATASET_2026-07-01_2026-09-30` |
| **1 Januari** (Awal Bulan 1) | 1 Okt – 31 Des (Triwulan 4 / Q4 thn sebelumnya) | `DATASET_2025-10-01_2025-12-31` |

---

## 📁 Struktur File & Modul

```text
0_DATA_RETRIEVAL/
├── awqs_retrieval.py           # Core module: Scraper CSRF, HTTP client, standardizer jam
├── automate_retrieval.py       # Script retrieval otomatis periode 3 bulanan -> DATASET_startdate_enddate
├── automate_merge.py           # Script penggabungan otomatis DATASET_V0 + DATASET_*_* -> 1_DATA_QC/DATASET
├── run_retrieval_and_merge.py  # Orchestrator utama runner pipeline retrieval & merge
└── DATASET_V0/                 # Dataset baseline awal (AWQ1.csv, AWQ2.csv, AWQ3.csv, AWS1.csv, AWS2.csv)
```

---

## 🚀 Panduan Penggunaan Script

### 1. Pengambilan Data Triwulanan Otomatis (`automate_retrieval.py`)
Menjalankan pengambilan data triwulanan otomatis sesuai jadwal triwulan berjalan:

```bash
/home/suwarnoadi/miniconda3/envs/nowcast_py/bin/python automate_retrieval.py
```

Opsi Parameter Tambahan:
- `--quarter N`           : Spesifik triwulan (1, 2, 3, atau 4).
- `--year YYYY`            : Spesifik tahun (misal: 2026).
- `--start-date YYYY-MM-DD`: Custom tanggal awal.
- `--end-date YYYY-MM-DD`  : Custom tanggal akhir.
- `--stations AWS1 AWS2`   : Daftar stasiun target (default: AWS1 AWS2 AWQ1 AWQ2 AWQ3).

Contoh pengambilan khusus Q1 2026:
```bash
/home/suwarnoadi/miniconda3/envs/nowcast_py/bin/python automate_retrieval.py --quarter 1 --year 2026
```

---

### 2. Penggabungan Dataset Otomatis (`automate_merge.py`)
Mendeteksi folder `DATASET_V0` dan seluruh folder `DATASET_*_*` yang ada di `0_DATA_RETRIEVAL/`, menggabungkan baris data stasiun yang sama, melakukan penyamaan nama kolom header, menghapus timestamp duplikat, dan mengurutkan secara kronologis. Hasil akhir disimpan di `1_DATA_QC/DATASET/`.

```bash
/home/suwarnoadi/miniconda3/envs/nowcast_py/bin/python automate_merge.py
```

---

### 3. Pipeline Utama Retrieval & Merge (`run_retrieval_and_merge.py`)
Menjalankan seluruh siklus otomatisasi (Retrieval Triwulanan $\rightarrow$ Pembuatan folder `DATASET_startdate_enddate` $\rightarrow$ Merging ke `1_DATA_QC/DATASET`).

```bash
/home/suwarnoadi/miniconda3/envs/nowcast_py/bin/python run_retrieval_and_merge.py
```

Untuk hanya menjalankan proses merge tanpa melakukan HTTP fetch/download:
```bash
/home/suwarnoadi/miniconda3/envs/nowcast_py/bin/python run_retrieval_and_merge.py --skip-retrieval
```

---

## ⏰ Otomatisasi Crontab (Tiap Awal Bulan 4, 7, 10, 1 Jam 06:00 Pagi)

Tambahkan baris berikut ke `crontab` untuk otomatisasi penuh setiap awal triwulan:

```cron
0 6 1 1,4,7,10 * /home/suwarnoadi/miniconda3/envs/nowcast_py/bin/python /mnt/c/Users/adwar/Downloads/AWQM_MODEL_TRAINING_AUTOMATIC/0_DATA_RETRIEVAL/run_retrieval_and_merge.py >> /mnt/c/Users/adwar/Downloads/AWQM_MODEL_TRAINING_AUTOMATIC/0_DATA_RETRIEVAL/pipeline.log 2>&1
```
