# AWS Data Retrieval, Quality Control, and Preprocessing Module

Modul ini bertanggung jawab untuk pengambilan (*retrieval*), kontrol kualitas (*Quality Control / QC*), preprocessing, dan agregasi harian data observasi meteorologi stasiun **AWS (Automatic Weather Station)** dan **PWS (Personal Weather Station)** dari Weather Underground.

---

## 📁 Struktur Berkas

```text
_AWS_RETRIEVAL/
├── __init__.py           # Inisialisasi paket & ekspor class utama
├── aws_retrieval.py      # Module retrieval observasi harian dari Wunderground
├── aws_qc.py             # Module Quality Control (Physical Check, Spike Filter, Hampel, dll.)
├── aws_processing.py     # Module cleaning, unit conversion, QC, & agregasi harian
├── run_aws_pipeline.py   # Script runner utama (CLI)
└── README.md             # Dokumentasi modul
```

---

## ⚙️ Tahapan Quality Control (QC) Data Meteorologi

Modul [`aws_qc.py`](file:///mnt/c/Users/adwar/Downloads/S2S-PKLG/S2S_System/Met_ML_Training/_0_Data_Retrieval/_0_AWS/_AWS_RETRIEVAL/aws_qc.py) melakukan 6 tahap validasi kualitas data otomatis sebelum data diagregasi:

| Tahap QC | Deskripsi & Aturan Validasi | Action |
|---|---|---|
| **1. Physical Range Check** | Memeriksa batas domain fisik variabel lingkungan (misal: Suhu Air $[-10^\circ\text{C}, 50^\circ\text{C}]$, RH $[0\%, 100\%]$, Curah Hujan $[0, 300\text{ mm/jam}]$). | Mengganti nilai di luar batas menjadi `NaN`. |
| **2. Logical Consistency Check** | Memastikan konsistensi antar-parameter ($T_{\text{dew}} \le T_{\text{air}}$) dan curah hujan non-negatif. | Memotong $T_{\text{dew}} = T_{\text{air}}$ jika $T_{\text{dew}} > T_{\text{air}}$. |
| **3. Spike / Step-Jump Check** | Menapis lonjakan ekstrem per jam (misal: $|\Delta T| > 10^\circ\text{C}/\text{jam}$, $|\Delta RH| > 45\%/\text{jam}$). | Mengganti *spike* menjadi `NaN`. |
| **4. Flatline / Stuck Sensor Check** | Mendeteksi nilai sensor non-nol yang konstan secara persisten ($\ge 6$ jam berturut-turut). | Mengganti nilai *flatline* menjadi `NaN`. |
| **5. Hampel Outlier Filter** | Deteksi pencilan statistik menggunakan rolling median dan MAD ($3 \times 1.4826 \times \text{MAD}$). | Mengganti outlier statistik menjadi `NaN`. |
| **6. Short-Gap Interpolation** | Imputasi interpolasi linear berbasis waktu untuk *missing values* berdurasi pendek ($\le 3$ jam). | Mengisi *gap* pendek. |

---

## 📊 Agregasi Harian & Batas Kelengkapan Data (Data Completeness)

Saat mengubah data per jam (*hourly*) ke harian (*daily*):
- **Syarat Kelengkapan Data**: Membutuhkan minimal **80% data valid** dalam satu hari ($\ge 19$ jam observasi valid dari 24 jam). Jika jam valid $< 19$, nilai harian diset ke `NaN` untuk mencegah bias agregasi.
- **Variabel Keluaran Harian**:
  - `temp_c`: Rata-rata suhu udara harian (°C)
  - `temp_c_max` & `temp_c_min`: Suhu udara maksimum dan minimum harian (°C)
  - `dew_point_temp_c`: Rata-rata titik embun harian (°C)
  - `rh_percent`: Rata-rata kelembapan relatif harian (%)
  - `precip_rate_mm`: Total akumulasi curah hujan harian (mm)
  - `precip_acc_mm`: Akumulasi maksimum curah hujan harian (mm)

---

## 🚀 Panduan Penggunaan Script (CLI)

### 1. Menjalankan Pipeline Lengkap (Download + QC + Preprocessing)
```bash
python run_aws_pipeline.py --station IPEKAL5 --start-date 2026-01-01 --end-date 2026-01-31
```

### 2. Menjalankan QC & Preprocessing pada File CSV yang Sudah Ada (Skip Download)
```bash
python run_aws_pipeline.py --station IPEKAL5 --skip-download
```

### 3. Penggunaan via Python Module
```python
from aws_retrieval import WunderMap_AWS_Retrieval
from aws_processing import AWS_Preprocess

# 1. Download data
retriever = WunderMap_AWS_Retrieval(start_date=s_date, end_date=e_date, aws_name="IPEKAL5", aws_path="./data")
retriever.download_daily_data_wundermap()

# 2. QC & Process (Menghasilkan dan menyimpan HANYA dataset harian)
processor = AWS_Preprocess(aws_path="./data", aws_name="IPEKAL5", enable_qc=True)
df_daily = processor.merge_and_process_all()
```
