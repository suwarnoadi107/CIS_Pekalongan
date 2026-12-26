# Panduan Deployment Produksi (Production Deployment Guide)
## Sistem Prakiraan Cuaca S2S & Resolusi Tinggi Pekalongan

Dokumen ini adalah **Panduan Operasional Standar (SOP)** untuk mendeploy, mengonfigurasi, mengotomatiskan, dan memelihara sistem S2S Pekalongan di server lingkungan produksi (*Linux Server / VM / Cloud Instance*).

> [!TIP]
> **Panduan Deployment Terpadu**: Untuk panduan deployment produksi terpusat seluruh 8 subsistem dengan Master Zarr Store (`<var>_operational.zarr`), silakan merujuk langsung ke dokumen utama [**Root DEPLOYMENT.md**](../../DEPLOYMENT.md).

---

## 🏛️ 1. Memahami Dua Mode Operasional Sistem

Sistem ini terbagi menjadi 2 siklus operasional yang berjalan secara independen:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. SIKLUS RETRAINING & DATASET MASTER (master_orchestrator.py)              │
│    Jadwal : 2x setahun (Setiap Januari & Juli) atau on-demand               │
│    Fungsi : Update data observasi AWS, satelit reanalisis (CHIRPS, MSWEP,    │
│             MSWX), topografi/hillshade, retraining model ML koreksi bias     │
│             (RH, Suhu Rata-rata Tavg, & CH), blending NetCDF 1 km,           │
│             dan retraining model Deep Learning SRDRN (34 lead time).        │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │ Menghasilkan bobot model terbaik
                                       ▼ (best_model_rh, best_model_tavg, best_model_precip, Model/)
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. SIKLUS PRAKIRAAN HARIAN OPERASIONAL (S2S_Ops/main.py)                    │
│    Jadwal : Setiap hari pukul 06:00 WIB (via Cron Job)                      │
│    Fungsi : Download prediksi GCM terbaru (ECMWF, JMA, KMA), inferensi       │
│             downscaling SRDRN 1 km, kalkulasi probabilitas hujan ekstrem,    │
│             dan ekstraksi data ke stasiun cuaca lokal Pekalongan.            │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🖥️ 2. Persyaratan Sistem & Spesifikasi Server

| Komponen | Spesifikasi Minimum | Spesifikasi Rekomendasi |
|---|---|---|
| **Sistem Operasi** | Linux Ubuntu 20.04 / 22.04 LTS atau WSL2 | Linux Ubuntu 22.04 LTS Server |
| **CPU** | 4 Cores | 8 - 16 Cores |
| **RAM** | 16 GB | 32 GB (direkomendasikan untuk training Deep Learning SRDRN PyTorch; modul Polars sendiri sangat efisien dan hanya butuh < 2 GB RAM) |
| **GPU** | Akselerasi CPU (Fallback) | NVIDIA GPU (Min. 6 GB VRAM, RTX 3060/4050/A10G+) |
| **CUDA Driver** | - | CUDA 12.0+ & PyTorch cu12x |
| **Penyimpanan (Disk)** | 100 GB SSD | 250 GB - 500 GB NVMe SSD |
| **Koneksi Internet** | Broadband stabil (min. 20 Mbps) | Dedicated bandwidth server |

---

## 📦 3. Langkah Instalasi Langkah demi Langkah

### Langkah 1: Kloning Repositori
```bash
git clone https://github.com/suwarnoadi107/s2s_ops.git /opt/s2s_system
cd /opt/s2s_system
```

### Langkah 2: Pembuatan Virtual Environment
Gunakan Python 3.10, 3.11, atau 3.12/3.13 (disarankan lingkungan Conda atau venv standar):

```bash
# Opsi A: Menggunakan python venv
python3 -m venv .venv
source .venv/bin/activate

# Opsi B: Menggunakan Conda
conda create -n s2s_prod python=3.11 -y
conda activate s2s_prod
```

### Langkah 3: Instalasi Dependensi
```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

> **Verifikasi GPU**: Pastikan PyTorch mengenali kartu grafis GPU:
> ```bash
> python -c "import torch; print('CUDA Ready:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
> ```

---

## 🔑 4. Konfigurasi Kredensial & Variabel Lingkungan

### A. Konfigurasi `.env`
Salin berkas template dan masukkan token API:
```bash
cp .env.example .env
nano .env
```
Isi variabel berikut:
```ini
# ECMWF Climate Data Store (CDS) API
CDS_API_KEY=xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
CDS_API_EMAIL=email_anda@domain.com
CDS_API_URL=https://ecds.ecmwf.int/api

# Weather Underground API (untuk crawling data stasiun AWS)
WUNDERGROUND_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
WUNDERGROUND_BASE_URL=https://api.weather.com
```

### B. Konfigurasi ECMWF CDS Client (`~/.cdsapirc`)
Buat berkas kredensial ECMWF di direktori home pengguna server:
```bash
cat << 'CREDS' > ~/.cdsapirc
url: https://ecds.ecmwf.int/api
key: xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
CREDS
chmod 600 ~/.cdsapirc
```
*(Sistem juga secara otomatis mendeteksi jika `.cdsapirc` ditempatkan di root `/opt/s2s_system/.cdsapirc`)*.

### C. Unduhan Dataset Eksternal & Bobot Model (Google Drive)

> [!WARNING]
> **KETERBATASAN UKURAN REPOSITORI GITHUB:**  
> Berkas berukuran besar (dataset observasi/reanalisis, bobot model PyTorch `.pth`, normalisasi z-score, dan shapefile) di-host secara terpisah di Google Drive. Jika direktori berikut belum ada di server baru, silakan unduh dan letakkan sesuai jalurnya:
> 
> - **`_DATASET_NEW/`** (`Met_ML_Training/_DATASET_NEW/`):  
>   [Unduh via Google Drive](https://drive.google.com/drive/folders/13ZltU784HwuoySqCkSIgjJJ9gXwtkpSC?usp=sharing)
> - **`_DATASET_V0/`** (`Met_ML_Training/_DATASET_V0/`):  
>   [Unduh via Google Drive](https://drive.google.com/drive/folders/1sfbDLzFlGxfV9akrbh4Xw8R8W85E8int?usp=sharing)
> - **`ne_10m_coastline/`** (`S2S_Ops/ne_10m_coastline/`):  
>   [Unduh via Google Drive](https://drive.google.com/drive/folders/1FoY80pvgT4v3AxJJQi9IK_G2KPIBSclk?usp=sharing)
> - **`GCM_S2S_Downscale/Model`** (`S2S_Ops/GCM_S2S_Downscale/Model/` atau `MODEL/Model/`):  
>   [Unduh via Google Drive](https://drive.google.com/drive/folders/1tuUwFdefiiXivKw7qmkyZq-j8pe_gtZa?usp=sharing)
> - **`GCM_S2S_Downscale/MeanStd`** (`S2S_Ops/GCM_S2S_Downscale/MeanStd/` atau `MODEL/MeanStd/`):  
>   [Unduh via Google Drive](https://drive.google.com/drive/folders/1ENd-NGJ5KMJOjPC7Dw1yqhQL6XwJO0AT?usp=sharing)

### D. Ekstraksi Berkas ZIP GCM S2S (Prasyarat Wajib Pelatihan)

> [!IMPORTANT]
> **PERINGATAN OPERATOR:**  
> Seluruh 24 Zarr store GCM S2S disimpan dalam **4 berkas ZIP terkelompok** di `Met_ML_Training/_DATASET_NEW/_DATA_GCM_S2S/PROCESSED/`:
> - `precip_zarr.zip`, `t2m_zarr.zip`, `d2m_zarr.zip`, `srds_zarr.zip`
> 
> Jika Zarr store belum diekstrak, Anda **wajib mengekstrak seluruh file ZIP ini terlebih dahulu** sebelum menjalankan pelatihan model atau orchestrator:
> ```bash
> # Ekstraksi instan via Python
> python -c "import zipfile, glob, os; target_dir = 'Met_ML_Training/_DATASET_NEW/_DATA_GCM_S2S/PROCESSED'; [zipfile.ZipFile(z, 'r').extractall(target_dir) for z in sorted(glob.glob(os.path.join(target_dir, '*_zarr.zip')))]; print('[✓] Ekstraksi 24 Zarr store selesai.')"
> ```

---

## 🏥 5. Uji Kesiapan Sistem (Pre-Flight Health Check)

Sebelum mengaktifkan jadwal otomatis, jalankan modul diagnostik komprehensif:

```bash
python master_orchestrator.py --check-health
```

Pastikan terminal memberikan output:
```
================================================================================
🌟 SYSTEM HEALTH STATUS: 100% OPERATIONAL & PRODUCTION READY
================================================================================
```
Jika ada indikator merah/kuning, periksa pesan diagnostik (misalnya: path DEM SRTM 30m, kelengkapan 24 Zarr store GCM S2S, atau ketersediaan NetCDF `pekalongan_1km.nc`).

---

## ⏰ 6. Otomatisasi Penjadwalan Produksi (Cron Job)

Buka konfigurasi cron job server:
```bash
crontab -e
```

Tambahkan entri berikut (sesuaikan path virtual environment dan direktori sistem):

```cron
# ==============================================================================
# JADWAL PRODUKSI S2S PEKALONGAN
# ==============================================================================
SHELL=/bin/bash
PATH=/usr/local/sbin:/usr/local/bin:/sbin:/bin:/usr/sbin:/usr/bin

# 1. PRAKIRAAN HARIAN (S2S_Ops): Dijalankan setiap hari pukul 06:00 WIB
0 6 * * * cd /opt/s2s_system && /opt/s2s_system/.venv/bin/python S2S_Ops/main.py >> S2S_Ops/logs/cron_main.log 2>&1

# 2. RETRAINING MASTER DATASET (master_orchestrator): Setiap tanggal 1 Januari & 1 Juli pukul 01:00 WIB
0 1 1 1,7 * cd /opt/s2s_system && /opt/s2s_system/.venv/bin/python master_orchestrator.py --auto-cleanup >> Met_ML_Training/_0_Data_Retrieval/logs/cron_bi_annual.log 2>&1

# 3. ROTASI LOG & CEK KAPASITAS DISK (Housekeeping Mingguan): Setiap hari Minggu pukul 00:00 WIB
0 0 * * 0 cd /opt/s2s_system && /opt/s2s_system/.venv/bin/python -c "from S2S_Ops.housekeeping import OperationalHousekeeper; h=OperationalHousekeeper(); h.clean_expired_logs(30); h.check_disk_space()" >> S2S_Ops/logs/housekeeping.log 2>&1
```

---

## 📊 7. Monitoring, Audit Trail, & Pemantauan Log

Setiap eksekusi memiliki file log terisolasi berbasis *timestamp* sehingga histori tidak tertimpa:

- **Log Pipeline Retraining Master (11 Stages)**:  
  📁 `Met_ML_Training/_0_Data_Retrieval/logs/master_system_pipeline_YYYYMMDD_HHMMSS.log`
- **Log Operasional Harian (Daily Pulling & Forecasting)**:  
  📁 `S2S_Ops/logs/pipeline_YYYYMMDD.log`
- **Log Visualisasi Peta Produk**:  
  📁 `S2S_Ops/GCM_S2S_Product/logs/`

### Memantau Log yang Sedang Berjalan Secara Real-Time:
```bash
# Memantau log operasional harian terbaru
tail -f $(ls -td S2S_Ops/logs/*.log | head -1)

# Memantau log master orchestrator
tail -f $(ls -td Met_ML_Training/_0_Data_Retrieval/logs/*.log | head -1)
```

---

## 🛡️ 8. Kebijakan Retensi & Pemeliharaan Penyimpanan

1. **Pembersihan Cache Otomatis Sebelum Eksekusi**:  
   Sistem memanggil `cache_cleaner.py` di awal setiap proses untuk membersihkan file `.tmp`, index GRIB `.idx`, cache VRAM GPU, dan memory heap Python secara instan (< 0.05 detik).
2. **Retensi Log**:  
   Log lama berumur **> 30 hari** dihapus otomatis oleh `OperationalHousekeeper`.
3. **Retensi Data Mentah GRIB & NetCDF Intermediate**:  
   File mentah berumur **> 90 hari (~3 bulan)** otomatis dibersihkan oleh Stage 11 `MetDataHousekeeper`.
4. **Pencadangan NetCDF Master**:  
   Sebelum `pekalongan_1km.nc` diperbarui, versi sebelumnya selalu dicadangkan otomatis di:  
   `Met_ML_Training/_DATASET_NEW/_PKLG_DATA/backup/{YYYYMMDD}_pekalongan_1km.nc`.

---

## 🚨 9. Panduan Troubleshooting Cepat (FAQ)

### Kasus A: "CDS API Error / 401 Unauthorized"
- **Penyebab**: API Key CDS kedaluwarsa atau URL API salah.
- **Solusi**: Periksa profil akun di [Copernicus CDS](https://cds.climate.copernicus.eu/) dan perbarui berkas `~/.cdsapirc` atau `.env`.

### Kasus B: "CUDA out of memory"
- **Penyebab**: VRAM GPU terisi proses lain atau batch size terlalu besar.
- **Solusi**: Jalankan `python cache_cleaner.py` untuk mem-flush cache VRAM, atau atur variabel lingkungan `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

### Kasus C: "Disk Space Warning (< 15% Free)"
- **Penyebab**: File unduhan cache paket conda/pip atau log lama membengkak.
- **Solusi**: Jalankan perintah pembersihan darurat:
  ```bash
  pip cache purge
  conda clean --all -y
  python master_orchestrator.py --stage 11 --cleanup-retention-days 30
  ```
