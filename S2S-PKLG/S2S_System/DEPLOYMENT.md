# Panduan Deployment Produksi (Production Deployment Guide)
## Unified S2S-PKLG Climate Modeling System (Pekalongan 1 km)

Dokumen ini adalah **Panduan Operasional Standar (SOP)** terpadu untuk mendeploy, mengonfigurasi, mengotomatiskan, dan memelihara seluruh sistem prakiraan iklim **S2S-PKLG** di lingkungan server produksi (*Linux Server / VM / Cloud Instance*).

---

## 🏛️ 1. Memahami Dua Siklus Operasional Sistem

Sistem S2S Pekalongan dirancang modular dan terbagi menjadi 2 siklus operasional mandiri:

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. SIKLUS RETRAINING & DATASET MASTER (train_pipeline_master_s2s.py)       │
│    Jadwal : 2x setahun (Setiap Januari & Juli) atau on-demand               │
│    Fungsi : Update data observasi AWS BMKG, satelit reanalisis (CHIRPS,     │
│             MSWEP, MSWX), topografi/hillshade, retraining model ML koreksi   │
│             bias (Stacking Regressor 8 variabel), blending spasial IDW,     │
│             dan retraining model Deep Learning SRDRN (34 lead time).        │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │ Menghasilkan bobot model terbaik (*.pth, *.pkl)
                                       ▼ (S2S_ModelTraining/<Subsystem>/MODEL/)
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. SIKLUS PRAKIRAAN HARIAN OPERASIONAL (S2S_Operational/main_operational.py)│
│    Jadwal : Setiap hari pukul 06:00 WIB (via Cron Job)                      │
│    Fungsi : Download prediksi GCM terbaru (ECMWF, JMA, KMA), inferensi       │
│             downscaling SRDRN 1 km, penegakan Governor Fisika Atmosfer,     │
│             kalkulasi statistik ensemble (Opsi B) & probabilitas hujan,     │
│             serta incremental append ke Master Zarr (<var>_operational.zarr)│
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🖥️ 2. Persyaratan Sistem & Spesifikasi Server

| Komponen | Spesifikasi Minimum | Spesifikasi Rekomendasi |
|---|---|---|
| **Sistem Operasi** | Linux Ubuntu 22.04 LTS / WSL2 | Linux Ubuntu 22.04 LTS Server |
| **CPU** | 8 Cores (x86_64) | 16 - 32 Cores |
| **RAM** | 32 GB | 64 GB+ (Optimal untuk inferensi serentak & pelatihan SRDRN) |
| **GPU** | NVIDIA GPU (Min. 8 GB VRAM) | NVIDIA RTX 3080/4090 atau A10G / L4 (CUDA 12.0+) |
| **Penyimpanan (Disk)** | 250 GB SSD | 500 GB - 1 TB NVMe SSD |
| **Koneksi Internet** | Broadband stabil (min. 20 Mbps) | Dedicated bandwidth server (min. 100 Mbps) |

---

## 📦 3. Langkah Instalasi Langkah demi Langkah

### Langkah 1: Kloning Repositori & Inisialisasi Git LFS
```bash
git clone https://github.com/adward0609/S2S-PKLG.git /opt/s2s_system
cd /opt/s2s_system
git lfs install
git lfs pull
```

### Langkah 2: Pembuatan Virtual Environment (Conda / Python 3.11+)
```bash
conda create -n climate_pekal python=3.11 -y
conda activate climate_pekal
```

### Langkah 3: Instalasi Dependensi
```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

> **Verifikasi GPU & CUDA**:
> ```bash
> python -c "import torch; print('CUDA Ready:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU Fallback')"
> ```

---

## 🔑 4. Konfigurasi Kredensial & Variabel Lingkungan

### A. Konfigurasi `.env`
Salin template berkas `.env.example` ke `.env` pada root direktori:
```bash
cp .env.example .env
nano .env
```
Isi konfigurasi kredensial:
```ini
# ECMWF Climate Data Store (CDS) API
CDS_API_KEY=xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
CDS_API_EMAIL=email_anda@domain.com
CDS_API_URL=https://ecds.ecmwf.int/api

# Weather Underground API (untuk crawling data stasiun AWS)
WUNDERGROUND_API_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
WUNDERGROUND_BASE_URL=https://api.weather.com
```

### B. Konfigurasi Kredensial CDS API (`~/.cdsapirc`)
```bash
cat << 'CREDS' > ~/.cdsapirc
url: https://ecds.ecmwf.int/api
key: xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
CREDS
chmod 600 ~/.cdsapirc
```

---

## 🗄️ 5. Format Penyimpanan Data Operasional (Master Zarr Store)

Sistem operasional menggunakan arsitektur **Master Zarr Store tunggal per variabel** di `S2S_Operational/Output/<Var>/<var>_operational.zarr` (menggantikan format NetCDF lama):

1. **Idempotensi & Append Inkremental**:
   - Setiap hari, hasil prediksi ditambahkan di sepanjang koordinat waktu (`time`).
   - Apabila dijalankan ulang pada tanggal yang sama, sistem mengganti irisan tanggal tersebut tanpa membuat duplikat atau merusak riwayat tanggal sebelumnya.

2. **Rasionalisasi Opsi B (Ensemble Statistics)**:
   - **Variabel Kontinu (`Tavg`, `Tmin`, `Tmax`, `D2M`, `RH`, `SSRD`, `Wind`)**: Menyimpan 5 parameter statistik ensemble multi-model (`mean`, `std`, `min`, `max`, `median`).
   - **Variabel Curah Hujan (`Precip`)**: Menyimpan statistik ensemble (`mean`, `std`, `min`, `max`, `median`) serta probabilitas ambang batas kategori curah hujan BMKG (`prob_0_1`, `prob_1_2.5`, `prob_2.5_10`, `prob_10_20`, `prob_20_50`, `prob_50_100`, `prob_100`).

---

## 🏥 6. Uji Kesiapan Sistem (Pre-Flight Health Audit)

Sebelum mengaktifkan jadwal otomatis, jalankan modul diagnostik komprehensif:

```bash
python crosscheck_system_health.py
```

Pastikan terminal memberikan status akhir:
```text
================================================================================
STATUS AKHIR KESEHATAN SISTEM : SEMPURNA & SIAP OPERASIONAL (ALL 5/5 PASSED)
================================================================================
```

---

## ⏰ 7. Otomatisasi Penjadwalan Produksi (Cron Job)

Buka konfigurasi cron job server:
```bash
crontab -e
```

Tambahkan entri penjadwalan berikut:

```cron
# ==============================================================================
# JADWAL OPERASIONAL PRODUKSI S2S PEKALONGAN
# ==============================================================================
SHELL=/bin/bash
PATH=/usr/local/sbin:/usr/local/bin:/sbin:/bin:/usr/sbin:/usr/bin

# 1. PRAKIRAAN HARIAN OPERASIONAL: Dijalankan setiap hari pukul 06:00 WIB
0 6 * * * cd /opt/s2s_system && /home/suwarnoadi/miniconda3/envs/climate_pekal/bin/python S2S_Operational/main_operational.py --vars all >> S2S_Operational/logs/cron_daily.log 2>&1

# 2. AUDIT FISIKA ATMOSFER: Dijalankan setelah inferensi harian pukul 06:30 WIB
30 6 * * * cd /opt/s2s_system && /home/suwarnoadi/miniconda3/envs/climate_pekal/bin/python S2S_Operational/Predict/physical_governor.py >> S2S_Operational/logs/cron_governor.log 2>&1

# 3. RETRAINING MASTER SIKLUS: Tanggal 1 Januari & 1 Juli pukul 01:00 WIB
0 1 1 1,7 * cd /opt/s2s_system && /home/suwarnoadi/miniconda3/envs/climate_pekal/bin/python train_pipeline_master_s2s.py >> S2S_ModelTraining/logs/cron_retraining.log 2>&1

# 4. ROTASI LOG & PEMBERSIHAN CACHE MINGGUAN: Setiap hari Minggu pukul 00:00 WIB
0 0 * * 0 cd /opt/s2s_system && /home/suwarnoadi/miniconda3/envs/climate_pekal/bin/python -c "from S2S_Operational.Predict.Shared.housekeeping import OperationalHousekeeper; h=OperationalHousekeeper(); h.clean_expired_logs(30); h.check_disk_space()" >> S2S_Operational/logs/housekeeping.log 2>&1
```

---

## 📊 8. Monitoring & Pemantauan Log Real-Time

- **Log Operasional Harian**:
  ```bash
  tail -f $(ls -td S2S_Operational/logs/*.log | head -1)
  ```
- **Log Retraining Siklus Master**:
  ```bash
  tail -f $(ls -td S2S_ModelTraining/logs/*.log | head -1)
  ```
- **Status Siklus Kunci (Cycle Lock)**:
  ```bash
  python train_pipeline_master_s2s.py --status
  ```

---

## 🚨 9. Panduan Troubleshooting Cepat

### A. CDS API Error (401 Unauthorized / Request Failed)
- **Penyebab**: API Key Copernicus CDS kedaluwarsa atau URL berubah.
- **Solusi**: Perbarui profil di [Copernicus CDS](https://cds.climate.copernicus.eu/) dan perbarui `~/.cdsapirc` serta `.env`.

### B. CUDA Out of Memory (OOM)
- **Penyebab**: Alokasi VRAM penuh oleh proses lain atau lead time batch besar.
- **Solusi**: Bersihkan cache VRAM secara manual via `python cache_cleaner.py` atau eksekusi variabel secara bertahap via `python S2S_Operational/main_operational.py --vars precip`.

### C. Pelanggaran Batas Governor Fisika Atmosfer
- **Penyebab**: Anomali ekstrem prediksi GCM kasar sebelum downscaling.
- **Solusi**: Physical Governor otomatis memperbaiki anomali ($T_d \le T_{\text{avg}}$, $T_{\text{min}} \le T_{\text{avg}} \le T_{\text{max}}$, $WS \ge 0$, $RH \in [0, 100]\%$) saat diaktifkan via:
  ```bash
  python S2S_Operational/Predict/physical_governor.py --date YYYYMMDD
  ```
