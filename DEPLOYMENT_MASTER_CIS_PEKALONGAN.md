# STANDARD OPERATING PROCEDURE (SOP)
# DEPLOYMENT TERPADU EKOSISTEM `CIS_Pekalongan` DI HPC / SERVER LINUX PRODUKSI
*(Climate & Water Quality Information System – Kawasan Pesisir, Muara, Pertambakan, Pertanian & DAS Pekalongan, Jawa Tengah)*

---

## LEMBAR KONTROL & IDENTITAS DOKUMEN

| Atribut Kontrol | Spesifikasi |
| :--- | :--- |
| **Nomor / Kode SOP** | `SOP-DEPLOY-CIS-PKLG-2026-V2.2` |
| **Judul Dokumen** | Standard Operating Procedure (SOP) Deployment Terpadu Ekosistem `CIS_Pekalongan` di HPC / Server Linux Produksi |
| **Versi Dokumen** | `v2.2` (Final – Standar Operasional Produksi Terpusat, Teraudit & Bebas Hardcoded Secrets) |
| **Tanggal Efektif** | 05 Desember 2026 |
| **Status Dokumen** | Aktif & Berlaku untuk Deployment Produksi (*Production-Ready*) |
| **Institusi Pengembang** | Tim Riset CIS Pekalongan (Konsorsium IPB University & Prosper Global Indonesia) |
| **Cakupan Sistem** | 7 Subsistem Terintegrasi (`OBS_REALTIME`, `forecast_wundermap`, `AWQM_SYSTEM`, `AWQM_FORECAST_SYSTEM`, `S2S-PKLG`, `harga_pangan`, `AWQM_S2S_SYSTEM`) |
| **Target Lingkungan** | HPC Cluster / Server Linux Produksi (CPU Multi-Core + Opsional GPU NVIDIA CUDA & Slurm) |
| **Environment Standar** | 1 Conda Environment Terpadu: `climate_pekal` (Python 3.11, NumPy 2.x, scikit-learn 1.6.1, xarray ≥ 2025 + Zarr ≥ 3.0 dgn `zarr_format=2`) |
| **Klasifikasi Akses** | Internal Operasional & Tim Engineering Deployment |

### Riwayat Revisi Dokumen (*Revision History*)

| Versi | Tanggal | Penyusun | Ringkasan Perubahan |
| :---: | :--- | :--- | :--- |
| `v1.0` | 29 November 2026 | Tim Riset CIS Pekalongan | Penyusunan panduan teknis awal *end-to-end* untuk instalasi 7 subsistem `CIS_Pekalongan` di HPC/Linux (Tahap 1 s.d. Tahap 7). |
| `v2.0` | 02 Desember 2026 | Tim Riset CIS Pekalongan | Penyelarasan menjadi dokumen **SOP Formal Terpadu**: penambahan tata kelola peran (RACI), prasyarat infrastruktur, glosarium, *Exit Criteria* pada setiap tahap, pemetaan jadwal WIB/UTC, prosedur kontinjensi/*rollback*, serta lembar verifikasi *Go-Live* & pengesahan. |
| `v2.1` | 05 Desember 2026 | Tim Riset CIS Pekalongan | Pembaruan pasca-audit keutuhan sistem: sentralisasi 9 subfolder produksi di `CIS_Pekalongan/Output/` (termasuk `WaterQuality_S2S` dan skema Dual Master Zarr pada `Weather_S2S`), eliminasi seluruh path lokal hardcoded (`/mnt/c/...`) pada skrip S2S & `.sh`, perbaikan path rotasi log `OperationalHousekeeper`, serta penambahan templat `S2S_System/.env.example`. |
| `v2.2` | 05 Desember 2026 | Tim Riset CIS Pekalongan | Hardening keamanan & portabilitas penuh pasca-audit & verifikasi HPC: eliminasi 100% *hardcoded credentials* dari 37 skrip `.py`, `.ipynb`, `.md` & `.docx` (kini 100% berbasis `.env` dengan 8 pasangan `.env`/`.env.example` + root `.gitignore`), perbaikan **1.542 *broken symlinks*** (816 bobot SRDRN `Predict/*/Model/*.pth` + 724 arsip `Last_Version/Model/*.pth` + 2 symlink log AWQM) menjadi *relative symlinks* termasuk skrip otomatis `fix_symlinks_p2.sh`, penghapusan sisa path `/mnt/c/` (6 skrip) & `/home/suwarnoadi/` (18 skrip pelatihan S2S), catatan struktur wajib `S2S-PKLG/S2S_System/`, perbaikan `sys.path` pada skrip uji Bab 5 (`AWQM_S2S_SYSTEM`), pembersihan `.venv` lokal pada Bab 3.4, serta penambahan Subbab 6.5 (Rotasi Kredensial). |

---

## DAFTAR ISI

1. **BAB 1 — Pendahuluan, Tujuan, Ruang Lingkup & Tata Kelola SOP**
2. **BAB 2 — Arsitektur Ekosistem, Aliran Data & Peta Prosedur Deployment**
3. **BAB 3 — Prosedur Tahap 1: Persiapan Direktori HPC, Perbaikan Symlink & Path Lokal**
4. **BAB 4 — Prosedur Tahap 2: Instalasi Environment Conda & Paket Python Terpadu (`climate_pekal`)**
5. **BAB 5 — Prosedur Tahap 3: Verifikasi Instalasi Paket & Uji Kompatibilitas Artefak Model**
6. **BAB 6 — Prosedur Tahap 4: Konfigurasi Kredensial (`.env`), Keamanan & API Eksternal**
7. **BAB 7 — Prosedur Tahap 5: Uji Coba Manual (*Smoke Test*) & Health Check Berurutan (Hulu ke Hilir)**
8. **BAB 8 — Prosedur Tahap 6: Aktivasi Penjadwalan Produksi (`crontab` & Opsi Slurm HPC)**
9. **BAB 9 — Prosedur Tahap 7: Operasional Lanjutan — Retraining, Monitoring, Kontinjensi & Troubleshooting**
10. **BAB 10 — Checklist Verifikasi Akhir (*Go-Live*) & Lembar Pengesahan Deployment**

---

## BAB 1 — Pendahuluan, Tujuan, Ruang Lingkup & Tata Kelola SOP

### 1.1 Tujuan Prosedur (*Purpose*)
Dokumen ini merupakan **Standard Operating Procedure (SOP) resmi** yang mengatur tata cara deployment ulang secara terpadu, terkendali, dan dapat direplikasi (*reproducible*) untuk seluruh **7 subsistem** dalam ekosistem **`CIS_Pekalongan`** pada server **HPC (*High-Performance Computing*) / Linux Produksi** setelah paket direktori sistem disalin ke server target. Prosedur mencakup seluruh siklus deployment mulai dari validasi struktur berkas dan perbaikan *symbolic link*, pembangunan *environment* Python terpadu, verifikasi kompatibilitas artefak model, konfigurasi kredensial eksternal, uji operasional manual (*smoke test*) berurutan dari hulu ke hilir, aktivasi penjadwalan otomatis (`crontab` / Slurm), hingga pemeliharaan operasional lanjutan.

### 1.2 Ruang Lingkup (*Scope*)
SOP ini berlaku bagi seluruh personel teknis yang melaksanakan instalasi baru, migrasi server, pemulihan pasca-insiden (*disaster recovery*), maupun audit kesiapan operasional terhadap direktori root `CIS_Pekalongan` yang menaungi 7 subsistem:
1. `OBS_REALTIME` — Akuisisi data observasi sensor AWS & AWQ 5-menitan dari portal ZCRA.
2. `forecast_wundermap` — Pengambilan prakiraan cuaca eksogen DAS Pekalongan (`IPEKAL5`–`IPEKAL8`).
3. `AWQM_SYSTEM` — Nowcasting kualitas air 24 jam per jam dan 9 skenario EWS taktis.
4. `AWQM_FORECAST_SYSTEM` — Forecasting kualitas air 10 hari harian, EWS strategis, dan kalkulator logistik.
5. `S2S-PKLG/S2S_System` — Pengunduhan data GCM (ECMWF/JMA/KMA) serta *downscaling* iklim spasial 1 km × 1 km (horizon 1–34 hari) berbasis SRDRN.
6. `harga_pangan` — Akuisisi otomatis harga komoditas pangan pasar Kota & Kabupaten Pekalongan.
7. `AWQM_S2S_SYSTEM` — Outlook kualitas air sub-seasonal 1–34 hari (Mingguan `W1`–`W5` & Dasarian `D1`–`D3`) serta EWS probabilistik multi-sektor.

### 1.3 Peran & Tanggung Jawab (*Roles & Responsibilities*)

| Peran | Tanggung Jawab Utama dalam Prosedur SOP | Tahap Terkait |
| :--- | :--- | :--- |
| **Administrator Sistem HPC (*SysAdmin*)** | Menyediakan akun pengguna, kuota disk ≥ 100 GB, akses internet keluar pada *login/service node*, layanan `cron` dan/atau partisi GPU Slurm, serta verifikasi zona waktu server. | Tahap 1, Tahap 6 |
| **Deployment / AI-ML Engineer** | Menjalankan perbaikan *symlink* & *path*, instalasi Conda `climate_pekal` sesuai *version pin*, verifikasi artefak model, konfigurasi `.env` & `~/.cdsapirc`, *smoke test* 7 subsistem, dan aktivasi penjadwalan. | Tahap 1 s.d. Tahap 7 |
| **Operator Operasional Harian** | Memantau kesegaran *output* (`*_latest.*`), memeriksa log harian/mingguan, menjalankan *one-liner health check*, dan melakukan eskalasi berdasarkan panduan *troubleshooting*. | Tahap 7 |
| **Koordinator Teknis CIS Pekalongan** | Memverifikasi seluruh *Exit Criteria* pada setiap tahap dan menandatangani Berita Acara *Go-Live* pada Bab 10. | Tahap 5, Bab 10 |

### 1.4 Prasyarat Minimum Infrastruktur & Akses (*Pre-Deployment Prerequisites*)
Sebelum memulai Tahap 1, pastikan seluruh prasyarat berikut telah terpenuhi:
- **Sistem Operasi**: Linux x86_64 (Ubuntu/Debian/CentOS/RHEL/Rocky Linux) dengan shell `bash` dan utilitas standar (`curl`, `wget`, `chmod`, `ln`, `cron`/`crond`).
- **Sumber Daya Komputasi**: CPU multi-core (minimal 4–8 vCPU), RAM minimal 16–32 GB, serta opsional **GPU NVIDIA (VRAM ≥ 8 GB, CUDA 11.8/12.1)** untuk mempercepat *downscaling* SRDRN dan *retraining* `S2S-PKLG` (sistem tetap mendukung CPU mode apabila GPU tidak tersedia).
- **Kapasitas Penyimpanan**: Ruang disk kosong minimal **100 GB** pada lokasi `$CIS_ROOT` untuk penyimpanan data iklim S2S (GRIB2, NetCDF, Zarr v2), artefak model, dan rotasi log.
- **Konektivitas Jaringan**: Node pelaksana akuisisi & penjadwalan (umumnya *login/service/data-transfer node* pada HPC) **wajib memiliki akses internet keluar (HTTPS)** ke `zcra.cwssibu.org`, `api.weather.com`, `ecds.ecmwf.int`, `repo.anaconda.com`, `conda-forge`, dan `pypi.org`.
- **Kredensial Aktif**: Akun/email portal ZCRA, API key ECMWF CDS (`~/.cdsapirc`), API key Weather Underground (untuk *retraining* S2S), serta akun Copernicus Marine (opsional bila menjalankan *training* dengan data laut).
- **Integritas Salinan Folder**: Seluruh 7 folder subsistem beserta artefak model (`.pkl`, `.joblib`, `.pt`/`.pth`) dan master data (`pekalongan_climate_1km.nc`, `.zarr`) telah selesai disalin ke server target.

### 1.5 Definisi, Istilah, dan Akronim

| Istilah / Akronim | Definisi Operasional |
| :--- | :--- |
| **`CIS_Pekalongan`** | *Climate & Water Quality Information System – Pekalongan*; ekosistem terpadu 7 subsistem cuaca, kualitas air, iklim S2S, dan harga pangan. |
| **`$CIS_ROOT`** | Variabel lingkungan yang menunjuk ke direktori induk hasil salinan `CIS_Pekalongan` di server HPC/Linux. |
| **`AWS` / `AWQ`** | *Automatic Weather Station* (`AWS1`–`AWS4`) dan *Automatic Water Quality Station* (`AWQ1`–`AWQ3`). |
| **`ZCRA`** | Portal akuisisi data observasi sensor *real-time* (`zcra.cwssibu.org/data`). |
| **`EWS`** | *Early Warning System*; sistem peringatan dini multi-sektor (tambak, irigasi sawah, industri batik, banjir pesisir). |
| **`S2S` / `GCM` / `SRDRN`** | *Sub-Seasonal to Seasonal* (horizon 1–34 hari); *Global Climate Model* (ECMWF, JMA, KMA); *Super-Resolution Deep Residual Network* untuk *downscaling* spasial 1 km. |
| **`CDS API` / `eccodes`** | Antarmuka ECMWF *Climate Data Store* dan pustaka C native untuk membaca format meteorologi GRIB2 melalui `cfgrib`. |
| **`Zarr v2`** | Format penyimpanan larik iklim terkompresi (`.zgroup`/`.zmetadata`) yang digunakan pada *Master Zarr Store* `S2S-PKLG` (wajib `< 3.0`). |
| **`Smoke Test`** | Pengujian eksekusi manual satu siklus penuh secara berurutan untuk memastikan seluruh skrip menghasilkan keluaran valid sebelum jadwal otomatis diaktifkan. |
| **`Exit Criteria`** | Kriteria keberhasilan wajib di akhir setiap tahap (*gate*) sebelum operator diizinkan melanjutkan ke tahap berikutnya. |

---

## BAB 2 — Arsitektur Ekosistem, Aliran Data & Peta Prosedur Deployment

### 2.1 Diagram Arsitektur & Aliran Data Terintegrasi
Ketujuh subsistem terintegrasi secara berjenjang berdasarkan skala waktu operasional — mulai dari pengamatan *real-time* 5 menit, prakiraan cuaca & *nowcasting* per jam (24 jam), *forecasting* harian (10 hari), hingga *outlook* iklim & kualitas air sub-seasonal (1–34 hari):

```mermaid
flowchart TD
    subgraph INGEST["A. AKUISISI DATA REAL-TIME & CUACA EKSOGEN"]
        OBS["1. OBS_REALTIME<br/>(Observasi AWS1-4 & AWQ1-3 ZCRA)<br/>Resolusi: 5 Menit | Jendela: 24 Jam"]
        WU["2. forecast_wundermap<br/>(Prakiraan Cuaca DAS IPEKAL5-8)<br/>Horizon: 360 Jam & 10 Hari"]
    end

    subgraph WQ["B. SISTEM PREDIKSI KUALITAS AIR & EWS"]
        NOW["3. AWQM_SYSTEM<br/>(Nowcasting 24 Jam Per Jam)<br/>+ 9 Skenario EWS Taktis"]
        FORE["4. AWQM_FORECAST_SYSTEM<br/>(Forecasting 10 Hari Harian)<br/>+ EWS Strategis & Kalkulator Logistik"]
        AWQ_S2S["7. AWQM_S2S_SYSTEM<br/>(Outlook Kualitas Air S2S 1-34 Hari)<br/>Mingguan W1-W5 & Dasarian D1-D3 + EWS Probabilistik"]
    end

    subgraph CLIMATE_ECON["C. IKLIM SPASIAL & DAMPAK HILIR PANGAN"]
        S2S["5. S2S-PKLG/S2S_System<br/>(Iklim Spasial 1 km x 1 km)<br/>Horizon: 1 - 34 Hari"]
        PANGAN["6. harga_pangan<br/>(Scraper Harga Komoditas Pasar)<br/>Horizon: Harian"]
    end

    OBS --> NOW
    WU --> NOW
    WU --> FORE
    NOW -.->|Sinkronisasi QC Harian| FORE
    FORE -->|Seamless Blend H1-H10 & QC History| AWQ_S2S
    S2S -->|Iklim 8 Var Multi-GCM 1-34 Hari| AWQ_S2S
```

**Implikasi Arsitektur terhadap Urutan Deployment & Penjadwalan**:
- Subsistem **1 (`OBS_REALTIME`)** dan **2 (`forecast_wundermap`)** merupakan pemasok hulu sehingga wajib diuji dan dijalankan lebih awal.
- Subsistem **3 (`AWQM_SYSTEM`)** membutuhkan keluaran dari Subsistem 1 dan 2, serta menyuplai riwayat *Quality Control* (QC) harian ke Subsistem **4 (`AWQM_FORECAST_SYSTEM`)**.
- Subsistem **7 (`AWQM_S2S_SYSTEM`)** mengintegrasikan keluaran *seamless blend* H1–H10 dari Subsistem **4** dan keluaran iklim 8 variabel Multi-GCM dari Subsistem **5 (`S2S-PKLG/S2S_System`)**, sehingga pada pengujian manual maupun Crontab harian harus dieksekusi **setelah Subsistem 4 dan 5 selesai**.
- Subsistem **6 (`harga_pangan`)** bersifat independen terhadap pipa kualitas air dan dijadwalkan setiap pagi pukul 08:00 WIB.

### 2.2 Matriks Subsistem & Kebutuhan Resource HPC

| No | Direktori Subsistem | Fungsi Utama | Jadwal Operasional | Compute | Output Utama |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | `OBS_REALTIME` | Akuisisi sensor ZCRA 5 menitan (AWS1–4, AWQ1–3) | Tiap 5 menit | CPU ringan | `Output/Weather_RealTime/AWS1-4.csv`, `Output/WaterQuality_RealTime/AWQ1-3.csv`, `realtime_status.json` |
| 2 | `forecast_wundermap` | Prakiraan cuaca DAS Pekalongan (`IPEKAL5`–`8`) | Tiap 1 jam (:02) | CPU ringan | `Output/Weather_Nowcast/hourly_forecast_*.csv`, `Output/Weather_Forecast/daily_*.csv` |
| 3 | `AWQM_SYSTEM` | Nowcasting kualitas air 24 jam + 9 skenario EWS taktis | Tiap 1 jam (:05) | CPU (ML) | `Output/WaterQuality_Nowcast/NOWCAST_*_latest.csv`, `EWS_REALTIME_ALERT_latest.json` |
| 4 | `AWQM_FORECAST_SYSTEM` | Forecasting kualitas air 10 hari + kalkulator logistik EWS | Harian 00:30 WIB | CPU (ML) | `Output/WaterQuality_Forecast/FORECAST_*_latest.csv`, `EWS_10DAY_STRATEGIC_*_latest.*` |
| 5 | `S2S-PKLG/S2S_System` | Pulling GCM (ECMWF/JMA/KMA) & downscaling SRDRN 1 km (34 hari) | Harian 01:00 WIB (sekuensial) | **GPU (CUDA)** / CPU | `Output/Weather_S2S/<Var>/<var>_operational.zarr` (1 siklus terbaru), `<var>_master_compiled.zarr` (kompilasi multi-hari) & `s2s_*_stations.csv` |
| 6 | `harga_pangan` | Scraper harga pangan SIPOKMAS & Dishanpan Pekalongan | Harian 08:00 WIB | CPU ringan | `Output/FoodPrice/harga_pangan.csv`, `harga_pangan_detail_pasar.csv` |
| 7 | `AWQM_S2S_SYSTEM` | Outlook kualitas air S2S 1–34 hari (W1–W5, D1–D3) + EWS probabilistik | Harian 02:45 WIB (siap <03:00) | CPU (ML) | `Output/WaterQuality_S2S/AWQ_S2S_*_latest.csv`, `EWS_S2S_OUTLOOK_latest.json` |

### 2.2.1 Peta Direktori Output Produksi Terpusat (`$CIS_ROOT/Output/`)
Seluruh 7 subsistem mengekspor luaran operasional terbarunya ke **9 subfolder terpusat** di bawah `$CIS_ROOT/Output/` untuk memudahkan pemantauan tim, integrasi dasbor, dan pertukaran data antarsubsistem:

| Subfolder di `Output/` | Subsistem Produsen | Konsumen Hilir | Berkas Produksi Utama |
| :--- | :--- | :--- | :--- |
| `Weather_RealTime/` | `OBS_REALTIME` | Dasbor & Monitoring | `AWS1.csv`–`AWS4.csv`, `realtime_status.json` |
| `WaterQuality_RealTime/` | `OBS_REALTIME` | Dasbor & Monitoring | `AWQ1.csv`–`AWQ3.csv`, `realtime_status.json` |
| `Weather_Nowcast/` | `forecast_wundermap` | `AWQM_SYSTEM` | `hourly_forecast_all_stations.csv`, `hourly_forecast_ipekal5..8.csv` |
| `Weather_Forecast/` | `forecast_wundermap` | `AWQM_FORECAST_SYSTEM` | `daily_forecast_*.csv`, `daily_daypart_forecast_*.csv` |
| `Weather_S2S/<Var>/` | `S2S-PKLG/S2S_System` | `AWQM_S2S_SYSTEM` & Dasbor | `<var>_operational.zarr` (1 siklus terbaru), `<var>_master_compiled.zarr` (kompilasi multi-hari), `s2s_<var>_stations.csv` |
| `WaterQuality_Nowcast/` | `AWQM_SYSTEM` | Dasbor & EWS Taktis | `NOWCAST_AWQ1..3_*_latest.csv`, `EWS_REALTIME_ALERT_latest.json` |
| `WaterQuality_Forecast/` | `AWQM_FORECAST_SYSTEM` | `AWQM_S2S_SYSTEM` & EWS | `FORECAST_AWQ1..3_*_latest.csv`, `EWS_10DAY_STRATEGIC_*_latest.*` |
| `WaterQuality_S2S/` | `AWQM_S2S_SYSTEM` | Dasbor & EWS S2S | `AWQ_S2S_DAILY_*_latest.*`, `AWQ_S2S_{WEEKLY,DASARIAN}_OUTLOOK_latest.csv`, `EWS_S2S_*_latest.*` |
| `FoodPrice/` | `harga_pangan` | Dasbor Pangan | `harga_pangan.csv`, `harga_pangan_detail_pasar.csv` |

### 2.3 Peta Alur Prosedur Deployment Berurutan (*Stage-Gate Checklist*)
Setiap tahap di bawah ini **wajib dijalankan secara berurutan**. Operator tidak diperbolehkan melompati tahap sebelum *Exit Criteria* tahap sebelumnya terpenuhi:

1. **Tahap 1 (Bab 3)** — Tetapkan `$CIS_ROOT`, periksa spesifikasi node (timezone, GPU, disk, internet), perbaiki *symlink* `S2S-PKLG`, bersihkan *venv* lokal lama, verifikasi portabilitas path, dan siapkan direktori `Output/` serta `logs/`.
2. **Tahap 2 (Bab 4)** — Bangun 1 *environment* Conda terpadu (`climate_pekal`, Python 3.11), pasang pustaka native geospasial/GRIB (`conda-forge`), PyTorch (GPU/CPU), serta seluruh paket Python dengan *version pin* wajib.
3. **Tahap 3 (Bab 5)** — Jalankan skrip verifikasi otomatis (*import*, CUDA, `eccodes`/`cfgrib`, *unpickle* `.pkl`/`.joblib`, dan uji baca Master Zarr Store v2).
4. **Tahap 4 (Bab 6)** — Konfigurasi seluruh 8 berkas `.env` (1 root master + 7 subsistem) dan `~/.cdsapirc` (`chmod 600`), verifikasi nol *hardcoded secrets*, lalu ikuti panduan rotasi kredensial.
5. **Tahap 5 (Bab 7)** — Laksanakan *smoke test* manual berurutan dari hulu ke hilir (Langkah `5.1` → `5.7`) beserta 4 *health check* diagnostik **sebelum** mengaktifkan jadwal otomatis.
6. **Tahap 6 (Bab 8)** — Pasang Master Crontab (dan skrip `sbatch` Slurm apabila GPU dikelola oleh *scheduler* HPC), verifikasi zona waktu WIB/UTC, serta cek log siklus pertama.
7. **Tahap 7 (Bab 9)** — Operasionalkan prosedur *retraining* berkala, *one-liner dashboard* monitoring, rotasi log, kontinjensi/*rollback*, dan referensi *troubleshooting* HPC.

---

## BAB 3 — Prosedur Tahap 1: Persiapan Direktori HPC, Perbaikan Symlink & Path Lokal

**Tujuan Tahap**: Memastikan struktur salinan 7 subsistem utuh di server HPC target, spesifikasi node memadai, seluruh *symbolic link* dan *path* lokal kompatibel dengan Linux HPC, serta direktori log siap digunakan.

### 3.1 Tetapkan Variabel Path HPC pada Sesi Terminal
Ganti `/path/to/CIS_Pekalongan` sesuai lokasi direktori hasil salinan di HPC (misalnya `/home/<user>/CIS_Pekalongan` atau `/scratch/<user>/CIS_Pekalongan`):

```bash
export CIS_ROOT="/path/to/CIS_Pekalongan"
cd "$CIS_ROOT"

# Pastikan ke-7 folder subsistem dan folder Output terpusat lengkap hasil copy
ls -la "$CIS_ROOT"
# Harus menampilkan:
# AWQM_FORECAST_SYSTEM  AWQM_S2S_SYSTEM  AWQM_SYSTEM  OBS_REALTIME
# Output  S2S-PKLG  forecast_wundermap  harga_pangan
```

> [!NOTE]
> **Catatan Cakupan Folder `S2S-PKLG/`**: Untuk operasional maupun *retraining*, **hanya subfolder `S2S-PKLG/S2S_System/` yang wajib disalin ke HPC** (folder eksplorasi lama di luar `S2S_System/` seperti `AWQ/`, `DAILY-AWSQ/`, `HOURLY-AWSQ/`, `DAILY-AWS-EVAL/`, `pekalongan_climate_1km.nc` versi lama, dan `run_unified_s2s.py` bersifat opsional/usang). Namun **wajib pertahankan kedalaman 2 tingkat `CIS_Pekalongan/S2S-PKLG/S2S_System/`** agar resolusi path relatif ke `$CIS_ROOT/Output/Weather_S2S/` tetap valid.

### 3.2 Cek Spesifikasi Node HPC (Timezone, GPU, Disk & Internet)
Jalankan pemeriksaan awal berikut sebelum memulai instalasi paket:

```bash
# 1. Cek zona waktu server (PENTING untuk penjadwalan Crontab!)
date
timedatectl 2>/dev/null || cat /etc/timezone 2>/dev/null
# Catatan: Jika HPC memakai UTC (bukan WIB/Asia/Jakarta), pastikan TZ=Asia/Jakarta
# dipasang di Crontab (atau kurangi 7 jam dari jadwal WIB).

# 2. Cek ketersediaan GPU NVIDIA & versi CUDA (untuk S2S-PKLG SRDRN)
nvidia-smi 2>/dev/null || echo "Tidak ada GPU terdeteksi di node ini (CPU mode / jalankan S2S di GPU node)"

# 3. Cek kapasitas disk tersisa (direkomendasikan minimal 100 GB bebas untuk data S2S & log)
df -h "$CIS_ROOT"

# 4. Cek akses internet keluar dari node ini
# Catatan HPC: Compute node sering tanpa internet; cron/akuisisi data harus berjalan
# di login/service/data-transfer node yang memiliki akses internet keluar.
curl -I --max-time 10 https://zcra.cwssibu.org/data && echo "[OK] ZCRA reachable"
curl -I --max-time 10 https://api.weather.com && echo "[OK] Weather.com reachable"
```

### 3.3 Verifikasi & Perbaiki Symlink Pasca-Copy (KRITIS)
Saat menyalin folder dari Windows/WSL ke Linux HPC (terutama melalui `scp`, FTP, atau salin tanpa opsi *preserve symlink*), *symbolic link* pada subsistem `S2S-PKLG` dan log AWQM sering rusak atau masih menunjuk path absolut mesin lama.

**Opsi A — Otomatis via Skrip Siap Pakai (Direkomendasikan)**:
Jalankan skrip [fix_symlinks_p2.sh](fix_symlinks_p2.sh) yang sudah tersedia di `$CIS_ROOT` untuk mendiagnosis, memperbaiki seluruh symlink (`pekalongan_climate_1km.nc`, 8 `S2S_Ops`, 816 `Predict/*/Model/*.pth`, 724 `Last_Version/Model/*.pth`, dan 2 log AWQM), serta memverifikasi sisa *broken symlinks = 0*:

```bash
chmod +x "$CIS_ROOT/fix_symlinks_p2.sh"
bash "$CIS_ROOT/fix_symlinks_p2.sh"
```

**Opsi B — Eksekusi Manual per Langkah**:
Jika ingin menjalankan perbaikan secara manual tanpa skrip, gunakan rangkaian perintah berikut:

```bash
cd "$CIS_ROOT/S2S-PKLG/S2S_System"

# 1. Perbaiki symlink Master Ground Truth NetCDF
if [ -f "S2S_DataTraining/Ground_Truth/pekalongan_climate_1km.nc" ]; then
    ln -sfn "S2S_DataTraining/Ground_Truth/pekalongan_climate_1km.nc" "pekalongan_climate_1km.nc"
fi

# 2. Perbaiki 8 symlink S2S_Ops di dalam S2S_ModelTraining
for VAR in D2M Precip RH SSRD Tavg Tmax Tmin Wind; do
    if [ -d "S2S_ModelTraining/S2S_${VAR}" ] && [ -d "S2S_Operational/Predict/${VAR}" ]; then
        rm -rf "S2S_ModelTraining/S2S_${VAR}/S2S_Ops"
        ln -sfn "../../S2S_Operational/Predict/${VAR}" "S2S_ModelTraining/S2S_${VAR}/S2S_Ops"
    fi
done

# 3. Perbaiki 816 symlink bobot SRDRN di Predict/*/GCM_S2S_Downscale/Model/ & 724 symlink arsip Last_Version/Model/
for VAR in D2M Precip RH SSRD Tavg Tmax Tmin Wind; do
    MODEL_LINK_DIR="S2S_Operational/Predict/${VAR}/GCM_S2S_Downscale/Model"
    MODEL_SRC_DIR="S2S_ModelTraining/S2S_${VAR}/MODEL/Model"
    if [ -d "$MODEL_LINK_DIR" ] && [ -d "$MODEL_SRC_DIR" ]; then
        for f in "$MODEL_SRC_DIR"/*.pth; do
            [ -e "$f" ] || continue
            fname="$(basename "$f")"
            ln -sfn "../../../../../S2S_ModelTraining/S2S_${VAR}/MODEL/Model/${fname}" "${MODEL_LINK_DIR}/${fname}"
        done
    fi

    LAST_VER_DIR="S2S_ModelTraining/S2S_${VAR}/MODEL/Last_Version/Model"
    if [ -d "$LAST_VER_DIR" ] && [ -d "$MODEL_SRC_DIR" ]; then
        for f in "$LAST_VER_DIR"/*.pth; do
            [ -L "$f" ] || continue
            target_base="$(basename "$(readlink "$f")")"
            if [ -e "${MODEL_SRC_DIR}/${target_base}" ]; then
                ln -sfn "../../Model/${target_base}" "$f"
            fi
        done
    fi
done

# 4. Verifikasi tidak ada symlink yang patah di seluruh $CIS_ROOT
ls -la pekalongan_climate_1km.nc S2S_ModelTraining/S2S_*/S2S_Ops
BROKEN_LINKS=$(find "$CIS_ROOT" -maxdepth 9 \
    \( -name ".venv" -o -name ".venv_linux" -o -name "nowcast_py" -o -name "s2sclimpklgdev" \) -prune \
    -o -xtype l -print 2>/dev/null | wc -l)
echo "Jumlah broken symlinks: $BROKEN_LINKS (Target: 0)"
```

### 3.4 Bersihkan Virtual Environment Lokal Lama (Opsional & Direkomendasikan)
Folder *virtual environment* bawaan dari mesin lokal sebelumnya (Windows/WSL) **tidak dapat digunakan di HPC** karena menunjuk ke binary Python mesin lama dan menghabiskan kuota disk serta *inode* HPC:

```bash
# Hapus seluruh venv lokal lama yang tidak portabel agar menghemat kuota & inode HPC
rm -rf "$CIS_ROOT/S2S-PKLG/s2sclimpklgdev"
rm -rf "$CIS_ROOT/AWQM_SYSTEM/AWQM_NOWCAST/.venv"
rm -rf "$CIS_ROOT/AWQM_SYSTEM/AWQM_NOWCAST/.venv_linux"
rm -rf "$CIS_ROOT/AWQM_SYSTEM/AWQM_NOWCAST/nowcast_py"
```

### 3.5 Verifikasi Portabilitas Path, Direktori `Output/` & `logs/`, serta Hak Eksekusi
Seluruh skrip operasional dan pelatihan inti (termasuk `crosscheck_system_health.py`, `complete_pekalongan_ground_truth_gap.py`, `consolidate_ground_truth_master.py`, `setup_operational_configs.py`, `housekeeping.py`, skrip ekstraktor ERA5/MSWX/SSRD, `train_pipeline_*.py`, serta skrip `.sh`) telah dikonversi menjadi **100% portabel berbasis *relative path*** (`Path(__file__).resolve()`) dan menghormati variabel lingkungan `$PYTHON_BIN` / `$CONDA_PREFIX`. Jalankan verifikasi portabilitas, pembuatan direktori `Output/` & `logs/`, serta aktivasi izin eksekusi berikut:

```bash
# 1. Verifikasi tidak ada sisa path absolut Windows/WSL (/mnt/c/) pada seluruh skrip operasional & pelatihan
grep -rn "/mnt/c/" \
    "$CIS_ROOT/OBS_REALTIME" \
    "$CIS_ROOT/forecast_wundermap" \
    "$CIS_ROOT/harga_pangan" \
    "$CIS_ROOT/AWQM_SYSTEM" \
    "$CIS_ROOT/AWQM_FORECAST_SYSTEM" \
    "$CIS_ROOT/AWQM_S2S_SYSTEM" \
    "$CIS_ROOT/S2S-PKLG/S2S_System" \
    --include="*.py" --include="*.sh" \
    --exclude-dir=".venv" --exclude-dir=".venv_linux" --exclude-dir="nowcast_py" --exclude-dir="s2sclimpklgdev" 2>/dev/null \
    && echo "[WARN] Ditemukan path absolut /mnt/c/!" \
    || echo "[OK] Seluruh skrip operasional & pelatihan bebas dari path absolut /mnt/c/."

# 2. Pastikan seluruh 9 direktori Output terpusat & 8 subfolder Weather_S2S tersedia
mkdir -p \
    "$CIS_ROOT/Output/FoodPrice" \
    "$CIS_ROOT/Output/Weather_RealTime" \
    "$CIS_ROOT/Output/Weather_Nowcast" \
    "$CIS_ROOT/Output/Weather_Forecast" \
    "$CIS_ROOT/Output/WaterQuality_RealTime" \
    "$CIS_ROOT/Output/WaterQuality_Nowcast" \
    "$CIS_ROOT/Output/WaterQuality_Forecast" \
    "$CIS_ROOT/Output/WaterQuality_S2S" \
    "$CIS_ROOT/Output/Weather_S2S"/{D2M,Precip,RH,SSRD,Tavg,Tmax,Tmin,Wind}

# 3. Pastikan seluruh direktori log tersedia agar redirect Crontab tidak gagal
mkdir -p \
    "$CIS_ROOT/AWQM_SYSTEM/logs" \
    "$CIS_ROOT/AWQM_FORECAST_SYSTEM/logs" \
    "$CIS_ROOT/S2S-PKLG/S2S_System/logs" \
    "$CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/logs" \
    "$CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/Pulling/logs" \
    "$CIS_ROOT/AWQM_S2S_SYSTEM/logs"

# 4. Pastikan hak eksekusi skrip shell (.sh) aktif
chmod +x "$CIS_ROOT"/AWQM_SYSTEM/*.sh "$CIS_ROOT"/AWQM_FORECAST_SYSTEM/*.sh "$CIS_ROOT"/S2S-PKLG/S2S_System/*.sh 2>/dev/null || true
```

> [!NOTE]
> **Catatan tentang Deteksi Python pada Skrip Retraining S2S**:
> Skrip `train_pipeline_master_s2s.py` dan `train_sequential_s2s_master.py` memiliki mekanisme deteksi otomatis dengan *fallback* ke `sys.executable` (Python aktif di HPC), sedangkan seluruh 4 skrip `.sh` (`AWQM_SYSTEM/resume_training.sh`, `AWQM_FORECAST_SYSTEM/resume_training.sh`, `S2S_System/resume_training.sh`, `S2S_System/s2s_retrieval.sh`) secara otomatis memprioritaskan `$PYTHON_BIN` atau `$CONDA_PREFIX/bin/python` yang aktif di HPC.

> [!TIP]
> **Kriteria Keberhasilan Tahap 1 (*Exit Criteria*)**:
> 1. Ketujuh direktori subsistem beserta direktori `Output/` tampil lengkap di bawah `$CIS_ROOT` dan kapasitas disk tersisa ≥ 100 GB.
> 2. Endpoint `zcra.cwssibu.org` dan `api.weather.com` mengembalikan `[OK]`, serta zona waktu node (`WIB` vs `UTC`) telah dicatat.
> 3. `pekalongan_climate_1km.nc` dan seluruh 8 symlink `S2S_ModelTraining/S2S_*/S2S_Ops` menunjuk ke target valid (tidak berwarna merah/patah).
> 4. Pemeriksaan `grep "/mnt/c/"` mengembalikan `[OK]`, seluruh 9 subfolder `Output/` dan 6 direktori `logs/` telah terbentuk, serta hak eksekusi `.sh` aktif.

---

## BAB 4 — Prosedur Tahap 2: Instalasi Environment Conda & Paket Python Terpadu (`climate_pekal`)

**Tujuan Tahap**: Membangun **satu Conda Environment terpadu bernama `climate_pekal` berbasis Python 3.11** untuk seluruh 7 subsistem sehingga pengelolaan di HPC sederhana, stabil, bebas konflik dependensi, dan kompatibel 100% dengan seluruh artefak model eksisting.

### 4.1 Aktifkan atau Pasang Miniconda / Mamba di HPC
Periksa terlebih dahulu apakah klaster HPC sudah menyediakan Conda/Miniconda melalui sistem `module`:

```bash
# Cek apakah conda sudah ada atau tersedia via module HPC
which conda || module avail 2>&1 | grep -iE "conda|mamba|python|cuda"
```

* **Opsi A — Jika tersedia melalui HPC Module**:
  ```bash
  module load miniconda3   # sesuaikan nama modul di HPC Anda (mis. anaconda3 / miniforge3)
  # Jika ada GPU node dengan modul CUDA:
  # module load cuda/12.1
  ```
* **Opsi B — Jika belum ada Conda (Install Miniconda3 lokal tanpa butuh `sudo`/root)**:
  ```bash
  wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
  bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
  "$HOME/miniconda3/bin/conda" init bash
  source ~/.bashrc
  ```

### 4.2 Buat Environment `climate_pekal` & Install Library Native C/Geospasial (via `conda-forge`)
> [!NOTE]
> **Kebijakan Khusus HPC (Tanpa Akses `sudo`/`apt`)**: Paket seperti `eccodes` (pembaca berkas GRIB2 ECMWF melalui `cfgrib`), `gdal`/`rasterio`, `cartopy`, `pyproj`, `netcdf4`, dan `hdf5` memerlukan *shared C-library*. Pemasangan wajib dilakukan terlebih dahulu melalui **`conda-forge`** agar tidak terjadi kegagalan kompilasi saat `pip install`.

```bash
# Buat environment Python 3.11
conda create -n climate_pekal python=3.11 -y
conda activate climate_pekal

# Pastikan pip, setuptools, wheel terbaru
pip install --upgrade pip setuptools wheel

# Install C-library geospasial, NetCDF/HDF5, dan GRIB2 (eccodes + cfgrib) via conda-forge
conda install -y -c conda-forge \
    eccodes \
    python-eccodes \
    cfgrib \
    netcdf4 \
    h5netcdf \
    libnetcdf \
    hdf5 \
    gdal \
    rasterio \
    geopandas \
    pyogrio \
    shapely \
    pyproj \
    cartopy
```

### 4.3 Install PyTorch (Pilih Sesuai Ketersediaan GPU di HPC)
Sesuaikan pilihan berikut dengan hasil pengecekan `nvidia-smi` pada Subbab 3.2:

```bash
# --- PILIHAN A: HPC memiliki GPU NVIDIA (CUDA 12.1 — cek versi CUDA di nvidia-smi) ---
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# --- PILIHAN B: HPC memiliki GPU NVIDIA CUDA 11.8 ---
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# --- PILIHAN C: HPC hanya CPU (tanpa GPU) ---
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Paket loss/evaluasi SRDRN (wajib untuk S2S-PKLG)
pip install "pytorch-msssim>=1.0.0"
```

### 4.4 Install Seluruh Paket Python (Dengan Pin Versi Kompatibel Artefak Model)

> [!IMPORTANT]
> **3 Batasan Versi Kritis yang WAJIB Dipatuhi agar Model & Data Eksisting Tidak Error:**
> 1. **`numpy>=2.0.0,<3.0.0`**: Seluruh model `.pkl` pada `AWQM_SYSTEM` & `AWQM_FORECAST_SYSTEM` terserialisasi dengan NumPy 2.x (`numpy._core`). Menggunakan NumPy 1.x akan menyebabkan `ModuleNotFoundError: No module named 'numpy._core'`.
> 2. **`scikit-learn==1.6.1`**: Seluruh model ensemble `.pkl` (`NOWCAST_MODEL`, `FORECAST_MODEL`, `CORRECTION_MODEL`) dilatih dan disimpan menggunakan `scikit-learn 1.6.1`. Memasang versi tepat `1.6.1` mencegah galat ABI *unpickling*.
> 3. **`xarray>=2025.1.0` + `zarr>=3.0.0` + `numcodecs>=0.15.0`**: Seluruh Master Zarr Store pada `S2S-PKLG` disimpan dalam **format Zarr v2** (`.zgroup`/`.zmetadata`) melalui parameter `zarr_format=2` di `zarr_storage.py`, yang membutuhkan pasangan `xarray>=2025.1` dan pustaka `zarr>=3.0`. Memasang `zarr 2.x` bersama `xarray 2025/2026` akan memicu `TypeError: open_group() got an unexpected keyword argument 'zarr_format'`.

Jalankan instalasi terpadu seluruh paket Python menggunakan berkas master **`$CIS_ROOT/requirements.txt`** *(sudah mencakup 5 kelompok paket di bawah beserta 3 pin versi kritis dan `pytorch-msssim`)*:

```bash
# Opsi Cepat (Direkomendasikan): 1 perintah dari berkas master requirements.txt
pip install -r "$CIS_ROOT/requirements.txt"
```

*(Alternatif manual apabila ingin memasang kelompok per kelompok tanpa berkas `requirements.txt`)*:

```bash
# 1. Core Scientific, Tabular & Time-Series
pip install \
    "numpy>=2.0.0,<3.0.0" \
    "pandas>=2.2.0" \
    "scipy>=1.12.0" \
    "polars>=1.0.0" \
    "pyarrow>=15.0.0" \
    "joblib>=1.3.0" \
    "statsmodels>=0.14.0"

# 2. Machine Learning Ensemble & Spatial Interpolation (PIN scikit-learn==1.6.1!)
pip install \
    "scikit-learn==1.6.1" \
    "lightgbm>=4.3.0" \
    "xgboost>=2.0.0" \
    "catboost>=1.2.0" \
    "PyKrige>=1.7.0"

# 3. Climate, Zarr (lib v3 + format v2 via zarr_format=2), Dask, Solar Physics & External Data APIs
pip install \
    "xarray>=2025.1.0" \
    "zarr>=3.0.0" \
    "numcodecs>=0.15.0" \
    "dask>=2024.1.0" \
    "fsspec>=2024.1.0" \
    "pvlib>=0.10.0" \
    "cdsapi>=0.7.0" \
    "ecmwf-api-client>=1.6.0" \
    "copernicusmarine>=2.0.0" \
    "boto3>=1.28.0" \
    "botocore>=1.31.0" \
    "gdown>=5.1.0"

# 4. Web Scraping, HTTP, Environment Config & System Utilities
pip install \
    "requests>=2.31.0" \
    "urllib3>=2.0.0" \
    "aiohttp>=3.9.0" \
    "beautifulsoup4>=4.12.0" \
    "python-dotenv>=1.0.0" \
    "pyyaml>=6.0.0" \
    "filelock>=3.13.0" \
    "psutil>=5.9.0" \
    "tqdm>=4.66.0" \
    "tabulate>=0.9.0" \
    "click>=8.1.0" \
    "speedtest-cli"

# 5. Visualization, Export & Automated Reporting
pip install \
    "matplotlib>=3.8.0" \
    "seaborn>=0.13.0" \
    "plotly>=5.18.0" \
    "Pillow>=10.2.0" \
    "openpyxl>=3.1.0" \
    "xlsxwriter>=3.1.0" \
    "python-docx>=1.1.0" \
    "reportlab>=4.1.0" \
    "imageio>=2.34.0" \
    "pyshp"
```

> **Opsional (Hanya jika melakukan retraining model neural/spatial lama di `AWQM_SYSTEM` / `AWQM_FORECAST_SYSTEM`)**:
> Operasional harian **tidak memerlukan TensorFlow**. Apabila suatu saat ingin menjalankan ulang eksperimen pelatihan model neural lama (`_3_MODEL_TRAIN`), barulah jalankan perintah berikut:
> ```bash
> pip install "tensorflow>=2.16.0" "scikeras>=0.13.0" "libpysal>=4.12.0"
> ```

### 4.5 Catat Path Absolut Python Environment HPC
Simpan hasil keluaran perintah berikut karena akan digunakan pada Tahap 3, Tahap 5, dan konfigurasi Crontab/Slurm pada Tahap 6:

```bash
which python
# Contoh output: /home/<user>/miniconda3/envs/climate_pekal/bin/python
export PYTHON_BIN="$(which python)"
echo "PYTHON_BIN=$PYTHON_BIN"
```

> [!TIP]
> **Kriteria Keberhasilan Tahap 2 (*Exit Criteria*)**:
> 1. Environment `climate_pekal` (Python 3.11) aktif tanpa galat instalasi dari `conda-forge` maupun `pip`.
> 2. Variabel `$PYTHON_BIN` menunjuk ke binary absolut di dalam `.../envs/climate_pekal/bin/python`.

---

## BAB 5 — Prosedur Tahap 3: Verifikasi Instalasi Paket & Uji Kompatibilitas Artefak Model

**Tujuan Tahap**: Memvalidasi secara objektif sebelum konfigurasi kredensial dan penjadwalan bahwa seluruh pustaka ter-import sempurna, *shared library* C `eccodes`/`cfgrib` aktif, Zarr v2 terbaca, serta artefak model terlatih (`.pkl` & `.joblib`) dapat di-*unpickle* tanpa konflik ABI.

### 5.1 Eksekusi Skrip Verifikasi Terpadu
Jalankan skrip uji terpadu berikut pada terminal yang telah memiliki variabel `$CIS_ROOT` dan `$PYTHON_BIN` *(juga tersedia siap pakai di `$CIS_ROOT/verify_stage3_hpc.txt` — dapat dijalankan langsung dengan `bash "$CIS_ROOT/verify_stage3_hpc.txt"`)*:

```bash
# Kunci ke GPU 0 pada node HPC multi-GPU / NVIDIA MIG (mis. A100 MIG 1g.10gb)
export CUDA_VISIBLE_DEVICES=0

"$PYTHON_BIN" - << 'EOF'
import os, sys, pickle, glob
from pathlib import Path

print("=== 1. CEK VERSI PAKET UTAMA ===")
import numpy, pandas, scipy, sklearn, lightgbm, xgboost, catboost
import torch, xarray, zarr, netCDF4, polars, pyarrow, joblib
import requests, bs4, dotenv, cdsapi, cfgrib, eccodes, rasterio, geopandas, pvlib, copernicusmarine

print(f"Python/NumPy  : numpy={numpy.__version__} (WAJIB 2.x)")
print(f"Scikit-Learn  : sklearn={sklearn.__version__} (Target: 1.6.1)")
print(f"GBDT Stack    : lgbm={lightgbm.__version__}, xgb={xgboost.__version__}, catboost={catboost.__version__}")
print(f"Zarr & Xarray : zarr={zarr.__version__} (WAJIB >=3.0 untuk xarray>=2025), xarray={xarray.__version__}")
print(f"PyTorch CUDA  : torch={torch.__version__}, cuda_available={torch.cuda.is_available()}"
      + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else " (CPU Mode)"))
print(f"eccodes lib   : {eccodes.codes_get_api_version()}")

assert int(numpy.__version__.split(".")[0]) >= 2, "ERROR: NumPy harus >= 2.0!"
assert int(zarr.__version__.split(".")[0]) >= 3, "ERROR: Zarr harus >= 3.0 agar cocok dengan xarray>=2025 dan zarr_format=2!"

cis_root = Path(os.environ.get("CIS_ROOT", "."))

print("\n=== 2. UJI UNPICKLE SAMPLE MODEL (.pkl & .joblib) ===")
pkl_nowcast = next((cis_root / "AWQM_SYSTEM/AWQM_NOWCAST/NOWCAST_MODEL").rglob("*.pkl"), None)
if pkl_nowcast:
    with open(pkl_nowcast, "rb") as f:
        m = pickle.load(f)
    print(f"[OK] Load Nowcast PKL  : {pkl_nowcast.name} -> {type(m).__name__}")

pkl_forecast = next((cis_root / "AWQM_FORECAST_SYSTEM/AWQM_FORECAST/FORECAST_MODEL").rglob("*.pkl"), None)
if pkl_forecast:
    with open(pkl_forecast, "rb") as f:
        m = pickle.load(f)
    print(f"[OK] Load Forecast PKL : {pkl_forecast.name} -> {type(m).__name__}")

jb_s2s = next((cis_root / "AWQM_S2S_SYSTEM/models/response_models").rglob("*.joblib"), None)
if jb_s2s:
    sys.path.insert(0, str(cis_root / "AWQM_S2S_SYSTEM"))
    m = joblib.load(jb_s2s)
    print(f"[OK] Load AWQ-S2S Joblib: {jb_s2s.name} -> {type(m).__name__}")

print("\n=== 3. UJI BACA DUAL MASTER ZARR STORE S2S ===")
for zname in ["precip_operational.zarr", "precip_master_compiled.zarr"]:
    zarr_p = cis_root / "Output/Weather_S2S/Precip" / zname
    if zarr_p.exists():
        ds = xarray.open_zarr(zarr_p, consolidated=False)
        print(f"[OK] Open Zarr Store   : {zarr_p.name} | vars={list(ds.data_vars)[:5]} | times={len(ds.time)}")
        ds.close()
    else:
        print(f"[WARN] Zarr belum ditemukan di {zarr_p}")

print("\n>>> SEMUA VERIFIKASI ENVIRONMENT & ARTEFAK MODEL LULUS! <<<")
EOF
```

### 5.2 Penanganan Apabila Terjadi Kegagalan Verifikasi
Apabila muncul `AssertionError`, `ModuleNotFoundError`, atau `RuntimeError` pada langkah 5.1, **hentikan proses deployment sementara** dan rujuk tabel *Troubleshooting* pada **Subbab 9.4** (khususnya perbaikan `numpy`, `scikit-learn`, `zarr`, atau `eccodes`) sebelum mengulangi skrip verifikasi.

> [!TIP]
> **Kriteria Keberhasilan Tahap 3 (*Exit Criteria*)**:
> 1. Keluaran terminal diakhiri persis dengan pesan: `>>> SEMUA VERIFIKASI ENVIRONMENT & ARTEFAK MODEL LULUS! <<<`.
> 2. Versi terkonfirmasi: `numpy 2.x`, `sklearn 1.6.1`, `xarray >= 2025` + `zarr >= 3.0`, pustaka `eccodes` mengembalikan nomor versi API, dan sampel model `.pkl`/`.joblib` serta Zarr berhasil dimuat dengan status `[OK]`.

---

## BAB 6 — Prosedur Tahap 4: Konfigurasi Kredensial (`.env`), Keamanan & API Eksternal

**Tujuan Tahap**: Memastikan seluruh berkas kredensial akses layanan eksternal (ZCRA, Weather Underground, ECMWF CDS, Copernicus Marine) terpasang lengkap, valid, dan terlindungi secara keamanan sistem berkas Linux.

> [!IMPORTANT]
> **Kebijakan Keamanan Kredensial**:
> - Seluruh berkas `.env` dan `~/.cdsapirc` memuat informasi autentikasi rahasia. Pastikan izin akses berkas diatur terbatas bagi pemilik akun (`chmod 600`) dan **dilarang keras** mengunggah atau melakukan *commit* berkas kredensial ke repositori Git publik.
> - Periksa apakah berkas `.env` sudah ikut tersalin saat proses migrasi folder; apabila belum ada atau kunci API perlu diperbarui, buat ulang menggunakan templat standar di bawah ini.

### 6.1 Portal ZCRA (Observasi Real-Time & Nowcasting)
1. **`$CIS_ROOT/OBS_REALTIME/.env`** *(templat: `OBS_REALTIME/.env.example`)*:
   ```ini
   ZCRA_URL=https://zcra.cwssibu.org/data
   ZCRA_EMAIL=<email_zcra_anda>
   TEMPORAL_LEVEL=5 Minutes
   WINDOW_HOURS=24
   ```
2. **`$CIS_ROOT/AWQM_SYSTEM/AWQM_NOWCAST/.env`** *(templat: `AWQM_SYSTEM/AWQM_NOWCAST/.env.example`)*:
   ```ini
   ZCRA_URL=https://zcra.cwssibu.org/data
   ZCRA_EMAIL=<email_zcra_anda>
   ```

### 6.2 Portal ZCRA & Copernicus Marine (Training / Sinkronisasi Data Laut)
3. **`$CIS_ROOT/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/.env`** dan **`$CIS_ROOT/AWQM_FORECAST_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/.env`** *(templat: `.env.example` di masing-masing direktori)*:
   ```ini
   # Portal ZCRA / SINAUBUMI
   DEFAULT_URL=https://zcra.cwssibu.org/data
   DEFAULT_EMAIL=<email_zcra_anda>

   # Copernicus Marine Service / CMEMS (opsional jika menggunakan --with-marine)
   MARINE_EMAIL=<email_copernicus_marine_anda>
   MARINE_KEY=<password_copernicus_marine_anda>
   ```

### 6.3 Weather Underground (`forecast_wundermap`), ECMWF CDS & EarthDataHub (`S2S-PKLG`)
4. **`$CIS_ROOT/forecast_wundermap/.env`** *(templat: `forecast_wundermap/.env.example`)*:
   ```ini
   WUNDERGROUND_BASE_URL=https://api.weather.com
   WUNDERGROUND_FORECAST_API_KEY=<api_key_wunderground_forecast>
   WUNDERGROUND_API_KEY=<api_key_wunderground_utama>
   ```
5. **`$CIS_ROOT/S2S-PKLG/S2S_System/.env`** *(templat terpusat: `$CIS_ROOT/S2S-PKLG/S2S_System/.env.example` — dibaca bersama oleh `S2S_Operational` dan seluruh `S2S_ModelTraining`)*:
   ```bash
   cp "$CIS_ROOT/S2S-PKLG/S2S_System/.env.example" "$CIS_ROOT/S2S-PKLG/S2S_System/.env"
   ```
   Isi berkas `.env`:
   ```ini
   # 1. ECMWF Climate Data Store (CDS) API
   CDS_API_URL=https://ecds.ecmwf.int/api
   CDS_API_EMAIL=<email_cds_anda>
   CDS_API_KEY=<api_key_cds_anda>

   # 2. DestinE EarthDataHub (EDH) API — ERA5 Zarr
   EDH_BASE_URL=https://data.earthdatahub.destine.eu/era5/era5-single-levels-atmosphere-v0.zarr
   API_DATAHUB=<token_earthdatahub_anda>

   # 3. Weather Underground API (untuk crawling AWS saat retraining S2S)
   WUNDERGROUND_BASE_URL=https://api.weather.com
   WUNDERGROUND_API_KEY=<api_key_wunderground_utama>
   WUNDERGROUND_API_KEYS=<api_key_1>,<api_key_2>,<api_key_3>
   ```
6. **Konfigurasi Global CDS API (`~/.cdsapirc`)** — Wajib ada pada direktori `$HOME` akun HPC pelaksana:
   ```bash
   cat << 'EOF' > ~/.cdsapirc
   url: https://ecds.ecmwf.int/api
   key: <api_key_cds_anda>
   EOF
   chmod 600 ~/.cdsapirc
   ```
7. *(Opsional — kredensial terpusat & modul ERA5-ZARR)*:
   - **`$CIS_ROOT/.env`** *(salin dari `$CIS_ROOT/.env.example`)* berlaku sebagai *fallback* master untuk seluruh 7 subsistem apabila berkas `.env` lokal subsistem belum didefinisikan.
   - **`$CIS_ROOT/S2S-PKLG/ERA5-ZARR/.env`** *(salin dari `.env.example`, berisi `API_DATAHUB=<token_earthdatahub_anda>`)*.

### 6.4 Verifikasi Cepat Kelengkapan & Pengamanan Izin Berkas Kredensial
Jalankan pemeriksaan berikut untuk memastikan tidak ada berkas kredensial yang hilang atau kosong, sekaligus mengamankan izin baca berkas `.env`:

```bash
for f in \
    "$CIS_ROOT/.env" \
    "$CIS_ROOT/OBS_REALTIME/.env" \
    "$CIS_ROOT/forecast_wundermap/.env" \
    "$CIS_ROOT/AWQM_SYSTEM/AWQM_NOWCAST/.env" \
    "$CIS_ROOT/AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/.env" \
    "$CIS_ROOT/AWQM_FORECAST_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/.env" \
    "$CIS_ROOT/S2S-PKLG/S2S_System/.env" \
    "$CIS_ROOT/S2S-PKLG/ERA5-ZARR/.env" \
    "$HOME/.cdsapirc"; do
    if [ -s "$f" ]; then
        chmod 600 "$f" 2>/dev/null || true
        echo "[OK]      $f"
    else
        echo "[MISSING] $f"
    fi
done
```

### 6.5 Prosedur Rotasi Kredensial & Tata Kelola Keamanan Git
Seluruh 37 skrip Python dan dokumentasi pada ekosistem `CIS_Pekalongan` telah **100% bebas dari *hardcoded credentials*** dan hanya membaca secara dinamis dari `.env` (dengan dukungan root `$CIS_ROOT/.env` sebagai *fallback* terpusat). Root `.gitignore` serta `.gitignore` masing-masing subsistem telah dikonfigurasi untuk mengabaikan `.env`, `.env.*` (`!.env.example`), `.cdsapirc`, `.ecmwfapirc`, `.copernicusmarine*`, `*.key`, dan `*.pem`.

Apabila diperlukan **rotasi kredensial berkala** (atau pasca-insiden), lakukan regenerasi pada portal penyedia lalu perbarui berkas `.env` sesuai tabel berikut:

| Layanan Eksternal | Variabel Lingkungan | Portal Rotasi / Reset | Berkas `.env` Terdampak |
| :--- | :--- | :--- | :--- |
| **Portal ZCRA / SINAUBUMI** | `ZCRA_EMAIL`, `DEFAULT_EMAIL` | `zcra.cwssibu.org/data` | `$CIS_ROOT/.env`, `OBS_REALTIME/.env`, `AWQM_SYSTEM/AWQM_NOWCAST/.env`, `AWQM_{SYSTEM,FORECAST_SYSTEM}/AWQM_MODEL_TRAINING_AUTOMATIC/.env` |
| **Copernicus Marine (CMEMS)** | `MARINE_EMAIL`, `MARINE_KEY` | `data.marine.copernicus.eu` | `$CIS_ROOT/.env`, `AWQM_{SYSTEM,FORECAST_SYSTEM}/AWQM_MODEL_TRAINING_AUTOMATIC/.env` |
| **ECMWF CDS API** | `CDS_API_EMAIL`, `CDS_API_KEY` | `ecds.ecmwf.int/profile` | `$CIS_ROOT/.env`, `S2S-PKLG/S2S_System/.env`, dan `~/.cdsapirc` (`chmod 600`) |
| **DestinE EarthDataHub (EDH)** | `API_DATAHUB` | `earthdatahub.destine.eu` | `$CIS_ROOT/.env`, `S2S-PKLG/S2S_System/.env`, `S2S-PKLG/ERA5-ZARR/.env` |
| **Weather Underground** | `WUNDERGROUND_API_KEY`, `WUNDERGROUND_API_KEYS`, `WUNDERGROUND_FORECAST_API_KEY` | `wunderground.com/member/api-keys` | `$CIS_ROOT/.env`, `forecast_wundermap/.env`, `S2S-PKLG/S2S_System/.env` |

> [!TIP]
> **Kriteria Keberhasilan Tahap 4 (*Exit Criteria*)**:
> 1. Seluruh 9 baris pemeriksaan pada Subbab 6.4 menampilkan status `[OK]` (tidak ada `[MISSING]`).
> 2. Seluruh placeholder `<...>` telah diganti dengan kredensial produksi yang valid, izin `~/.cdsapirc` dan `.env` bernilai `600`, dan tidak ada kredensial *hardcoded* di dalam skrip `.py`/`.md`.

---

## BAB 7 — Prosedur Tahap 5: Uji Coba Manual (*Smoke Test*) & Health Check Berurutan (Hulu ke Hilir)

**Tujuan Tahap**: Memastikan setiap subsistem dapat berjalan penuh tanpa galat pada lingkungan HPC target dan memproduksi berkas keluaran terbaru secara valid **sebelum penjadwalan otomatis diaktifkan**.

> [!IMPORTANT]
> **Aturan Urutan Eksekusi & Variabel Pengaman HPC**:
> - Pengujian **WAJIB dijalankan berurutan dari Langkah 5.1 hingga Langkah 5.7** sesuai arah ketergantungan data hulu-ke-hilir (Subsistem 7 `AWQM_S2S_SYSTEM` dieksekusi tepat setelah Subsistem 4 dan Subsistem 5, sedangkan Subsistem 6 `harga_pangan` yang independen dieksekusi terakhir).
> - Sebelum menjalankan Langkah 5.1, aktifkan variabel pengaman multi-threading dan HDF5 berikut pada sesi terminal untuk mencegah *crash file-locking* HDF5/NetCDF pada sistem berkas paralel HPC (NFS/Lustre/GPFS) serta menghindari *CPU thread oversubscription*:

```bash
conda activate climate_pekal
export PYTHON_BIN="$(which python)"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR
```

### 7.1 Langkah 5.1 — Subsistem 1: `OBS_REALTIME` (Observasi Sensor 5 Menit)
```bash
"$PYTHON_BIN" "$CIS_ROOT/OBS_REALTIME/retrieve_realtime_zcra.py"

# Verifikasi output:
ls -lh "$CIS_ROOT/Output/Weather_RealTime/"* "$CIS_ROOT/Output/WaterQuality_RealTime/"*
```
*(Alternatif mode daemon terus-menerus tiap 5 menit apabila server tidak menggunakan cron: `"$PYTHON_BIN" "$CIS_ROOT/OBS_REALTIME/retrieve_realtime_zcra.py" --daemon --interval 300`)*

### 7.2 Langkah 5.2 — Subsistem 2: `forecast_wundermap` (Prakiraan Cuaca DAS)
```bash
"$PYTHON_BIN" "$CIS_ROOT/forecast_wundermap/fetch_wunderground_forecast.py"

# Verifikasi output:
ls -lh "$CIS_ROOT/Output/Weather_Nowcast/"*_all_stations.csv "$CIS_ROOT/Output/Weather_Forecast/"*_all_stations.csv
```

### 7.3 Langkah 5.3 — Subsistem 3: `AWQM_SYSTEM` (Nowcasting Kualitas Air 24 Jam & EWS Taktis v3.0.0)
```bash
# 1. Health Check
"$PYTHON_BIN" "$CIS_ROOT/AWQM_SYSTEM/master_orchestrator.py" --check-health

# 2. Eksekusi Operasional Nowcasting 24 Jam + EWS Taktis v3.0.0 (default: terlepas dari ML AWQ)
"$PYTHON_BIN" "$CIS_ROOT/AWQM_SYSTEM/AWQM_NOWCAST/main.py"

# 2b. (Opsional) Uji mandiri EWS Taktis saja tanpa inferensi ML (atau tambah --realtime-only / --use-awq-ml)
"$PYTHON_BIN" "$CIS_ROOT/AWQM_SYSTEM/AWQM_NOWCAST/ews_engine.py"

# Verifikasi output:
ls -lh "$CIS_ROOT/Output/WaterQuality_Nowcast/"*_latest.*
```

### 7.4 Langkah 5.4 — Subsistem 4: `AWQM_FORECAST_SYSTEM` (Forecasting Kualitas Air 10 Hari & EWS Strategis v2.0.0)
```bash
# 1. Health Check
"$PYTHON_BIN" "$CIS_ROOT/AWQM_FORECAST_SYSTEM/master_orchestrator.py" --check-health

# 2. Eksekusi Operasional Harian (QC + Preprocessing + Inferensi 280 Model ML + Bias Correction + EWS v2.0.0)
"$PYTHON_BIN" "$CIS_ROOT/AWQM_FORECAST_SYSTEM/master_orchestrator.py" --daily-run --skip-retrieval

# 2b. (Opsional) Uji mandiri EWS Strategis 10-Hari berbasis Cuaca + Pasut Astronomis + Jangkar Real-Time
"$PYTHON_BIN" "$CIS_ROOT/AWQM_FORECAST_SYSTEM/AWQM_FORECAST/ews_strategic_engine.py"

# Verifikasi output:
ls -lh "$CIS_ROOT/Output/WaterQuality_Forecast/"*_latest.*
```
*(Catatan: Jika hanya ingin menguji inferensi ML + EWS 10 hari tanpa proses QC ulang, jalankan `"$PYTHON_BIN" "$CIS_ROOT/AWQM_FORECAST_SYSTEM/AWQM_FORECAST/main.py"`. Secara default, EWS Strategis v2.0.0 berjalan tanpa ketergantungan ML AWQ (`awq_ml_used_for_alerts: false`).)*

### 7.5 Langkah 5.5 — Subsistem 5: `S2S-PKLG/S2S_System` (Iklim Spasial 1 km – 34 Hari)
```bash
# 1. Health Check Menyeluruh (5/5 Checks)
"$PYTHON_BIN" "$CIS_ROOT/S2S-PKLG/S2S_System/crosscheck_system_health.py"

# 2. (Opsional saat uji pertama jika ingin menarik GRIB GCM S2S terbaru dari ECMWF CDS API)
"$PYTHON_BIN" -c "import sys; sys.path.insert(0, '$CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational'); from datetime import datetime; from Pulling.run_pulling import run_pulling; run_pulling(datetime.now())"

# 3. Eksekusi Downscaling SRDRN 1 km (8 Variabel) + Audit Physical Governor
"$PYTHON_BIN" "$CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/main_operational.py" --vars all

# Verifikasi output Dual Master Zarr (latest + compiled) & CSV stasiun:
ls -ld "$CIS_ROOT/Output/Weather_S2S/"*/*.zarr
ls -lh "$CIS_ROOT/Output/Weather_S2S/"*/*.csv
```

### 7.6 Langkah 5.6 — Subsistem 7: `AWQM_S2S_SYSTEM` (Outlook Kualitas Air S2S 1–34 Hari & EWS v2.0.0)
```bash
# 1. Health Check & Unit Test Kontrak Schema
"$PYTHON_BIN" "$CIS_ROOT/AWQM_S2S_SYSTEM/master_orchestrator.py" --check-health
"$PYTHON_BIN" -m unittest "$CIS_ROOT/AWQM_S2S_SYSTEM/tests/test_awqm_s2s.py"

# 2. Eksekusi Operasional Harian (Mingguan W1-W5 & Dasarian D1-D3 + EWS v2.0.0 S2S_CLIMATE_TIDAL_PHYSICS)
"$PYTHON_BIN" "$CIS_ROOT/AWQM_S2S_SYSTEM/master_orchestrator.py" --daily-run

# 2b. (Opsional) Eksekusi mandiri EWS S2S v2.0.0 tanpa inferensi ML kuantil AWQ
"$PYTHON_BIN" "$CIS_ROOT/AWQM_S2S_SYSTEM/ews/ews_s2s_engine.py"

# Verifikasi output:
ls -lh "$CIS_ROOT/Output/WaterQuality_S2S/"*_latest.*
```

### 7.7 Langkah 5.7 — Subsistem 6: `harga_pangan` (Scraper Harga Pangan Pasar Pekalongan)
```bash
cd "$CIS_ROOT/harga_pangan" && "$PYTHON_BIN" scraper.py

# Verifikasi output:
ls -lh "$CIS_ROOT/Output/FoodPrice/harga_pangan"*.csv
```

> [!TIP]
> **Kriteria Keberhasilan Tahap 5 (*Exit Criteria*)**:
> 1. Seluruh 4 *health check* diagnostik (`AWQM_SYSTEM`, `AWQM_FORECAST_SYSTEM`, `S2S-PKLG`, `AWQM_S2S_SYSTEM`) dan *unit test* `test_awqm_s2s.py` selesai dengan kode keluar `0` (*pass*).
> 2. Seluruh 7 subsistem menghasilkan berkas keluaran terbaru (`*_latest.*`, `*.csv`, `.json`, `.zarr`) dengan ukuran tidak nol (*non-zero*) dan *timestamp* sesuai waktu pengujian.

---

## BAB 8 — Prosedur Tahap 6: Aktivasi Penjadwalan Produksi (`crontab` & Opsi Slurm HPC)

**Tujuan Tahap**: Mengotomatiskan seluruh siklus operasional 7 subsistem beserta pemeliharaan log mingguan secara terkoordinasi, selaras dengan urutan ketergantungan data dan kebijakan sumber daya klaster HPC.

### 8.1 Matriks Konversi Jadwal Produksi (WIB vs UTC)
Sebagai acuan cepat bagi operator pada server HPC yang menggunakan zona waktu sistem `UTC` (dan mengabaikan variabel `TZ=Asia/Jakarta` di Crontab), gunakan tabel konversi berikut:

| Urutan Cron | Subsistem / Pekerjaan | Jadwal WIB (`Asia/Jakarta`) | Ekspresi Cron WIB | Ekspresi Cron UTC (WIB − 7 Jam) |
| :---: | :--- | :--- | :--- | :--- |
| `# 1` | `OBS_REALTIME` | Setiap 5 menit | `*/5 * * * *` | `*/5 * * * *` |
| `# 2` | `forecast_wundermap` | Setiap 1 jam (menit :02) | `2 * * * *` | `2 * * * *` |
| `# 3` | `AWQM_SYSTEM` | Setiap 1 jam (menit :05) | `5 * * * *` | `5 * * * *` |
| `# 4` | `AWQM_FORECAST_SYSTEM` | Harian 00:30 WIB | `30 0 * * *` | `30 17 * * *` |
| `# 5` | `S2S-PKLG` Pulling GCM → Downscaling SRDRN (sekuensial) | Harian 01:00 WIB | `0 1 * * *` | `0 18 * * *` |
| `# 6` | `AWQM_S2S_SYSTEM` | Harian 02:45 WIB (siap <03:00) | `45 2 * * *` | `45 19 * * *` |
| `# 7` | `harga_pangan` | Harian 08:00 WIB | `0 8 * * *` | `0 1 * * *` |
| `# 8` | Housekeeping & Rotasi Log S2S (>365 hari) | Minggu 00:15 WIB | `15 0 * * 0` | `15 17 * * 6` |
| `R1` | Retraining `AWQM_SYSTEM` | Tgl 1 Mar & Sep, 03:30 WIB | `30 3 1 3,9 *` | `30 20 1 3,9 *` *(03:30 WIB tgl 2)* |
| `R2` | Retraining `AWQM_FORECAST_SYSTEM` | Tgl 1 Apr & Okt, 03:30 WIB | `30 3 1 4,10 *` | `30 20 1 4,10 *` *(03:30 WIB tgl 2)* |
| `R3` | Retraining `S2S-PKLG/S2S_System` (GPU) | Tgl 1 Mei & Nov, 03:30 WIB | `30 3 1 5,11 *` | `30 20 1 5,11 *` *(03:30 WIB tgl 2)* |
| `R4` | Retraining `AWQM_S2S_SYSTEM` + Backtest | Tgl 1 Jan & Jul, 03:30 WIB | `30 3 1 1,7 *` | `30 20 1 1,7 *` *(03:30 WIB tgl 2)* |

### 8.2 Konfigurasi Master Crontab (Login / Service Node dengan Akses Cron)
1. Pastikan daemon `cron` / `crond` aktif di node target:
   ```bash
   pgrep -x cron || pgrep -x crond || echo "PERINGATAN: daemon cron tidak terdeteksi di node ini!"
   ```
2. Buka editor crontab akun pelaksana:
   ```bash
   crontab -e
   ```
3. Tempel blok Master Crontab berikut dan **sesuaikan nilai `CIS_ROOT`, `CONDA_ENV_BIN`, `PATH`, dan `PYTHON_BIN`** dengan hasil Tahap 1 (Subbab 3.1) dan Tahap 2 (Subbab 4.5):

```cron
# ==============================================================================
# MASTER CRONTAB: CIS_PEKALONGAN (CUACA, KUALITAS AIR, IKLIM S2S & HARGA PANGAN)
# ==============================================================================
SHELL=/bin/bash
TZ=Asia/Jakarta
CONDA_ENV_BIN=/home/<USER_HPC>/miniconda3/envs/climate_pekal/bin
PATH=/home/<USER_HPC>/miniconda3/envs/climate_pekal/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
PYTHON_BIN=/home/<USER_HPC>/miniconda3/envs/climate_pekal/bin/python
CIS_ROOT=/path/to/CIS_Pekalongan

# Pengaman Multi-Threading, GPU MIG & HDF5 untuk Filesystem HPC (NFS/Lustre/GPFS)
CUDA_VISIBLE_DEVICES=0
OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
MKL_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1
HDF5_USE_FILE_LOCKING=FALSE
GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR

# 1. [SETIAP 5 MENIT] Akuisisi Observasi Real-Time ZCRA (Resolusi 5 Menit, Overwrite 24 Jam)
*/5 * * * * $PYTHON_BIN $CIS_ROOT/OBS_REALTIME/retrieve_realtime_zcra.py >> $CIS_ROOT/OBS_REALTIME/realtime.log 2>&1

# 2. [SETIAP 1 JAM - Menit ke-02] Update Prakiraan Cuaca Wunderground (IPEKAL5 - IPEKAL8)
2 * * * * $PYTHON_BIN $CIS_ROOT/forecast_wundermap/fetch_wunderground_forecast.py >> $CIS_ROOT/forecast_wundermap/wundermap.log 2>&1

# 3. [SETIAP 1 JAM - Menit ke-05] Nowcasting Kualitas Air 24 Jam & EWS Taktis 9 Skenario
5 * * * * $PYTHON_BIN $CIS_ROOT/AWQM_SYSTEM/AWQM_NOWCAST/main.py >> $CIS_ROOT/AWQM_SYSTEM/logs/hourly_nowcast.log 2>&1

# 4. [SETIAP HARI - Pukul 00:30 WIB] Forecasting Kualitas Air 10 Hari & Kalkulator Logistik EWS
30 0 * * * $PYTHON_BIN $CIS_ROOT/AWQM_FORECAST_SYSTEM/master_orchestrator.py --daily-run --skip-retrieval >> $CIS_ROOT/AWQM_FORECAST_SYSTEM/logs/daily_forecast.log 2>&1

# 5. [SETIAP HARI - Pukul 01:00 WIB] S2S-PKLG Sekuensial: Pulling GCM ECMWF CDS API -> Downscaling SRDRN 1 km
0 1 * * * $PYTHON_BIN -c "import sys; sys.path.insert(0, '$CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational'); from datetime import datetime; from Pulling.run_pulling import run_pulling; run_pulling(datetime.now())" >> $CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/logs/s2s_pulling.log 2>&1; $PYTHON_BIN $CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/main_operational.py --vars all >> $CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/logs/s2s_operational.log 2>&1

# 6. [SETIAP HARI - Pukul 02:45 WIB] Outlook Kualitas Air Sub-Seasonal S2S (1-34 Hari | Siap Sebelum 03:00 WIB)
45 2 * * * $PYTHON_BIN $CIS_ROOT/AWQM_S2S_SYSTEM/master_orchestrator.py --daily-run >> $CIS_ROOT/AWQM_S2S_SYSTEM/logs/s2s_awq_daily.log 2>&1

# 7. [SETIAP HARI - Pukul 08:00 WIB] Scraping Harga Pangan Pasar Kota & Kab. Pekalongan
0 8 * * * cd $CIS_ROOT/harga_pangan && $PYTHON_BIN scraper.py >> $CIS_ROOT/harga_pangan/scraper.log 2>&1

# 8. [MINGGUAN - Minggu Pukul 00:15 WIB] Housekeeping Penuh (Rotasi Log >365 Hari / Tahunan, Cek Disk & Bersihkan *.idx/*.tmp/*.part)
15 0 * * 0 $PYTHON_BIN $CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/Predict/Shared/housekeeping.py --retention-days 365 >> $CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/logs/housekeeping.log 2>&1

# ==============================================================================
# RETRAINING BERKALA 6-BULANAN BERTAHAP (TERPISAH ANTARBULAN - 03:30 WIB)
# ==============================================================================
# R1. [BULAN 3 & 9 - Tgl 1 Mar & 1 Sep 03:30 WIB] Retraining AWQM_SYSTEM (Nowcast 24h)
30 3 1 3,9 * $PYTHON_BIN $CIS_ROOT/AWQM_SYSTEM/master_orchestrator.py --stage all --with-marine >> $CIS_ROOT/AWQM_SYSTEM/logs/retrain_semiannual.log 2>&1

# R2. [BULAN 4 & 10 - Tgl 1 Apr & 1 Okt 03:30 WIB] Retraining AWQM_FORECAST_SYSTEM (10-Hari)
30 3 1 4,10 * $PYTHON_BIN $CIS_ROOT/AWQM_FORECAST_SYSTEM/master_orchestrator.py --stage all --with-marine >> $CIS_ROOT/AWQM_FORECAST_SYSTEM/logs/retrain_semiannual.log 2>&1

# R3. [BULAN 5 & 11 - Tgl 1 Mei & 1 Nov 03:30 WIB] Retraining S2S-PKLG/S2S_System 8 Variabel (GPU)
30 3 1 5,11 * mkdir -p $CIS_ROOT/S2S-PKLG/S2S_System/logs && cd $CIS_ROOT/S2S-PKLG/S2S_System && $PYTHON_BIN $CIS_ROOT/S2S-PKLG/S2S_System/train_pipeline_master_s2s.py --force-new-cycle --with-upstream --overwrite >> $CIS_ROOT/S2S-PKLG/S2S_System/logs/retrain_semiannual.log 2>&1

# R4. [BULAN 1 & 7 - Tgl 1 Jan & 1 Jul 03:30 WIB] Retraining AWQM_S2S_SYSTEM + Backtest (pasca R2 & R3)
30 3 1 1,7 * $PYTHON_BIN $CIS_ROOT/AWQM_S2S_SYSTEM/master_orchestrator.py --train --backtest >> $CIS_ROOT/AWQM_S2S_SYSTEM/logs/retrain_semiannual.log 2>&1
```

> [!NOTE]
> **Verifikasi Zona Waktu Crontab**: Server produksi **`hpc2`** menggunakan zona waktu **`Asia/Jakarta` (WIB)**, sehingga ekspresi crontab langsung memakai jam WIB (Subbab 8.2.1). Apabila suatu saat dideploy ke server HPC lain yang memakai zona waktu `UTC` (dan daemon cron mengabaikan `TZ=Asia/Jakarta`), gunakan kolom **Ekspresi Cron UTC (WIB − 7 Jam)** pada tabel Subbab 8.1.

#### 8.2.1 Skrip Crontab Produksi Siap Pakai untuk `hpc2` (`weather@hpc2`, Zona Waktu WIB / `Asia/Jakarta`, Siap Sebelum 03:00 WIB)
Berkas crontab siap pasang tersedia langsung di **`$CIS_ROOT/crontab_hpc2_cis_pekalongan.cron`** beserta skrip pemasangnya **`$CIS_ROOT/install_crontab_hpc2.sh`** (otomatis membuat direktori `logs/`, mencadangkan crontab lama, lalu memasang jadwal produksi dini hari berikut sehingga seluruh ramalan cuaca, kualitas air 10 hari, dan outlook S2S 34 hari sudah **100% siap sebelum 03:00 WIB** bagi petani & petambak):

```bash
# Pemasangan otomatis 1 perintah di hpc2 (membuat backup crontab lama + verifikasi crontab -l):
chmod +x "$CIS_ROOT/install_crontab_hpc2.sh"
bash "$CIS_ROOT/install_crontab_hpc2.sh"
```

Isi lengkap berkas **`$CIS_ROOT/crontab_hpc2_cis_pekalongan.cron`** *(dapat pula dipasang langsung via `crontab "$CIS_ROOT/crontab_hpc2_cis_pekalongan.cron"`)*:

```cron
# ==============================================================================
# MASTER CRONTAB PRODUKSI HPC2 (weather@hpc2) — EKOSISTEM CIS_PEKALONGAN
# Server Timezone : Asia/Jakarta (WIB) — Seluruh Ramalan Siap Sebelum 03:00 WIB
# GPU Node        : NVIDIA A100-SXM4-80GB MIG 1g.10gb (CUDA_VISIBLE_DEVICES=0)
# ==============================================================================
SHELL=/bin/bash
TZ=Asia/Jakarta
CONDA_ENV_BIN=/home/weather/miniconda3/envs/climate_pekal/bin
PATH=/home/weather/miniconda3/envs/climate_pekal/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
PYTHON_BIN=/home/weather/miniconda3/envs/climate_pekal/bin/python
CIS_ROOT=/raid/AFQ_CIS_Automation/CIS_Pekalongan

# Pengaman GPU MIG, Multi-Threading & HDF5 untuk Filesystem HPC
CUDA_VISIBLE_DEVICES=0
OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
MKL_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1
HDF5_USE_FILE_LOCKING=FALSE
GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR

# 1. [SETIAP 5 MENIT] Akuisisi Observasi Real-Time ZCRA (5-Menitan, Rolling 24 Jam)
*/5 * * * * $PYTHON_BIN $CIS_ROOT/OBS_REALTIME/retrieve_realtime_zcra.py >> $CIS_ROOT/OBS_REALTIME/realtime.log 2>&1

# 2. [SETIAP 1 JAM - Menit :02] Prakiraan Cuaca Wunderground DAS Pekalongan (IPEKAL5-8)
2 * * * * $PYTHON_BIN $CIS_ROOT/forecast_wundermap/fetch_wunderground_forecast.py >> $CIS_ROOT/forecast_wundermap/wundermap.log 2>&1

# 3. [SETIAP 1 JAM - Menit :05] Nowcasting Kualitas Air 24 Jam & EWS Taktis 9 Skenario
5 * * * * $PYTHON_BIN $CIS_ROOT/AWQM_SYSTEM/AWQM_NOWCAST/main.py >> $CIS_ROOT/AWQM_SYSTEM/logs/hourly_nowcast.log 2>&1

# 4. [HARIAN - 00:30 WIB] Forecasting Kualitas Air 10 Hari & Kalkulator Logistik EWS (data D-1 tuntas 00:00 WIB)
30 0 * * * $PYTHON_BIN $CIS_ROOT/AWQM_FORECAST_SYSTEM/master_orchestrator.py --daily-run --skip-retrieval >> $CIS_ROOT/AWQM_FORECAST_SYSTEM/logs/daily_forecast.log 2>&1

# 5. [HARIAN - 01:00 WIB] S2S-PKLG Sekuensial: Pulling GCM ECMWF CDS API -> Downscaling SRDRN 1 km (GPU A100 MIG)
0 1 * * * bash $CIS_ROOT/run_s2s_daily.sh

# 6. [HARIAN - 02:45 WIB] Outlook Kualitas Air Sub-Seasonal S2S (1-34 Hari | Siap Sebelum 03:00 WIB)
45 2 * * * $PYTHON_BIN $CIS_ROOT/AWQM_S2S_SYSTEM/master_orchestrator.py --daily-run >> $CIS_ROOT/AWQM_S2S_SYSTEM/logs/s2s_awq_daily.log 2>&1

# 7. [HARIAN - 08:00 WIB] Scraping Harga Pangan Pasar Kota & Kab. Pekalongan (menunggu input pasar pagi)
0 8 * * * cd $CIS_ROOT/harga_pangan && $PYTHON_BIN scraper.py >> $CIS_ROOT/harga_pangan/scraper.log 2>&1

# 8. [MINGGUAN - Minggu 00:15 WIB] Housekeeping Penuh (Rotasi Log >365 Hari / Tahunan, Cek Disk & Bersihkan *.idx/*.tmp/*.part)
15 0 * * 0 $PYTHON_BIN $CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/Predict/Shared/housekeeping.py --retention-days 365 >> $CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/logs/housekeeping.log 2>&1

# ==============================================================================
# RETRAINING BERKALA 6-BULANAN BERTAHAP (TERPISAH ANTARBULAN - 03:30 WIB)
# ==============================================================================
# R1. AWQM_SYSTEM (Tgl 1 Mar & 1 Sep / Bulan 3,9)
30 3 1 3,9 * $PYTHON_BIN $CIS_ROOT/AWQM_SYSTEM/master_orchestrator.py --stage all --with-marine >> $CIS_ROOT/AWQM_SYSTEM/logs/retrain_semiannual.log 2>&1

# R2. AWQM_FORECAST_SYSTEM (Tgl 1 Apr & 1 Okt / Bulan 4,10)
30 3 1 4,10 * $PYTHON_BIN $CIS_ROOT/AWQM_FORECAST_SYSTEM/master_orchestrator.py --stage all --with-marine >> $CIS_ROOT/AWQM_FORECAST_SYSTEM/logs/retrain_semiannual.log 2>&1

# R3. S2S-PKLG/S2S_System 8 Variabel GPU (Tgl 1 Mei & 1 Nov / Bulan 5,11)
30 3 1 5,11 * mkdir -p $CIS_ROOT/S2S-PKLG/S2S_System/logs && cd $CIS_ROOT/S2S-PKLG/S2S_System && $PYTHON_BIN $CIS_ROOT/S2S-PKLG/S2S_System/train_pipeline_master_s2s.py --force-new-cycle --with-upstream --overwrite >> $CIS_ROOT/S2S-PKLG/S2S_System/logs/retrain_semiannual.log 2>&1

# R4. AWQM_S2S_SYSTEM + Backtest (Tgl 1 Jan & 1 Jul / Bulan 1,7 - pasca R2 & R3)
30 3 1 1,7 * $PYTHON_BIN $CIS_ROOT/AWQM_S2S_SYSTEM/master_orchestrator.py --train --backtest >> $CIS_ROOT/AWQM_S2S_SYSTEM/logs/retrain_semiannual.log 2>&1
```

> [!WARNING]
> **Jika `crontab -l` sebelumnya sudah memiliki pekerjaan lain** milik pengguna `weather`, jangan langsung menimpa dengan `crontab "$CIS_ROOT/crontab_hpc2_cis_pekalongan.cron"` — gabungkan isinya secara manual lewat `crontab -e` (atau cek dulu berkas backup `crontab_backup_*.txt` yang dibuat otomatis oleh `install_crontab_hpc2.sh`).

4. Verifikasi daftar Crontab aktif dan pantau log eksekusi otomatis pertama setelah menunggu 5–10 menit:
   ```bash
   crontab -l
   tail -n 30 "$CIS_ROOT/OBS_REALTIME/realtime.log"
   ```

### 8.3 Opsi Khusus HPC Berbasis Slurm (Jika Downscaling GPU / Retraining Harus via `sbatch`)
> [!NOTE]
> **Catatan Khusus `hpc2`**: Apabila server target seperti `hpc2` sudah memiliki akses GPU langsung (`NVIDIA A100 MIG`) dan daemon `cron` aktif pada node yang sama, **Subbab 8.3 ini bersifat opsional dan tidak perlu diterapkan** (cukup gunakan Subbab 8.2.1 dengan `$CIS_ROOT/run_s2s_daily.sh`). Gunakan prosedur Slurm di bawah ini **hanya** apabila sistem dideploy pada klaster HPC yang melarang eksekusi GPU di *login node* sehingga beban **Downscaling SRDRN** atau **Retraining S2S** wajib dikirim ke *GPU compute node* melalui `sbatch`.

#### 8.3.1 Skrip Slurm Operasional Harian (Downscaling SRDRN 1 km)
Karena *compute node* Slurm umumnya **tidak memiliki akses internet**, proses **Pulling GCM** tetap berjalan di *login/service node* pada `01:00 WIB`, lalu begitu tuntas langsung mengirim job **Downscaling GPU** ke *compute node* via `sbatch`:

1. Gunakan skrip siap pakai `$CIS_ROOT/S2S-PKLG/S2S_System/run_s2s_slurm.sh` *(path sudah disesuaikan ke `hpc2`: `/raid/AFQ_CIS_Automation/CIS_Pekalongan` & `weather`; cek nama `--partition` dan `--gres` di klaster Slurm dengan `sinfo -o "%P %G"`)*:
   ```bash
   #!/bin/bash
   #SBATCH --job-name=cis_s2s_ops
   #SBATCH --partition=gpu             # Sesuaikan nama partisi GPU di klaster (cek: sinfo -o "%P %G")
   #SBATCH --gres=gpu:1                # Pada klaster MIG spesifik bisa --gres=gpu:1g.10gb:1
   #SBATCH --cpus-per-task=8
   #SBATCH --mem=32G
   #SBATCH --time=01:30:00
   #SBATCH --output=/raid/AFQ_CIS_Automation/CIS_Pekalongan/S2S-PKLG/S2S_System/S2S_Operational/logs/slurm_ops_%j.log

   set -euo pipefail
   export TZ=Asia/Jakarta
   export CIS_ROOT="/raid/AFQ_CIS_Automation/CIS_Pekalongan"
   export PYTHON_BIN="/home/weather/miniconda3/envs/climate_pekal/bin/python"

   # Hormati alokasi GPU dari Slurm (fallback ke GPU 0 bila tidak disetel scheduler)
   export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
   export OMP_NUM_THREADS=1
   export OPENBLAS_NUM_THREADS=1
   export MKL_NUM_THREADS=1
   export NUMEXPR_NUM_THREADS=1
   export HDF5_USE_FILE_LOCKING=FALSE
   export GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR

   mkdir -p "$CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/logs"
   "$PYTHON_BIN" "$CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/main_operational.py" --vars all
   ```
2. Aktifkan izin eksekusi (`chmod +x "$CIS_ROOT/S2S-PKLG/S2S_System/run_s2s_slurm.sh"`), lalu pada Crontab baris `# 5`, rangkai Pulling (di *login node*) → kirim `sbatch` (ke *GPU compute node*):
   ```cron
   0 1 * * * $PYTHON_BIN -c "import sys; sys.path.insert(0, '$CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational'); from datetime import datetime; from Pulling.run_pulling import run_pulling; run_pulling(datetime.now())" >> $CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/logs/s2s_pulling.log 2>&1; sbatch $CIS_ROOT/S2S-PKLG/S2S_System/run_s2s_slurm.sh >> $CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/logs/s2s_submit.log 2>&1
   ```
3. Uji pengiriman & pantau antrean job Slurm:
   ```bash
   sbatch "$CIS_ROOT/S2S-PKLG/S2S_System/run_s2s_slurm.sh"
   squeue -u "$USER"
   ```

#### 8.3.2 Skrip Slurm Retraining 6-Bulanan / Tahunan (`S2S-PKLG` 8 Variabel GPU)
Untuk *retraining* 8 variabel SRDRN di klaster Slurm (setelah data *upstream* ditarik di *login node* yang terhubung internet), gunakan skrip siap pakai `$CIS_ROOT/S2S-PKLG/S2S_System/run_s2s_retrain_slurm.sh`:

```bash
#!/bin/bash
#SBATCH --job-name=cis_s2s_retrain
#SBATCH --partition=gpu             # Sesuaikan partisi GPU durasi panjang (cek: sinfo -o "%P %G")
#SBATCH --gres=gpu:1                # Pada klaster MIG spesifik bisa --gres=gpu:1g.10gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=/raid/AFQ_CIS_Automation/CIS_Pekalongan/S2S-PKLG/S2S_System/logs/slurm_retrain_%j.log

set -euo pipefail
export TZ=Asia/Jakarta
export CIS_ROOT="/raid/AFQ_CIS_Automation/CIS_Pekalongan"
export PYTHON_BIN="/home/weather/miniconda3/envs/climate_pekal/bin/python"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR
export PYTHONUNBUFFERED=1

mkdir -p "$CIS_ROOT/S2S-PKLG/S2S_System/logs"
cd "$CIS_ROOT/S2S-PKLG/S2S_System"
# Mendukung auto-resume otomatis apabila melewati batas --time (kirim ulang sbatch untuk melanjutkan)
"$PYTHON_BIN" train_pipeline_master_s2s.py --overwrite
```

> [!TIP]
> **Kriteria Keberhasilan Tahap 6 (*Exit Criteria*)**:
> 1. `crontab -l` menampilkan seluruh 12 entri jadwal aktif (8 operasional `# 1` s.d. `# 8` + 4 *retraining* bertahap `R1` s.d. `R4`) tanpa salah ketik path `CIS_ROOT`, `PYTHON_BIN`, maupun `run_s2s_daily.sh`.
> 2. Dalam 5–10 menit setelah aktivasi, `OBS_REALTIME/realtime.log` mencatat eksekusi otomatis berhasil; pada siklus jam berikutnya, `wundermap.log` (:02) dan `hourly_nowcast.log` (:05) terekam sukses.
> 3. Apabila menggunakan Slurm, uji `sbatch` berhasil memperoleh *job ID*, tampil di `squeue -u "$USER"`, dan menghasilkan berkas `slurm_ops_<jobid>.log` tanpa galat alokasi GPU.

---

## BAB 9 — Prosedur Tahap 7: Operasional Lanjutan — Retraining, Monitoring, Kontinjensi & Troubleshooting

**Tujuan Tahap**: Menyediakan standar pemeliharaan berkelanjutan bagi operator dan *engineer* untuk menjaga akurasi model melalui *retraining* berkala, memantau kesehatan harian sistem, melakukan *rollback* cepat saat insiden, serta menyelesaikan galat umum di HPC.

### 9.1 SOP Retraining Berkala Model (Siklus 6-Bulanan Terjadwal Bertahap)

Dari 7 subsistem `CIS_Pekalongan`, 3 subsistem hulu/ekonomi (`OBS_REALTIME`, `forecast_wundermap`, `harga_pangan`) hanya bertugas mengakuisisi data (tidak memiliki model ML), sedangkan **4 subsistem berbasis model ML/DL** (`AWQM_SYSTEM`, `AWQM_FORECAST_SYSTEM`, `S2S-PKLG/S2S_System`, dan `AWQM_S2S_SYSTEM`) dijadwalkan untuk di-*retrain* setiap **6 bulan secara bertahap (terpisah bulan)** agar beban CPU/GPU tidak bertabrakan dan rantai dependensi hulu→hilir tetap terjaga:
- **Siklus I**: **Maret (3)** `AWQM_SYSTEM` → **April (4)** `AWQM_FORECAST_SYSTEM` → **Mei (5)** `S2S-PKLG/S2S_System` → **Juli (7)** `AWQM_S2S_SYSTEM`.
- **Siklus II**: **September (9)** `AWQM_SYSTEM` → **Oktober (10)** `AWQM_FORECAST_SYSTEM` → **November (11)** `S2S-PKLG/S2S_System` → **Januari (1)** `AWQM_S2S_SYSTEM`.

#### 9.1.1 Matriks 4 Subsistem Retraining & Jadwal Terpisah Antarbulan

| Urutan | Subsistem | Cakupan Model yang Dilatih Ulang | Resource | Jadwal Retraining (Bulan) | Skrip Background & Resume |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **R1** | `AWQM_SYSTEM` | Ensemble Nowcasting 24 jam (696 `.pkl`) + Hybrid Bias Correction (1.296 `.pkl`) | CPU Multi-Core | **Bulan 3 & 9** (Mar & Sep) | `AWQM_SYSTEM/resume_training.sh` |
| **R2** | `AWQM_FORECAST_SYSTEM` | Ensemble Forecast 10 hari (560 `.pkl`) + Bias Correction (560 `.pkl`) + QC Clean Dataset | CPU Multi-Core | **Bulan 4 & 10** (Apr & Okt) | `AWQM_FORECAST_SYSTEM/resume_training.sh` |
| **R3** | `S2S-PKLG/S2S_System` | ML Bias Correction + Deep Learning SRDRN 1 km (8 var × 3 GCM × 34 lead time = 816 `.pth`) | **GPU (CUDA)** | **Bulan 5 & 11** (Mei & Nov) | `S2S-PKLG/S2S_System/resume_training.sh` & `train_pipeline_master_s2s.py` |
| **R4** | `AWQM_S2S_SYSTEM` | Tidal Harmonics + Kalibrator S2S-AWS + 28 Quantile Response Models (`.joblib`) + Backtest | CPU Ringan | **Bulan 7 & 1** (Jul & Jan — pasca R2 & R3) | `AWQM_S2S_SYSTEM/master_orchestrator.py --train --backtest` |

#### 9.1.2 Prosedur Eksekusi Retraining Terkendali (Direkomendasikan untuk 6-Bulanan / Tahunan)
Retraining skala besar (khususnya R1, R2, dan R3 SRDRN GPU yang berjalan berjam-jam) **disarankan dijalankan secara terkendali di latar belakang (`nohup` / `resume_training.sh`)** dengan dukungan *checkpoint auto-resume* agar aman bila koneksi SSH terputus:

```bash
# Persiapan sesi terminal HPC
conda activate climate_pekal
export CIS_ROOT="/raid/AFQ_CIS_Automation/CIS_Pekalongan"
export PYTHON_BIN="$(which python)"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE

# --- LANGKAH R0: Cadangkan (Snapshot) Model Produksi Aktif Sebelum Retraining ---
SNAP_DIR="$CIS_ROOT/backups/model_snapshot_$(date +%Y%m%d)"
mkdir -p "$SNAP_DIR"
"$PYTHON_BIN" "$CIS_ROOT/AWQM_SYSTEM/master_orchestrator.py" --backup-models
tar -czf "$SNAP_DIR/awqm_forecast_models.tar.gz" -C "$CIS_ROOT/AWQM_FORECAST_SYSTEM/AWQM_FORECAST" FORECAST_MODEL CORRECTION_MODEL
tar -czf "$SNAP_DIR/awqm_s2s_models.tar.gz" -C "$CIS_ROOT/AWQM_S2S_SYSTEM" models

# --- LANGKAH R1: Retraining AWQM_SYSTEM (Nowcasting 24 Jam + ZCRA & Copernicus Marine) ---
cd "$CIS_ROOT/AWQM_SYSTEM"
./resume_training.sh --bg --stage all --with-marine
# Pantau progres: ./resume_training.sh --status | ./resume_training.sh --tail | ./resume_training.sh --stop

# --- LANGKAH R2: Retraining AWQM_FORECAST_SYSTEM (Forecast 10 Hari, Stage 1..6 + Marine) ---
cd "$CIS_ROOT/AWQM_FORECAST_SYSTEM"
./resume_training.sh --bg --stage all --with-marine
# Pantau progres: ./resume_training.sh --status | ./resume_training.sh --tail | ./resume_training.sh --stop

# --- LANGKAH R3: Retraining S2S-PKLG (8 Variabel Iklim 1 km — Siklus 6-Bulanan/Tahunan GPU) ---
cd "$CIS_ROOT/S2S-PKLG/S2S_System"
# Cek status siklus & cutoff data saat ini (otomatis mengunci 31 Des untuk Jan-Jun & 30 Jun untuk Jul-Des):
"$PYTHON_BIN" train_pipeline_master_s2s.py --status
# Mulai siklus retraining baru penuh (tarik data upstream + latih ulang seluruh 8 variabel SRDRN):
nohup "$PYTHON_BIN" train_pipeline_master_s2s.py --force-new-cycle --with-upstream --overwrite \
    > "$CIS_ROOT/S2S-PKLG/S2S_System/logs/nohup_training.log" 2>&1 &
# Jika sempat terhenti di tengah jalan, lanjutkan otomatis dari checkpoint terakhir:
# ./resume_training.sh all --bg
# Pantau progres: ./resume_training.sh status | ./resume_training.sh monitor | ./resume_training.sh stop

# --- LANGKAH R4: Retraining AWQM_S2S_SYSTEM (Jalankan SETELAH R2 & R3 Tuntas!) ---
"$PYTHON_BIN" "$CIS_ROOT/AWQM_S2S_SYSTEM/master_orchestrator.py" --train --backtest
"$PYTHON_BIN" "$CIS_ROOT/AWQM_S2S_SYSTEM/master_orchestrator.py" --check-health
"$PYTHON_BIN" -m unittest "$CIS_ROOT/AWQM_S2S_SYSTEM/tests/test_awqm_s2s.py"
```

> [!NOTE]
> **Mekanisme Kunci Siklus 6-Bulanan S2S (`training_cycle_lock.json`)**:
> `train_pipeline_master_s2s.py` memiliki mekanisme *Cycle Lock* bawaan yang tetap selaras penuh dengan jadwal **Mei & November**: eksekusi **Mei (bulan 5)** masuk Siklus 1 (Jan–Jun) yang otomatis mengunci batas data pada **31 Desember tahun sebelumnya**, sedangkan eksekusi **November (bulan 11)** masuk Siklus 2 (Jul–Des) yang otomatis mengunci batas data pada **30 Juni tahun berjalan** (seluruh arsip ERA5-Land/CMEMS sudah terpublikasi final). Jeda 1 bulan berikutnya (**Juni / Desember**) memastikan hasil R3 tuntas dan terverifikasi sebelum **R4 (`AWQM_S2S_SYSTEM`)** dijalankan pada **Juli (bulan 7) & Januari (bulan 1)**.

#### 9.1.3 Penjadwalan Otomatis Retraining Bertahap via Crontab (`hpc2` — WIB)
Untuk mengotomatiskan *retraining* terpisah antarbulan langsung melalui Crontab di `hpc2` (zona waktu **WIB / `Asia/Jakarta`**), tambahkan blok berikut di bagian bawah `crontab -e`. Eksekusi dimulai pukul **`03:30 WIB` pada tanggal 1** masing-masing bulan (setelah seluruh jendela operasional harian `00:30`–`03:00 WIB` tuntas sehingga tidak bentrok dengan *downscaling* S2S harian):

```cron
# ==============================================================================
# JADWAL RETRAINING BERKALA 6-BULANAN BERTAHAP (TERPISAH ANTARBULAN)
# Zona Waktu Server HPC2: Asia/Jakarta (WIB) | Mulai 03:30 WIB (pasca-operasional)
# ==============================================================================
# R1. Tgl 1 Mar & 1 Sep (Bulan 3,9) pukul 03:30 WIB -> AWQM_SYSTEM (Nowcast 24h)
30 3 1 3,9 * $PYTHON_BIN $CIS_ROOT/AWQM_SYSTEM/master_orchestrator.py --stage all --with-marine >> $CIS_ROOT/AWQM_SYSTEM/logs/retrain_semiannual.log 2>&1

# R2. Tgl 1 Apr & 1 Okt (Bulan 4,10) pukul 03:30 WIB -> AWQM_FORECAST_SYSTEM (10-Hari)
30 3 1 4,10 * $PYTHON_BIN $CIS_ROOT/AWQM_FORECAST_SYSTEM/master_orchestrator.py --stage all --with-marine >> $CIS_ROOT/AWQM_FORECAST_SYSTEM/logs/retrain_semiannual.log 2>&1

# R3. Tgl 1 Mei & 1 Nov (Bulan 5,11) pukul 03:30 WIB -> S2S-PKLG 8 Variabel (GPU A100 MIG)
30 3 1 5,11 * mkdir -p $CIS_ROOT/S2S-PKLG/S2S_System/logs && cd $CIS_ROOT/S2S-PKLG/S2S_System && $PYTHON_BIN $CIS_ROOT/S2S-PKLG/S2S_System/train_pipeline_master_s2s.py --force-new-cycle --with-upstream --overwrite >> $CIS_ROOT/S2S-PKLG/S2S_System/logs/retrain_semiannual.log 2>&1

# R4. Tgl 1 Jan & 1 Jul (Bulan 1,7) pukul 03:30 WIB -> AWQM_S2S_SYSTEM + Backtest (pasca R2 & R3)
30 3 1 1,7 * $PYTHON_BIN $CIS_ROOT/AWQM_S2S_SYSTEM/master_orchestrator.py --train --backtest >> $CIS_ROOT/AWQM_S2S_SYSTEM/logs/retrain_semiannual.log 2>&1
```

> [!TIP]
> Setelah siklus *retraining* selesai, jalankan kembali **4 *health check* diagnostik** pada **Subbab 9.2** untuk memastikan seluruh model baru terpromosi tanpa error dan skor *backtest* meningkat (apabila performa menurun, lakukan *rollback* dari arsip `SNAP_DIR` pada Langkah R0).

### 9.2 Pemeriksaan Kesehatan & Monitoring Output Cepat (*One-Liner Dashboard*)
Operator harian dapat menjalankan rangkaian perintah berikut kapan saja untuk memverifikasi kesegaran *output* dan status kesehatan seluruh 7 subsistem:

```bash
# 1. Cek timestamp modifikasi file output terakhir dari seluruh 7 subsistem
ls -lt \
    "$CIS_ROOT/Output/Weather_RealTime/realtime_status.json" \
    "$CIS_ROOT/Output/WaterQuality_RealTime/realtime_status.json" \
    "$CIS_ROOT/Output/Weather_Nowcast/hourly_forecast_all_stations.csv" \
    "$CIS_ROOT/Output/Weather_Forecast/daily_forecast_all_stations.csv" \
    "$CIS_ROOT/Output/WaterQuality_Nowcast/EWS_REALTIME_ALERT_latest.json" \
    "$CIS_ROOT/Output/WaterQuality_Forecast/EWS_10DAY_STRATEGIC_ALERT_latest.json" \
    "$CIS_ROOT/Output/Weather_S2S/Precip/precip_operational.zarr/.zmetadata" \
    "$CIS_ROOT/Output/Weather_S2S/Precip/precip_master_compiled.zarr/.zmetadata" \
    "$CIS_ROOT/Output/Weather_S2S/Precip/s2s_precip_stations.csv" \
    "$CIS_ROOT/Output/WaterQuality_S2S/EWS_S2S_OUTLOOK_latest.json" \
    "$CIS_ROOT/Output/FoodPrice/harga_pangan.csv"

# 2. Jalankan 4 Health Check Diagnostik
"$PYTHON_BIN" "$CIS_ROOT/AWQM_SYSTEM/master_orchestrator.py" --check-health
"$PYTHON_BIN" "$CIS_ROOT/AWQM_FORECAST_SYSTEM/master_orchestrator.py" --check-health
"$PYTHON_BIN" "$CIS_ROOT/S2S-PKLG/S2S_System/crosscheck_system_health.py"
"$PYTHON_BIN" "$CIS_ROOT/AWQM_S2S_SYSTEM/master_orchestrator.py" --check-health

# 3. Pantau log secara real-time
tail -f "$CIS_ROOT/OBS_REALTIME/realtime.log" "$CIS_ROOT/AWQM_SYSTEM/logs/hourly_nowcast.log"
```

### 9.3 Prosedur Kontinjensi, Pemeliharaan & Rollback Darurat
Apabila terjadi pemeliharaan terjadwal pada klaster HPC, gangguan partisi GPU, atau kegagalan *retraining* model, ikuti prosedur pengendalian berikut:
1. **Jeda Sementara Penjadwalan (*Maintenance Pause*)**: Cadangkan konfigurasi crontab aktif (`crontab -l > "$CIS_ROOT/crontab_backup_$(date +%Y%m%d).txt"`) sebelum menonaktifkan sementara baris yang terdampak melalui `crontab -e`, lalu pulihkan kembali setelah pemeliharaan selesai.
2. **Cadangan Sebelum Retraining (*Pre-Retraining Snapshot*)**: Sebelum menjalankan *retraining* besar pada Subsistem 3, 4, 5, atau 7, pastikan direktori model aktif (`NOWCAST_MODEL`, `FORECAST_MODEL`, `models/response_models`, serta bobot SRDRN) telah dicadangkan agar proses *rollback* dapat dilakukan seketika apabila skor evaluasi *backtest* menurun.
3. **Kontinjensi Gangguan GPU Node (`S2S-PKLG`)**: Apabila partisi GPU HPC sedang tidak tersedia, *downscaling* operasional `main_operational.py --vars all` tetap dapat dijalankan dalam mode CPU atau bertahap per variabel (`--vars precip`, dst.) guna menjaga pasokan data iklim harian ke Subsistem 7 (`AWQM_S2S_SYSTEM`).
4. **Pemeliharaan Disk & Rotasi Log**: Pastikan entri cron `# 8` (`housekeeping.py --retention-days 365`) berjalan rutin setiap hari Minggu untuk menghapus log kedaluwarsa (`> 365 hari` / retensi tahunan), membersihkan berkas sampah sementara (`*.idx`, `*.tmp`, `*.part`), dan memantau sisa kuota penyimpanan.

### 9.4 Panduan Troubleshooting Khusus Deployment HPC

| Gejala / Error | Penyebab Umum di HPC | Solusi Cepat |
| :--- | :--- | :--- |
| `ModuleNotFoundError: No module named 'numpy._core'` | Versi `numpy` terpasang `< 2.0` sementara `.pkl` dilatih dengan NumPy 2.x | `pip install "numpy>=2.0.0,<3.0.0" --force-reinstall` |
| `InconsistentVersionWarning` / error saat load `.pkl` | Versi `scikit-learn` berbeda dari versi training (`1.6.1`) | `pip install "scikit-learn==1.6.1"` |
| `TypeError: open_group() got an unexpected keyword argument 'zarr_format'` | Ketidakcocokan `xarray>=2025` dengan `zarr 2.x` (`zarr_storage.py` memakai `zarr_format=2` milik Zarr v3) | `pip install --upgrade "zarr>=3.0.0" "numcodecs>=0.15.0"` |
| `RuntimeError: device >= 0 && device < num_gpus ... device=1` (PyTorch CUDA) | Node HPC multi-GPU / NVIDIA A100 MIG membatasi akses GPU indeks `>0` | Set `export CUDA_VISIBLE_DEVICES=0` di shell, Crontab & skrip Slurm |
| `RuntimeError: Cannot find the ecCodes library` saat `cfgrib` | `eccodes` diinstall lewat `pip` tanpa shared library C | `conda install -y -c conda-forge eccodes python-eccodes cfgrib` |
| `BlockingIOError` / `HDF5 error: unable to lock file` | Filesystem paralel HPC (Lustre/GPFS/NFS) menolak *file locking* HDF5 | Pastikan `export HDF5_USE_FILE_LOCKING=FALSE` aktif di shell & Crontab |
| `401 Unauthorized` pada ECMWF CDS API | API key kedaluwarsa atau `~/.cdsapirc` belum diatur / izin terlalu terbuka | Perbarui key di `~/.cdsapirc` & `S2S_System/.env`, lalu `chmod 600 ~/.cdsapirc` |
| `CUDA Out of Memory (OOM)` saat `S2S_Operational` | VRAM penuh oleh proses lain atau batch terlalu besar | Jalankan per variabel: `main_operational.py --vars precip` atau jalankan di GPU dengan VRAM ≥ 8 GB |
| `crosscheck_system_health.py` melaporkan file *Missing* atau symlink patah | Symlink rusak pasca-copy dari Windows/WSL atau folder `Output/Weather_S2S/` belum disalin utuh | Jalankan ulang **Subbab 3.3** (perbaikan symlink) dan verifikasi kelengkapan `$CIS_ROOT/Output/Weather_S2S/` pada **Subbab 3.5** |
| Cron berjalan 7 jam terlalu cepat/lambat | Node HPC menggunakan zona waktu `UTC`, bukan `WIB` (`Asia/Jakarta`) | Cek `date`; gunakan jadwal UTC (kurangi 7 jam sesuai **Subbab 8.1**) jika `TZ=Asia/Jakarta` diabaikan daemon cron |

---

## BAB 10 — Checklist Verifikasi Akhir (*Go-Live*) & Lembar Pengesahan Deployment

### 10.1 Daftar Periksa Verifikasi Akhir (*Go-Live Checklist*)
Lengkapi seluruh daftar periksa berikut sebelum menyatakan deployment ekosistem `CIS_Pekalongan` resmi beroperasi penuh di lingkungan produksi HPC:

| Tahap | Kriteria Verifikasi Kritis | Status | Tanggal & Paraf |
| :---: | :--- | :---: | :--- |
| **Tahap 1** | Seluruh 7 direktori subsistem & 9 subfolder `Output/` lengkap di `$CIS_ROOT` (termasuk kedalaman `S2S-PKLG/S2S_System/`), disk bebas ≥ 100 GB, **0 broken symlinks** (`pekalongan_climate_1km.nc`, 8 `S2S_Ops`, 816 `Predict/*/Model/*.pth`, 724 `Last_Version/Model/*.pth`, & 2 log AWQM terverifikasi via `fix_symlinks_p2.sh`), nol path `/mnt/c/` pada skrip aktif, direktori `logs/` & izin `.sh` siap. | `[  ] Lulus` | |
| **Tahap 2** | Environment Conda `climate_pekal` (Python 3.11) aktif dengan `eccodes`/`cfgrib` via `conda-forge`, PyTorch (CUDA `cu121`/CPU + `CUDA_VISIBLE_DEVICES=0` pada node MIG), `numpy 2.x`, `scikit-learn==1.6.1`, `xarray>=2025`, `zarr>=3.0` & `numcodecs`. | `[  ] Lulus` | |
| **Tahap 3** | Skrip verifikasi terpadu berakhir dengan `>>> SEMUA VERIFIKASI ENVIRONMENT & ARTEFAK MODEL LULUS! <<<` (*unpickle* `.pkl`/`.joblib` & buka `.zarr` sukses). | `[  ] Lulus` | |
| **Tahap 4** | Seluruh 8 berkas `.env` dan `~/.cdsapirc` (`chmod 600`) terisi valid, tampil `[OK]`, bebas *hardcoded secrets* di kode, dan terverifikasi terhubung ke ZCRA, Weather.com, ECMWF CDS, serta EarthDataHub. | `[  ] Lulus` | |
| **Tahap 5** | Seluruh 7 subsistem (`5.1` → `5.7`), 4 *health check* diagnostik, dan `test_awqm_s2s.py` lolos *smoke test* manual dengan *output* `*_latest.*` / `.csv` / `.zarr` terbarui. | `[  ] Lulus` | |
| **Tahap 6** | Master Crontab (dan `run_s2s_slurm.sh` bila memakai Slurm GPU) aktif, zona waktu WIB/UTC terverifikasi, serta log siklus otomatis pertama tercatat bersih tanpa error. | `[  ] Lulus` | |
| **Tahap 7** | Prosedur *retraining* berkala, *one-liner dashboard* monitoring, kontinjensi/*rollback*, dan tabel *troubleshooting* HPC telah diserahterimakan kepada operator. | `[  ] Lulus` | |

### 10.2 Lembar Pengesahan & Berita Acara Serah Terima Operasional (*Deployment Sign-Off*)

| Parameter Lingkungan Target HPC | Isian Aktual Saat Deployment |
| :--- | :--- |
| **Hostname / Klaster HPC** | `__________________________________________________` |
| **Path Absolut `$CIS_ROOT`** | `__________________________________________________` |
| **Path Absolut `$PYTHON_BIN`** | `__________________________________________________` |
| **Zona Waktu Node & Mode Cron** | `[  ] WIB (Asia/Jakarta)`   `[  ] UTC (Konversi −7 Jam)` |
| **Mode Eksekusi S2S-PKLG** | `[  ] GPU Langsung`   `[  ] GPU Slurm (sbatch)`   `[  ] CPU Mode` |
| **Tanggal & Jam Go-Live** | `__________________________________________________` |

| Peran | Nama Lengkap | Jabatan / Institusi | Tanggal | Tanda Tangan |
| :--- | :--- | :--- | :--- | :--- |
| **Pelaksana Deployment** | | Deployment / AI-ML Engineer | | |
| **Verifikator Infrastruktur** | | SysAdmin HPC / Server Linux | | |
| **Penerima Operasional** | | Operator Sistem CIS Pekalongan | | |
| **Menyetujui (*Go-Live*)** | | Koordinator Tim Riset CIS Pekalongan | | |
