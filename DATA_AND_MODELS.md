# Manajemen Dataset Besar & Artefak Model — CIS_Pekalongan

Repositori GitHub ini sengaja **hanya menyimpan source code, skrip operasional, pipeline training, konfigurasi, template kredensial, dokumentasi teknis, dan metadata statis ringan (< 1 MB)**.

Seluruh **dataset iklim/observasi berukuran besar dan bobot model ML/Deep Learning (~150+ GB total)** **tidak diunggah ke GitHub** karena melebihi batas keras GitHub:
- Batas ukuran per berkas GitHub: **100 MB** (peringatan mulai **50 MB**)
- Batas rekomendasi repositori GitHub: **< 1 GB**
- Kuota gratis Git LFS hanya **1 GB storage / 1 GB bandwidth**, sehingga tidak cocok untuk dataset iklim & bobot SRDRN/GBDT puluhan–ratusan GB.

---

## 1. Klasifikasi Artefak Eksternal (3 Tier)

Seluruh berkas biner dan data eksternal dibagi ke dalam **3 tier** (tercatat lengkap di [`artifacts_manifest.json`](artifacts_manifest.json)):

### Tier 1 — `operational` (Wajib untuk Inferensi Harian Produksi, ~3–5 GB)
Diperlukan jika server hanya menjalankan operasional harian (Nowcast 24 jam, Forecast 10 hari, S2S Downscaling 1–34 hari, Outlook Kualitas Air S2S):

| Path Direktori | Isi | Estimasi Ukuran | Subsistem |
| :--- | :--- | :--- | :--- |
| `AWQM_SYSTEM/AWQM_NOWCAST/NOWCAST_MODEL/` | Model ML Nowcast 24 jam (`.pkl`) | ~1.67 GB | `AWQM_SYSTEM` |
| `AWQM_SYSTEM/AWQM_NOWCAST/CORRECTION_MODEL/` | Model koreksi bias Nowcast (`.pkl`) | ~126 MB | `AWQM_SYSTEM` |
| `AWQM_FORECAST_SYSTEM/AWQM_FORECAST/FORECAST_MODEL/` | 280 model ML Forecast 10 hari (`.pkl`) | ~350 MB | `AWQM_FORECAST_SYSTEM` |
| `AWQM_FORECAST_SYSTEM/AWQM_FORECAST/CORRECTION_MODEL/` | Model koreksi bias Forecast (`.pkl`) | ~50 MB | `AWQM_FORECAST_SYSTEM` |
| `AWQM_S2S_SYSTEM/models/response_models/` | Model kuantil respons kualitas air S2S (`.joblib`) | ~8 MB | `AWQM_S2S_SYSTEM` |
| `S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_*/MODEL/Model/` | Bobot SRDRN terlatih 8 variabel × 34 lead time (`.pth`) + scaler | ~1–2 GB | `S2S-PKLG` |
| `S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_*/MODEL/MeanStd/` | Parameter normalisasi `MeanStd` per variabel (`.csv`/`.parquet`) | ~50 MB | `S2S-PKLG` |
| `S2S-PKLG/S2S_System/S2S_DataTraining/Ground_Truth/pekalongan_climate_1km.nc` | Master grid referensi iklim 1 km Pekalongan | ~11–160 MB | `S2S-PKLG` |

> **Catatan:** Metadata statis ringan seperti `S2S_Operational/Predict/Shared/Dataset/_DATA_TOPO.parquet` (0.82 MB), `S2S_DataTraining/Topography/_PKLG_LONLAT.csv`, `AWQM_S2S_SYSTEM/models/calibrators/*.json`, dan `AWQM_S2S_SYSTEM/models/tidal_harmonics/*.json` **tetap disimpan di Git** agar struktur referensi selalu tersedia langsung.

### Tier 2 — `training` (Hanya Diperlukan Saat Retraining Berkala, ~5–15 GB)
Diperlukan hanya pada node HPC/GPU yang menjalankan siklus retraining 6-bulanan:

| Path Direktori | Isi | Estimasi Ukuran |
| :--- | :--- | :--- |
| `S2S-PKLG/S2S_System/S2S_DataTraining/Topography/` | `DEM_SRTM_30m_Jawa_Bali.tif` (~482 MB) & shapefile garis pantai | ~500 MB |
| `S2S-PKLG/S2S_System/S2S_DataTraining/Dataset_V0/` | Baseline `_DATASET_DL_V0` & arsip awal | ~1 GB |
| `S2S-PKLG/S2S_System/S2S_DataTraining/Ground_Truth/` | `pekalongan_climate_1km.nc`, `blend.parquet` | ~160 MB |
| `S2S-PKLG/S2S_System/S2S_DataTraining/GCM_S2S/` | Arsip historis GCM S2S (`RAW/` & `PROCESSED/` Zarr) | Multi-GB |
| `S2S-PKLG/S2S_System/S2S_DataTraining/Reanalysis/` | ERA5, MSWX, CHIRPS, MSWEP (`.nc`) | Multi-GB |
| `S2S-PKLG/S2S_System/S2S_DataTraining/Observations/` | Data observasi AWS historis | ~50 MB |
| `S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_*/Met_ML_Training/` | Dataset ML (`_DATASET_NEW/`) & model koreksi (`best_model_*/*.pkl`) | ~1–2 GB |
| `AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/` | `_0_DATA_RETRIEVAL/DATASET*`, `_1_DATA_QC/CLEAN_DATASET` | ~500 MB |
| `AWQM_FORECAST_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/` | `_0_DATA_RETRIEVAL/DATASET*`, `_1_DATA_QC/CLEAN_DATASET` | ~500 MB |

### Tier 3 — `regenerable` (JANGAN Diunggah ke Cloud maupun Git, ~132+ GB)
Artefak berikut bersifat **sementara / dapat dibangkitkan ulang secara otomatis** dan **tidak perlu** disimpan di GitHub maupun dibackup penuh ke Google Drive:

| Path Direktori | Alasan Pengecualian | Estimasi Ukuran |
| :--- | :--- | :--- |
| `S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_*/MODEL/DataLoader/*.pt` | Cache tensor batch PyTorch; dibangkitkan ulang saat training SRDRN | **~132+ GB** |
| `S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_*/MODEL/Visualization/` | Plot diagnostik training (ratusan PNG per variabel) | ~1 GB |
| `Output/` (`Output_/` & `1210utput/`) | Hasil inferensi operasional harian (Zarr, CSV, JSON) yang selalu diperbarui cron | Dinamis |
| `S2S-PKLG/S2S_System/S2S_Operational/Pulling/RAW/` & `PROCESSED/` | Unduhan GRIB2/NetCDF harian dari ECMWF CDS (dikelola housekeeping) | Dinamis |
| `DRIVE_UPLOAD_EVALUASI/` | Paket ekspor grafik/evaluasi untuk pelaporan | ~100+ MB |
| `*/CORRECTION_MODEL_ARCHIVE/` & `*/MODEL/Last_Version/` | Snapshot arsip model lama sebelum retraining | Ratusan MB |

---

## 2. Rekomendasi Penyimpanan Eksternal

Pilih salah satu backend penyimpanan eksternal berikut sesuai infrastruktur tim:

1. **Google Drive / Shared Drive Institusi via `rclone`** *(direkomendasikan — paling kompatibel dengan alur kerja eksisting)*
   - Cocok untuk penyimpanan 10–50 GB (Tier 1 + Tier 2), mendukung *resumable chunked transfer* dan filter `.rcloneignore`.
2. **Object Storage (S3 / MinIO / GCS / Cloudflare R2)** via `rclone` atau `aws s3 sync`
   - Paling ideal untuk server HPC produksi karena throughput tinggi dan mudah diotomatisasi dengan IAM key terpisah.
3. **Hugging Face Hub (Datasets / Models Repository — Private atau Public)**
   - Sangat cocok untuk mempublikasikan bobot model terlatih (`.pkl`, `.joblib`, `.pth`) dan dataset bersih secara terversi (*versioned*) secara gratis hingga puluhan GB.
4. **NFS / NAS / RAID Server HPC Internal**
   - Untuk deployment langsung pada klaster HPC yang sama, cukup lakukan `rsync` antar-direktori atau mount direktori data secara read-only.

---

## 3. Alur Sinkronisasi Menggunakan `scripts/sync_artifacts.sh`

### A. Mengunggah Artefak dari Mesin Asal ke Storage Eksternal (Sekali di Awal)
1. Konfigurasikan remote `rclone` di mesin Anda (`rclone config`, mis. nama remote `cis_storage`).
2. Setel `ARTIFACT_REMOTE` pada berkas `.env` di root (contoh: `ARTIFACT_REMOTE=cis_storage:CIS_Pekalongan_Artifacts`).
3. Jalankan simulasi terlebih dahulu (*dry-run*) dari folder produksi lengkap:
   ```bash
   bash scripts/sync_artifacts.sh push --tier operational --dry-run
   bash scripts/sync_artifacts.sh push --tier operational
   ```
   *(Gunakan `--tier full` jika ingin ikut menyinkronkan dataset retraining Tier 2; Tier 3 `DataLoader/*.pt` selalu dikecualikan otomatis.)*

### B. Mengunduh Artefak Setelah `git clone` di Server Baru / HPC
```bash
# 1. Clone repo ringan dari GitHub
git clone <URL_REPO_GITHUB_ANDA> CIS_Pekalongan
cd CIS_Pekalongan

# 2. Siapkan .env & isi ARTIFACT_REMOTE + kredensial API
bash scripts/setup_env.sh

# 3. Tarik bobot model operasional (Tier 1) & perbaiki symlink otomatis
bash scripts/sync_artifacts.sh pull --tier operational

# (Opsional) Jika node ini juga untuk retraining 6-bulanan:
bash scripts/sync_artifacts.sh pull --tier full

# 4. Perbaiki symlink relatif S2S (otomatis dipanggil oleh sync_artifacts.sh, bisa dijalankan manual)
bash fix_symlinks_p2.sh

# 5. Verifikasi kelengkapan artefak lokal
python3 scripts/check_artifacts.py --tier operational
```

---

## 4. Verifikasi Kelengkapan Artefak Lokal

Gunakan skrip diagnostik bawaan untuk mengecek artefak mana yang sudah tersedia dan mana yang masih perlu diunduh:

```bash
# Cek kesiapan operasional (Tier 1)
python3 scripts/check_artifacts.py --tier operational

# Cek kesiapan penuh termasuk retraining (Tier 1 + Tier 2)
python3 scripts/check_artifacts.py --tier full
```
