# CIS_Pekalongan — Climate & Water Quality Information System

[![Dataset DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25646793.svg)](https://doi.org/10.5281/zenodo.25646793)

Ekosistem operasional terpadu untuk pemantauan cuaca, prediksi kualitas air (*Nowcast 24 Jam*, *Forecast 10 Hari*, dan *Outlook S2S 1–34 Hari*), *downscaling* iklim spasial 1 km × 1 km, indeks iklim global (*ENSO* & *MJO*), harga pangan pasar, serta sistem peringatan dini (*Early Warning System* / EWS) multi-sektor di **Kawasan Pesisir, Muara, Pertambakan, Pertanian, dan DAS Pekalongan, Jawa Tengah** *(kolaborasi IPB University & Prosper Global Indonesia)*.

> **Status Repositori GitHub:** Versi ini adalah repositori **source code, konfigurasi, & dokumentasi** yang telah diaudit bebas dari kredensial/rahasia (`.env` dikecualikan) dan memisahkan **dataset besar serta bobot model terlatih (~150+ GB)** ke penyimpanan eksternal.

---

## 1. Subsistem Utama

| No | Subsistem | Fungsi Operasional | Horizon / Resolusi |
| :-: | :--- | :--- | :--- |
| 1 | [`OBS_REALTIME`](OBS_REALTIME/) | Akuisisi observasi sensor `AWS1`–`AWS4` & `AWQ1`–`AWQ3` dari portal ZCRA | 5 menit (jendela 24 jam) |
| 2 | [`forecast_wundermap`](forecast_wundermap/) | Pengambilan prakiraan cuaca eksogen DAS Pekalongan (`IPEKAL5`–`IPEKAL8`) | 360 jam & 10 hari |
| 3 | [`AWQM_SYSTEM`](AWQM_SYSTEM/) | Nowcasting kualitas air per jam + 9 skenario EWS taktis | 24 jam per jam |
| 4 | [`AWQM_FORECAST_SYSTEM`](AWQM_FORECAST_SYSTEM/) | Forecasting kualitas air harian + EWS strategis & kalkulator logistik | 10 hari harian |
| 5 | [`S2S-PKLG`](S2S-PKLG/) | Pulling GCM (ECMWF/JMA/KMA) & downscaling SRDRN 8 variabel iklim 1 km × 1 km | 1–34 hari (Zarr v2 & CSV) |
| 6 | [`AWQM_S2S_SYSTEM`](AWQM_S2S_SYSTEM/) | Outlook kualitas air sub-seasonal (Mingguan `W1`–`W5` & Dasarian `D1`–`D3`) + EWS probabilistik | 1–34 hari |
| 7 | [`harga_pangan`](harga_pangan/) | Scraper harga komoditas pangan pasar Kota & Kabupaten Pekalongan | Harian |
| 8 | [`ENSO`](ENSO/) | Akuisisi & generasi CSV ENSO Real-Time (NOAA CPC RONI + Long Paddock SOI) & Forecast 9 musim | Harian / Musiman |
| 9 | [`MJO`](MJO/) | Akuisisi & generasi CSV/grafik MJO Real-Time (RMM1/RMM2) & Forecast 15 hari | Harian |

---

## 2. Quickstart Deployment (Linux / HPC)

### Langkah 1 — Clone Repositori
```bash
git clone https://github.com/suwarnoadi107/CIS_Pekalongan.git
cd CIS_Pekalongan
```

### Langkah 2 — Buat Conda Environment & Instal Dependensi
```bash
conda create -n climate_pekal python=3.11 -y
conda activate climate_pekal

# 1. C-libraries iklim & geospasial via conda-forge
conda install -y -c conda-forge eccodes python-eccodes cfgrib \
    netcdf4 h5netcdf libnetcdf hdf5 gdal rasterio geopandas \
    pyogrio shapely pyproj cartopy

# 2. PyTorch sesuai versi CUDA server (atau CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Seluruh dependensi Python CIS_Pekalongan
pip install -r requirements.txt
```

### Langkah 3 — Konfigurasi Kredensial (Aman via `.env`)
Jangan pernah menulis kredensial ke dalam kode. Buat berkas `.env` lokal dari template yang tersedia:

```bash
bash scripts/setup_env.sh
```

Kemudian isi kredensial aktif pada `.env` (ZCRA, Copernicus Marine, ECMWF CDS, DestinE EarthDataHub, Weather Underground, serta `ARTIFACT_REMOTE`) dan buat `~/.cdsapirc` dengan izin `chmod 600`. Detail lengkap tersedia di [**SECURITY.md**](SECURITY.md).

### Langkah 4 — Unduh Dataset & Bobot Model Eksternal
Karena dataset pelatihan dan bobot model berukuran besar (~150+ GB termasuk cache sementara, melebihi batas Git), artefak biner didistribusikan secara terpisah:

- **Tier 1 — Bobot Model Operasional (~3–4 GB, untuk inferensi harian):** via GitHub Releases (`v1.0-models`) atau `rclone`:
  ```bash
  # Opsi A: Unduh dari GitHub Releases (jika sudah dipublikasikan)
  gh release download v1.0-models -D /tmp/cis_models
  for f in /tmp/cis_models/*.tar.gz; do tar -xzf "$f" -C .; done
  rm -rf /tmp/cis_models

  # Opsi B: Sinkronisasi via rclone (Google Drive / S3 / NAS)
  bash scripts/sync_artifacts.sh pull --tier operational
  ```

- **Tier 2 — Dataset Pelatihan / Retraining (6,9 GB, Zenodo DOI [`10.5281/zenodo.25646793`](https://doi.org/10.5281/zenodo.25646793)):**
  ```bash
  pip install zenodo-get
  zenodo_get 10.5281/zenodo.25646793 -o /tmp/cis_tier2
  (cd /tmp/cis_tier2 && sha256sum -c SHA256SUMS.txt)
  for f in /tmp/cis_tier2/*.tar.gz; do tar -xzf "$f" -C .; done
  rm -rf /tmp/cis_tier2
  ```

- **Perbaiki symlink relatif & verifikasi kelengkapan lokal:**
  ```bash
  bash fix_symlinks_p2.sh
  python3 scripts/check_artifacts.py --tier operational   # atau --tier full
  ```

Baca panduan lengkap arsitektur penyimpanan eksternal di [**DATA_AND_MODELS.md**](DATA_AND_MODELS.md) dan daftar lengkap artefak di [**artifacts_manifest.json**](artifacts_manifest.json).

### Langkah 5 — Verifikasi Lingkungan & Aktivasi Jadwal
```bash
# Verifikasi versi paket, GPU/CUDA, unpickle model, dan Zarr
bash verify_stage3_hpc.txt

# Sesuaikan path di crontab_hpc2_cis_pekalongan.cron lalu pasang jadwal produksi
bash install_crontab_hpc2.sh
```

---

## 3. Keamanan & Audit Sebelum `git push`

Sebelum melakukan `commit` / `push` perubahan baru ke GitHub, jalankan skrip audit bawaan untuk memastikan tidak ada `.env`, token, *nested `.git`*, *broken symlink*, maupun berkas dataset/model berukuran besar yang ikut ter-stage:

```bash
python3 scripts/audit_repo_security.py
```

---

## 4. Dokumentasi Teknis Lengkap

- [**DEPLOYMENT_MASTER_CIS_PEKALONGAN.md**](DEPLOYMENT_MASTER_CIS_PEKALONGAN.md) — SOP Deployment Produksi Terpadu HPC/Linux (Tahap 1 s.d. 7)
- [**DOKUMENTASI_TEKNIS_OUTPUT_CIS_PEKALONGAN.md**](DOKUMENTASI_TEKNIS_OUTPUT_CIS_PEKALONGAN.md) — Spesifikasi Schema & Kontrak Output seluruh subsistem
- [**DATA_AND_MODELS.md**](DATA_AND_MODELS.md) — Strategi Manajemen Dataset Besar & Bobot Model Eksternal
- [**SECURITY.md**](SECURITY.md) — Kebijakan Keamanan Kredensial & Rotasi API Key
- Dokumentasi Komprehensif per Subsistem:
  - [`AWQM_SYSTEM/README.md`](AWQM_SYSTEM/README.md)
  - [`AWQM_FORECAST_SYSTEM/README.md`](AWQM_FORECAST_SYSTEM/README.md)
  - [`AWQM_S2S_SYSTEM/DOKUMENTASI_KOMPREHENSIF_AWQM_S2S_SYSTEM.pdf`](AWQM_S2S_SYSTEM/DOKUMENTASI_KOMPREHENSIF_AWQM_S2S_SYSTEM.pdf)
  - [`S2S-PKLG/S2S_System/README.md`](S2S-PKLG/S2S_System/README.md)
  - [`ENSO/README.md`](ENSO/README.md) & [`MJO/README.md`](MJO/README.md)
