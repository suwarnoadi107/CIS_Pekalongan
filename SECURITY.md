# Kebijakan Keamanan & Tata Kelola Kredensial — CIS_Pekalongan

Dokumen ini menjelaskan standar keamanan kredensial dan pencegahan kebocoran rahasia (*secret leak prevention*) untuk repositori **`CIS_Pekalongan`**.

---

## 1. Prinsip Dasar

1. **Zero Hardcoded Secrets**: Seluruh skrip Python, Shell, Cron, dan dokumentasi **tidak boleh** mengandung email akun operasional, password, API key, personal access token, maupun path remote pribadi secara *hardcoded*.
2. **Konfigurasi Berbasis `.env`**: Semua kredensial dibaca secara dinamis melalui berkas `.env` lokal yang dikecualikan secara ketat oleh `.gitignore`.
3. **Template Publik Terpisah**: Hanya berkas template `.env.example` dan `.cdsapirc.example` (berisi *placeholder*) yang disimpan di Git.
4. **Izin Akses Ketat**: Pada server Linux/HPC, seluruh berkas kredensial wajib memiliki permission `chmod 600`.

---

## 2. Daftar Layanan & Variabel Lingkungan

| Layanan Eksternal | Variabel Lingkungan | Lokasi Konfigurasi | Portal Rotasi / Reset |
| :--- | :--- | :--- | :--- |
| **Portal ZCRA / SINAUBUMI** | `ZCRA_URL`, `ZCRA_EMAIL`, `DEFAULT_URL`, `DEFAULT_EMAIL` | `.env`, `OBS_REALTIME/.env`, `AWQM_SYSTEM/AWQM_NOWCAST/.env`, `AWQM_{SYSTEM,FORECAST_SYSTEM}/AWQM_MODEL_TRAINING_AUTOMATIC/.env` | `https://zcra.cwssibu.org/data` |
| **Copernicus Marine (CMEMS)** | `MARINE_EMAIL`, `MARINE_KEY` | `.env`, `AWQM_{SYSTEM,FORECAST_SYSTEM}/AWQM_MODEL_TRAINING_AUTOMATIC/.env` | `https://data.marine.copernicus.eu/` |
| **ECMWF CDS API** | `CDS_API_URL`, `CDS_API_EMAIL`, `CDS_API_KEY` | `.env`, `S2S-PKLG/S2S_System/.env`, dan `~/.cdsapirc` | `https://ecds.ecmwf.int/profile` |
| **DestinE EarthDataHub (EDH)** | `EDH_BASE_URL`, `API_DATAHUB` | `.env`, `S2S-PKLG/S2S_System/.env`, `S2S-PKLG/ERA5-ZARR/.env` | `https://earthdatahub.destine.eu/` |
| **Weather Underground API** | `WUNDERGROUND_BASE_URL`, `WUNDERGROUND_API_KEY`, `WUNDERGROUND_API_KEYS`, `WUNDERGROUND_FORECAST_API_KEY` | `.env`, `forecast_wundermap/.env`, `S2S-PKLG/S2S_System/.env` | `https://www.wunderground.com/member/api-keys` |
| **External Artifact Storage (`rclone`)** | `ARTIFACT_REMOTE`, `S2S_GDRIVE_REMOTE` | `.env` & `~/.config/rclone/rclone.conf` (di luar repo) | Konfigurasi `rclone config` lokal |

---

## 3. Setup Kredensial Aman Setelah `git clone`

Jalankan skrip bootstrap untuk menyalin semua template `.env.example` menjadi `.env` (dengan permission `600`):

```bash
bash scripts/setup_env.sh
```

Kemudian isi nilai kredensial asli pada `.env` di root (dan/atau masing-masing subsistem), serta buat `~/.cdsapirc`:

```bash
cat << 'EOF' > ~/.cdsapirc
url: https://ecds.ecmwf.int/api
key: <api_key_cds_anda>
EOF
chmod 600 ~/.cdsapirc
```

---

## 4. Audit Keamanan Sebelum `git push`

Sebelum melakukan `git commit` atau `git push`, selalu jalankan skrip audit keamanan bawaan untuk memverifikasi tidak ada `.env` yang ikut ter-track, tidak ada token/password yang bocor, dan tidak ada file dataset/model raksasa (> 50 MB) yang tidak sengaja di-stage:

```bash
python3 scripts/audit_repo_security.py
```

### Opsional: Aktifkan Git `pre-commit` Hook Otomatis

```bash
cat << 'EOF' > .git/hooks/pre-commit
#!/usr/bin/env bash
set -e
python3 scripts/audit_repo_security.py --staged-only
EOF
chmod +x .git/hooks/pre-commit
```

---

## 5. Tindakan Darurat Jika Kredensial Pernah Ter-Push

Jika suatu saat kredensial tidak sengaja masuk ke histori Git:
1. **Segera rotasi/cabut** kredensial terkait di portal penyedia layanan (ECMWF CDS, Copernicus Marine, DestinE EDH, Weather Underground, ZCRA).
2. Bersihkan histori Git menggunakan `git filter-repo` atau BFG Repo-Cleaner sebelum *force-push*.
3. Jalankan ulang `python3 scripts/audit_repo_security.py` untuk verifikasi akhir.
