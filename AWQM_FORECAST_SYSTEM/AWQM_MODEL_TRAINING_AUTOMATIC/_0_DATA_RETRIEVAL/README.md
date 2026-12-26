# _0_DATA_RETRIEVAL: Automated Data Retrieval & Dataset Merging Pipeline

Modul ini bertanggung jawab untuk pengambilan (*retrieval*) data berkala dari sistem ZCRA (sensor stasiun observasi darat AWS & perairan AWQ) serta pengunduhan dan penyiapan data model kelautan global dari **Copernicus Marine Service (CMEMS)**. Seluruh data digabungkan ke dalam folder `_1_DATA_QC/DATASET` untuk tahapan pembersihan kualitas data harian.

---

## 📁 Struktur Direktori & Komponen

```text
_0_DATA_RETRIEVAL/
├── awqs_retrieval.py                  # Core client HTTP ZCRA & penanganan autentikasi CSRF
├── automate_retrieval.py              # Script otomatisasi penarikan data berkala observasi
├── automate_merge.py                  # Script penggabungan dataset V0 + batch ke _1_DATA_QC/DATASET
├── run_retrieval_and_merge.py         # Orchestrator runner integrasi observasi + kelautan
├── DATASET_V0/                        # Baseline dataset observasi & model laut Copernicus
│   ├── AWQ1.csv, AWQ2.csv, AWQ3.csv   # Data historis kualitas air perairan Pekalongan
│   ├── AWS1.csv, AWS2.csv             # Data historis cuaca stasiun pantai Pekalongan
│   ├── MARINE_AWQ1_AWQ2.csv           # Data model laut Copernicus untuk grid AWQ1 & AWQ2
│   └── MARINE_AWQ3.csv                # Data model laut Copernicus untuk grid AWQ3
└── _0_COPERNICUS_RETRIEVAL/           # Submodul ekstraksi data laut Copernicus CMEMS
    ├── config.py                      # Konfigurasi koordinat, dataset CMEMS, unit & kolom
    ├── automate_marine_model_retrieval.py # In-memory cloud streaming (Tanpa NetCDF di disk)
    └── ARCHIVE/                       # Salinan arsip berlabel tanggal (misal: 2025-09-04 s.d. 2026-04-23)
```

---

## 🌊 Integrasi Model Kelautan Copernicus Marine (`_0_COPERNICUS_RETRIEVAL`)

Modul ini mengunduh 4 produk dataset utama dari Copernicus Marine Service (CMEMS) secara langsung dari cloud store:
1. **Fisika Laut Harian (`cmems_mod_glo_phy_anfc_0.083deg_P1D-m`)**:
   - `sob` $\rightarrow$ `salinitas` (ppt)
   - `tob` $\rightarrow$ `sea_water_temp` (°C)
2. **Biogeokimia Bio Harian (`cmems_mod_glo_bgc-bio_anfc_0.25deg_P1D-m`)**:
   - `o2` $\rightarrow$ `do` (dikonversi dari $\text{mmol/m}^3$ ke $\text{mg/L}$ dengan pengali $0.0319988$)
3. **Biogeokimia Karbon Harian (`cmems_mod_glo_bgc-car_anfc_0.25deg_P1D-m`)**:
   - `ph` $\rightarrow$ `ph`
4. **Pasang Surut Jam-jaman (`cmems_mod_glo_phy_anfc_merged-sl_PT1H-i`)**:
   - `ocean_tide` $\rightarrow$ dikonversi dari meter ke centimeter, lalu diagregasi harian menjadi `tide_min`, `tide_avg`, `tide_max`.

### Skema 10 Kolom Standar Luaran:
```csv
time,lon,lat,salinitas,do,tide_min,tide_avg,tide_max,sea_water_temp,ph
```

### Karakteristik Utama:
- **Zero NetCDF Footprint**: Menggunakan `copernicusmarine.open_dataset()` via streaming Zarr/ARCO langsung ke memori RAM, sehingga **tidak pernah meninggalkan file biner `.nc` di penyimpanan lokal**.
- **Multi-Destination Synchronization**: Hasil file otomatis diperbarui di:
  1. `_0_DATA_RETRIEVAL/DATASET_V0/`
  2. `_1_DATA_QC/DATASET/`
  3. `_0_COPERNICUS_RETRIEVAL/ARCHIVE/` (arsip berstempel rentang tanggal)

---

## 🚀 Panduan Penggunaan Script

### 1. Eksekusi Pengambilan Data Observasi & Kelautan Terpadu
Untuk menjalankan retrieval observasi sekaligus menyinkronkan data laut Copernicus:
```bash
python3 run_retrieval_and_merge.py --with-marine
```

Untuk hanya menyinkronkan data laut Copernicus tanpa mengunduh data observasi ZCRA:
```bash
python3 run_retrieval_and_merge.py --marine-only
```

### 2. Eksekusi Mandiri Modul Copernicus Marine
Masuk ke subdirektori `_0_COPERNICUS_RETRIEVAL`:
```bash
cd _0_COPERNICUS_RETRIEVAL

# Mengunduh rentang tanggal default (2025-09-04 s.d. 2026-04-23)
python3 automate_marine_model_retrieval.py

# Mengunduh rentang tanggal kustom
python3 automate_marine_model_retrieval.py --start-date 2026-01-01 --end-date 2026-04-30
```

### 3. Penggabungan Dataset Otomatis (`automate_merge.py`)
Mendeteksi folder `DATASET_V0` dan seluruh folder `DATASET_*` yang ada di `_0_DATA_RETRIEVAL/`, menyelaraskan kolom, menghapus duplikasi waktu, dan menaruh dataset gabungan di `_1_DATA_QC/DATASET/`:
```bash
python3 automate_merge.py
```
