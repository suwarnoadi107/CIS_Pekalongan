# S2S Data Training Repository

Direktori ini merupakan repositori data terpusat yang menjadi fondasi pelatihan model machine learning dan deep learning pada sistem **S2S Pekalongan (Seamless Subseasonal-to-Seasonal Prediction)**. Repositori ini menyimpan data observasi, reanalisis, topografi statis, serta data historis prakiraan model GCM (ECMWF, KMA, JMA) dan data kebenaran dasar (*ground truth*) resolusi tinggi 1 km.

---

## 📁 Struktur Direktori

```text
S2S_DataTraining/
├── Dataset_V0/              # Dataset awal & ekstraksi tabular awal
├── GCM_S2S/                 # Data historis ensemble GCM S2S (ECMWF, KMA, JMA)
│   ├── RAW/                 # Data mentah GCM S2S (format NetCDF/GRIB)
│   ├── PROCESSED/           # Data GCM S2S terstandardisasi (Zarr)
│   └── gcms2s_progress.json # Metadata progres pemrosesan GCM
├── Ground_Truth/            # Target observasi & reanalisis beresolusi tinggi 1 km
│   ├── pekalongan_climate_1km.nc  # Master NetCDF 1 km (813-823 tanggal, 13 variabel)
│   ├── blend.parquet              # Tabular gabungan (2,057,500 baris x 2,500 titik spasial)
│   └── pklg_corrected_features/   # Fitur observasi terkoreksi bias
├── ML_Tabular/              # Penyimpanan tabular fitur untuk model machine learning
├── Observations/            # Data pengamatan stasiun cuaca permukaan
│   └── AWS/                 # Stasiun Cuaca Otomatis (AWS BMKG Pekalongan & sekitarnya)
├── Reanalysis/              # Data reanalisis global & satelit beresolusi tinggi
│   ├── ERA5/                # ECMWF ERA5 Land reanalysis (suhu, angin, radiasi, dsb.)
│   ├── CHIRPS/              # Curah hujan satelit inframerah CHIRPS
│   ├── MSWEP/               # Multi-Source Weighted-Ensemble Precipitation
│   └── MSWX/                # Multi-Source Weather dataset
└── Topography/              # Data elevasi & parameter spasial statis
    ├── DEM_SRTM_30m_Jawa_Bali.tif # Digital Elevation Model SRTM 30 m
    ├── Garis Pantai 50K (Garis)*  # Shapefile garis pantai Jawa Tengah
    ├── _DATA_TOPO.parquet         # Fitur topografi per titik grid 1 km (836 KB)
    └── _PKLG_LONLAT.csv           # Koordinat centroid grid 1 km Pekalongan (2,500 titik)
```

---

## 🎯 Detail Komponen Data

### 1. `Ground_Truth/` (Target Kalibrasi & Validasi)
- **`pekalongan_climate_1km.nc`**:
  - Grid spasial: Resolusi 1 km (0.01°) mencakup wilayah Pekalongan (Kabupaten & Kota Pekalongan: 109.48°E - 109.78°E, 6.85°S - 7.25°S, total 2,500 titik grid).
  - Dimensi waktu: 813 s.d. 823 tanggal (2023-07-01 s.d. 2025-09-30).
  - Variabel meteorologi: Curah hujan (`tp`), suhu rata-rata (`t2m`), suhu maksimum (`mx2t`), suhu minimum (`mn2t`), titik embun (`d2m`), radiasi surya (`ssrd`), kecepatan angin komponen u/v & magnitudo (`wind`), dan kelembapan relatif (`rh`).
- **`blend.parquet`**:
  - Matriks tabular selaras waktu dan ruang antara fitur topografi, observasi stasiun AWS, dan reanalisis untuk proses pelatihan CatBoost / LightGBM pada tahap bias correction.

### 2. `GCM_S2S/` (Data Historis Prakiraan Ensemble)
- Menyimpan run historis dari 3 pusat iklim dunia terkemuka:
  - **ECMWF**: 51 ensemble members, time steps harian 1-46 hari.
  - **KMA**: Ensemble member harian hingga horizon sub-musiman.
  - **JMA**: Ensemble member harian hingga horizon sub-musiman.
- Format `PROCESSED/` disimpan dalam format **Zarr** terindeks waktu dan lead-time, memfasilitasi streaming data batch cepat ke DataLoader PyTorch.

### 3. `Topography/` (Fitur Statis Spasial)
- **`_DATA_TOPO.parquet`**: Memuat parameter elevasi, kemiringan lereng (*slope*), orientasi lereng (*aspect*), jarak ke garis pantai (*distance to coast*), dan kekasaran permukaan (*roughness*) untuk 2,500 titik grid Pekalongan. Fitur ini diinjeksikan ke dalam model downscaling DL dan ML sebagai kovariat spasial permanen.

---

## 🔗 Hubungan dengan Pipeline Pelatihan & Operasional

1. **Pelatihan Model (`S2S_ModelTraining/`)**:
   - Model DL (Autoencoder / CNN / UNet) membaca data prediktor dari `GCM_S2S/PROCESSED/` dan target resolusi tinggi dari `Ground_Truth/pekalongan_climate_1km.nc`.
   - Model ML kalibrasi lokal (CatBoost) dilatih menggunakan `Ground_Truth/blend.parquet` dan `Topography/_DATA_TOPO.parquet`.

2. **Operasional Harian (`S2S_Operational/`)**:
   - Pada fase operasional harian, data prediksi cuaca baru ditarik langsung ke `S2S_Operational/Pulling/RAW/` dan `S2S_Operational/Pulling/PROCESSED/`, sehingga repositori `S2S_DataTraining` berfungsi sebagai data dasar historis (*immutable gold master*).
   - `S2S_Operational/Predict/Shared/Dataset/_DATA_TOPO.parquet` merupakan salinan identik dari `Topography/_DATA_TOPO.parquet` untuk memastikan independensi runtime operasional.
