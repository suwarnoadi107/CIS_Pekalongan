# S2S_D2M: Sub-Seasonal to Seasonal Dew Point Temperature Subsystem

Sistem pemodelan dan downscaling iklim Sub-Seasonal to Seasonal (S2S) untuk **Suhu Titik Embun 2 Meter (Dew Point Temperature - D2M)** di wilayah **Kabupaten Pekalongan, Jawa Tengah** pada resolusi spasial **1 km × 1 km (50 × 50 grid)**.

> [!TIP]
> **Production Deployment**: Untuk panduan lengkap deployment di server produksi, konfigurasi Cron Job, spesifikasi hardware, dan SOP pemeliharaan, baca [**DEPLOYMENT.md**](../../DEPLOYMENT.md).

---

## 🏛️ Arsitektur & Prinsip Ilmiah Sub-Sistem

Suhu titik embun ($T_d$ / `d2m_corr`) merupakan indikator kunci kadar kelembaban absolut atmosfer dan tingkat kondensasi. Sub-sistem ini memastikan integritas termodinamika atmosfer terpenuhi secara ketat:

1. **Konsistensi Termodinamika**:
   - $T_d \le T_{\text{avg}}$: Titik embun tidak boleh melampaui suhu udara rata-rata (depresi titik embun $T_{\text{avg}} - T_d \ge 0$).
   - Rentang Fisik Valid: $15.0^\circ\text{C} \le T_d \le 32.0^\circ\text{C}$ pada iklim tropis pesisir/pegunungan Jawa Tengah.

2. **Downscaling Deep Learning (SRDRN)**:
   - Jaringan Super-Resolution Deep Residual Network (16 Residual Blocks + Spatial & Channel Attention SEBlock).
   - Fusi Topografi SRTM 30m DEM dan sinyal kelembaban global GCM S2S (ECMWF, KMA, JMA).
   - Pelatihan otomatis 34 lead time harian via [`train_pipeline_d2m.py`](S2S_DL_Training/train_pipeline_d2m.py).

3. **Format Penyimpanan Operasional (Master Zarr Store)**:
   - Seluruh hasil inferensi operasional disimpan secara terpusat ke dalam Master Zarr Store:  
     `S2S_Operational/Output/D2M/d2m_operational.zarr`.
   - Mengadopsi **Opsi B (Rasionalisasi Statistik Ensemble Kontinu)**:
     - `mean`   : Rata-rata ensemble multi-model
     - `std`    : Standar deviasi ensemble (sebaran/ketidakpastian)
     - `min`    : Nilai minimum ensemble
     - `max`    : Nilai maksimum ensemble
     - `median` : Median ensemble
   - Penulisan bersifat idempoten dan meng-append dimensi waktu harian tanpa membuat file baru.

---

## 📁 Struktur Direktori

```text
S2S_D2M/
├── Met_ML_Training/                   # Pipeline Data Masukan & Reanalisis
│   ├── _0_Data_Retrieval/             # Pengambilan data AWS & reanalisis
│   ├── _DATASET_NEW/                  # Parquet & Zarr terproses
│   └── _DATASET_V0 -> ...             # Symlink dataset baseline referensi
│
├── S2S_DL_Training/                   # Deep Learning Super-Resolution (SRDRN)
│   ├── srdrn.py                       # Arsitektur Neural Network PyTorch
│   ├── data_preprocessing.py          # Stacking prediktor & normalisasi Z-score
│   ├── evaluation.py                  # Evaluasi metrik MAE, RMSE, CC, SSIM
│   ├── config.py                      # Konfigurasi hyperparameter & channel
│   ├── train_pipeline_d2m.py          # Runner otomatis multi-lead step (1-34)
│   └── main.py                        # Entry point training model
│
├── S2S_Best_Model_Selection/          # Seleksi & Benchmark Model Terbaik
│   ├── main.py                        # Pemilihan model terbaik antar-arsitektur
│   └── config.py                      # Konfigurasi seleksi
│
├── S2S_Ops -> ../../S2S_Operational/Predict/D2M # Symlink mesin inferensi operasional
├── MODEL/                             # Bobot model terlatih (*.pth) & mean/std
├── cache_cleaner.py                   # Pembersih cache memory & VRAM GPU
└── master_orchestrator.py             # Orkestrator training sekuensial
```

---

## 🚀 Panduan Eksekusi

### 1. Pelatihan Model Deep Learning SRDRN
Untuk melatih model seluruh GCM (KMA, JMA, ECMWF) dan lead time 1 s.d. 34:
```bash
python S2S_DL_Training/train_pipeline_d2m.py --gcms KMA JMA ECMWF
```

### 2. Seleksi Model Terbaik
```bash
python S2S_Best_Model_Selection/main.py
```

### 3. Eksekusi Inferensi Operasional
```bash
# Melalui orkestrator terpusat
python S2S_Operational/main_operational.py --vars d2m --date 2026-08-23

# Atau via modul prediktor mandiri
python S2S_Operational/Predict/ops_d2m.py
```

### 4. Visualisasi Hasil
```bash
python S2S_Operational/Predict/D2M/visualize.py
```
Peta visualisasi 2-panel (Mean Ensemble & Sebaran Spread) disimpan di `S2S_Operational/Predict/D2M/VIZ/`.
