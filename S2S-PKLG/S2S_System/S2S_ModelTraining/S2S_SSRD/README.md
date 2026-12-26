# S2S_SSRD: Sub-Seasonal to Seasonal Surface Solar Radiation Subsystem

Sistem pemodelan dan downscaling iklim Sub-Seasonal to Seasonal (S2S) untuk **Radiasi Surya Permukaan ke Bawah (Surface Solar Radiation Downwards - SSRD)** di wilayah **Kabupaten Pekalongan, Jawa Tengah** pada resolusi spasial **1 km × 1 km (50 × 50 grid)**.

> [!TIP]
> **Production Deployment**: Untuk panduan lengkap deployment di server produksi, konfigurasi Cron Job, spesifikasi hardware, dan SOP pemeliharaan, baca [**DEPLOYMENT.md**](../../DEPLOYMENT.md).

---

## 🏛️ Arsitektur & Prinsip Ilmiah Sub-Sistem

Radiasi surya permukaan ($SSRD$ / `srds_corr` dalam satuan $W/m^2$) mengatur fluks energi permukaan, evaporasi, dan pertumbuhan tanaman pangan. Sub-sistem ini menggabungkan model koreksi bias machine learning dan resolusi tinggi deep learning:

1. **Batasan Fisika Energi**:
   - $SSRD \ge 0.0\text{ W/m}^2$: Radiasi surya tidak boleh bernilai negatif (ditegakkan via ReLU / perpotongan batas bawah non-negatif).
   - Efek Topografi: Dipengaruhi secara kuat oleh elevasi SRTM 30m, kelerengan (slope), aspek lereng (aspect), dan dinamika penyinaran matahari harian (solar hillshade).

2. **Tahapan Pemodelan**:
   - **Machine Learning Koreksi Bias**: Stacking ensemble regressor (LightGBM, CatBoost, Random Forest, Gradient Boosting) di [`_2_SSRD_Correction_ML_Model`](Met_ML_Training/_2_SSRD_Correction_ML_Model).
   - **HRES Spatial Blending**: Interpolasi galat residual IDW Orde 3 dan continuous blending di [`_3_SSRD_HRES_PKLG`](Met_ML_Training/_3_SSRD_HRES_PKLG).
   - **Deep Learning Super-Resolution (SRDRN)**: Jaringan residual dalam 16 blok dengan fusi kanal radiasi GCM coarse (ECMWF, KMA, JMA) dan DEM resolusi tinggi.

3. **Format Penyimpanan Operasional (Master Zarr Store)**:
   - Seluruh hasil inferensi operasional disimpan ke dalam Master Zarr Store:  
     `S2S_Operational/Output/SSRD/ssrd_operational.zarr`.
   - Mengadopsi **Opsi B (Rasionalisasi Statistik Ensemble Kontinu)**:
     - `mean`   : Rata-rata ensemble multi-model ($W/m^2$)
     - `std`    : Ketidakpastian sebaran radiasi surya ($W/m^2$)
     - `min`    : Nilai radiasi minimum ensemble ($W/m^2$)
     - `max`    : Nilai radiasi maksimum ensemble ($W/m^2$)
     - `median` : Median ensemble ($W/m^2$)
   - File Zarr di-append secara harian pada dimensi waktu `time` secara idempoten.

---

## 📁 Struktur Direktori

```text
S2S_SSRD/
├── Met_ML_Training/                   # Pipeline Data Masukan & Reanalisis
│   ├── _0_Data_Retrieval/             # Pengambilan data AWS & reanalisis
│   ├── _2_SSRD_Correction_ML_Model/   # Koreksi bias ML Stacking Radiasi Surya
│   ├── _3_SSRD_HRES_PKLG/             # Blending spasial IDW Orde 3 Pekalongan
│   ├── _DATASET_NEW/                  # Parquet & Zarr terproses
│   └── _DATASET_V0 -> ...             # Symlink dataset baseline referensi
│
├── S2S_DL_Training/                   # Deep Learning Super-Resolution (SRDRN)
│   ├── srdrn.py                       # Arsitektur Neural Network PyTorch
│   ├── data_preprocessing.py          # Data loader & normalisasi
│   ├── evaluation.py                  # Evaluasi metrik MAE, RMSE, R2, CC
│   ├── config.py                      # Konfigurasi hyperparameter
│   ├── train_pipeline_ssrd.py         # Runner multi-lead step (1-34)
│   └── main.py                        # Entry point training model
│
├── S2S_Best_Model_Selection/          # Seleksi & Benchmark Model Terbaik
│   ├── main.py                        # Pemilihan model terbaik antar-arsitektur
│   └── config.py                      # Konfigurasi seleksi
│
├── S2S_Ops -> ../../S2S_Operational/Predict/SSRD # Symlink mesin inferensi operasional
├── MODEL/                             # Bobot model terlatih (*.pth) & mean/std
├── cache_cleaner.py                   # Pembersih cache memory & VRAM GPU
└── master_orchestrator.py             # Orkestrator training 10-tahap
```

---

## 🚀 Panduan Eksekusi

### 1. Pelatihan Model ML Koreksi Bias SSRD
```bash
python Met_ML_Training/_2_SSRD_Correction_ML_Model/main.py --compare
```

### 2. Eksekusi HRES Error Interpolation & Blending
```bash
python Met_ML_Training/_3_SSRD_HRES_PKLG/main.py
```

### 3. Pelatihan Model Deep Learning SRDRN
```bash
python S2S_DL_Training/train_pipeline_ssrd.py --gcms KMA JMA ECMWF
```

### 4. Eksekusi Inferensi Operasional
```bash
# Melalui orkestrator terpusat
python S2S_Operational/main_operational.py --vars ssrd --date 2026-08-23

# Atau via modul prediktor mandiri
python S2S_Operational/Predict/ops_ssrd.py
```

### 5. Visualisasi Hasil
```bash
python S2S_Operational/Predict/SSRD/visualize.py
```
Peta visualisasi 2-panel disimpan di `S2S_Operational/Predict/SSRD/VIZ/`.
