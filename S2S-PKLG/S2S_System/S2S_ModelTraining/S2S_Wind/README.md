# S2S_Wind: Sub-Seasonal to Seasonal Wind Speed & Vector Field Subsystem

Sistem pemodelan dan downscaling iklim Sub-Seasonal to Seasonal (S2S) untuk **Kecepatan Angin 10 Meter dan Medan Vektor (Wind Speed & Direction)** di wilayah **Kabupaten Pekalongan, Jawa Tengah** pada resolusi spasial **1 km × 1 km (50 × 50 grid)**.

> [!TIP]
> **Production Deployment**: Untuk panduan lengkap deployment di server produksi, konfigurasi Cron Job, spesifikasi hardware, dan SOP pemeliharaan, baca [**DEPLOYMENT.md**](../../DEPLOYMENT.md).

---

## 🏛️ Arsitektur & Prinsip Ilmiah Sub-Sistem

Metode rata-rata vektor tradisional ($u$ dan $v$ diprediksi terpisah) kerap menimbulkan atenuasi magnitudo yang parah akibat efek saling menghilangkan (*vector cancellation*) pada sistem sirkulasi angin darat-laut lokal. **S2S_Wind** mengimplementasikan metodologi **Native 3-Stage Magnitude Scaling**:

1. **Prediksi Skalar Magnitudo Kecepatan Angin ($WS_{\text{corr}} \ge 0$)**:
   - Model Stacking Regressor memprediksi langsung magnitudo skalar sejati dari pengamatan anemometer stasiun AWS:
     $$WS_{\text{ml}} = f_{\text{Stacking}}(u_{\text{ERA5}}, v_{\text{ERA5}}, WS_{\text{ERA5}}, \text{elev}, \text{relief}, \text{dist\_coast})$$

2. **Preservasi Vektor Satuan Arah Coarse**:
   - Vektor coarse global GCM digunakan murni untuk mengekstraksi orientasi tanpa bias magnitudo:
     $$\hat{e}_u = \frac{u}{\sqrt{u^2 + v^2} + \epsilon}, \quad \hat{e}_v = \frac{v}{\sqrt{u^2 + v^2} + \epsilon}$$

3. **Rekonstruksi Vektor & Arah Angin Resolusi Tinggi**:
   - Komponen zonal dan meridional direkonstruksi ulang dengan mengalikan vektor satuan dengan skalar kecepatan angin terprediksi:
     $$u_{10,\text{corr}} = WS_{\text{corr}} \cdot \hat{e}_u, \quad v_{10,\text{corr}} = WS_{\text{corr}} \cdot \hat{e}_v$$
     $$WD_{\text{corr}} = \left(\text{atan2}(-u_{10,\text{corr}}, -v_{10,\text{corr}}) \cdot \frac{180}{\pi} + 360\right) \pmod{360}$$

4. **Format Penyimpanan Operasional (Master Zarr Store)**:
   - Seluruh hasil inferensi disimpan ke dalam Master Zarr Store terpusat:  
     `S2S_Operational/Output/Wind/wind_operational.zarr`.
   - Mengadopsi **Opsi B (Rasionalisasi Statistik Ensemble Kontinu)**:
     - `mean`   : Rata-rata ensemble kecepatan angin ($m/s$)
     - `std`    : Standar deviasi ensemble ($m/s$)
     - `min`    : Kecepatan angin minimum ensemble ($m/s$)
     - `max`    : Kecepatan angin maksimum / hembusan ensemble ($m/s$)
     - `median` : Median ensemble ($m/s$)
   - File Zarr diperbarui secara idempoten tiap tanggal operasional tanpa membuat berkas terpisah.

---

## 📁 Struktur Direktori

```text
S2S_Wind/
├── Met_ML_Training/                   # Pipeline Ingesti Data & Reanalisis
│   ├── _0_Data_Retrieval/             # Pengambilan data AWS & reanalisis
│   ├── _2_Wind_Correction_ML_Model/   # Stacking ML Koreksi Magnitudo Kecepatan Angin
│   ├── _3_Wind_HRES_PKLG/             # Blending spasial IDW Orde 3 Medan Angin
│   ├── _DATASET_NEW/                  # Parquet & Zarr terproses
│   └── _DATASET_V0 -> ...             # Symlink dataset baseline referensi
│
├── S2S_DL_Training/                   # Deep Learning Super-Resolution (SRDRN)
│   ├── srdrn.py                       # Arsitektur Neural Network PyTorch
│   ├── data_preprocessing.py          # Data loader & normalisasi
│   ├── evaluation.py                  # Evaluasi metrik MAE, RMSE, Pearson CC
│   ├── config.py                      # Konfigurasi hyperparameter
│   ├── train_pipeline_wind.py         # Runner multi-lead step (1-34)
│   └── main.py                        # Entry point training model
│
├── S2S_Best_Model_Selection/          # Seleksi & Benchmark Model Terbaik
│   ├── main.py                        # Pemilihan model terbaik antar-arsitektur
│   └── config.py                      # Konfigurasi seleksi
│
├── S2S_Ops -> ../../S2S_Operational/Predict/Wind # Symlink mesin inferensi operasional
├── MODEL/                             # Bobot model terlatih (*.pth) & mean/std
├── cache_cleaner.py                   # Pembersih cache memory & VRAM GPU
└── master_orchestrator.py             # Orkestrator training sekuensial
```

---

## 🚀 Panduan Eksekusi

### 1. Pelatihan Model ML Koreksi Magnitudo Angin
```bash
python Met_ML_Training/_2_Wind_Correction_ML_Model/main.py --compare
```

### 2. Eksekusi HRES Error Interpolation & Blending
```bash
python Met_ML_Training/_3_Wind_HRES_PKLG/main.py
```

### 3. Pelatihan Model Deep Learning SRDRN
```bash
python S2S_DL_Training/train_pipeline_wind.py --gcms KMA JMA ECMWF
```

### 4. Eksekusi Inferensi Operasional
```bash
# Melalui orkestrator terpusat
python S2S_Operational/main_operational.py --vars wind --date 2026-08-23

# Atau via modul prediktor mandiri
python S2S_Operational/Predict/ops_wind.py
```

### 5. Visualisasi Hasil
```bash
python S2S_Operational/Predict/Wind/visualize.py
```
Peta visualisasi 2-panel (Mean & Sebaran Kecepatan Angin) disimpan di `S2S_Operational/Predict/Wind/VIZ/`.
