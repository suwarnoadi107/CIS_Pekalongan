# S2S_RH: Sub-Seasonal to Seasonal Relative Humidity Subsystem

Sistem pemodelan dan penentuan kelembaban relatif iklim Sub-Seasonal to Seasonal (S2S) untuk **Kelembaban Relatif Udara (Relative Humidity - RH)** di wilayah **Kabupaten Pekalongan, Jawa Tengah** pada resolusi spasial **1 km × 1 km (50 × 50 grid)**.

> [!TIP]
> **Production Deployment**: Untuk panduan lengkap deployment di server produksi, konfigurasi Cron Job, spesifikasi hardware, dan SOP pemeliharaan, baca [**DEPLOYMENT.md**](../../DEPLOYMENT.md).

---

## 🏛️ Arsitektur & Prinsip Ilmiah Sub-Sistem

Kelembaban relatif ($RH$ / `rh_corr` dalam satuan $\%$) mengukur kejenuhan uap air di udara. Sub-sistem ini menggabungkan pemodelan machine learning tabular untuk dataset historis dengan kalkulasi termodinamika murni pada tahap operasional *real-time*:

1. **Konsistensi Termodinamika & Fisika Atmosfer**:
   - Rentang Fisik Valid: $0.0\% \le RH \le 100.0\%$.
   - Pada operasional harian *real-time*, $RH$ diturunkan secara **termodinamika murni** dari luaran Master Zarr Suhu Rata-rata (`tavg_operational.zarr`) dan Suhu Titik Embun (`d2m_operational.zarr`) menggunakan formulasi **August-Roche-Magnus**:
     $$e_s(T_{\text{avg}}) = 6.112 \exp\left(\frac{17.67 \cdot T_{\text{avg}}}{T_{\text{avg}} + 243.5}\right)$$
     $$e(T_d) = 6.112 \exp\left(\frac{17.67 \cdot T_d}{T_d + 243.5}\right)$$
     $$RH = \text{clip}\left(\frac{e(T_d)}{e_s(T_{\text{avg}})} \times 100, 0, 100\right)$$
   - Dengan pendekatan ini, anomali fisika seperti kelembaban melampaui 100% atau depresi titik embun negatif tereliminasi secara matematis.

2. **Machine Learning Koreksi Bias (Fase Training/Historis)**:
   - Terletak di [`Met_ML_Training/_1_RH_Correction_ML_Model`](Met_ML_Training/_1_RH_Correction_ML_Model).
   - Stacking Ensemble Regressor melatih data reanalisis MSWX terhadap observasi ground-truth AWS BMKG.

3. **Format Penyimpanan Operasional (Master Zarr Store)**:
   - Disimpan ke dalam Master Zarr Store terpusat:  
     `S2S_Operational/Output/RH/rh_operational.zarr`.
   - Mengadopsi **Opsi B (Rasionalisasi Statistik Ensemble Kontinu)**:
     - `mean`   : Rata-rata kelembaban relatif (%)
     - `std`    : Variabilitas sebaran kelembaban (%)
     - `min`    : Nilai minimum kelembaban (%)
     - `max`    : Nilai maksimum kelembaban (%)
     - `median` : Median ensemble (%)
   - File Zarr di-append secara idempoten tiap tanggal operasional tanpa membuat berkas terpisah.

---

## 📁 Struktur Direktori

```text
S2S_RH/
├── Met_ML_Training/                   # Pipeline Data Masukan & Reanalisis
│   ├── _0_Data_Retrieval/             # Pengambilan data AWS & reanalisis
│   ├── _1_RH_Correction_ML_Model/     # Model Stacking Koreksi Bias RH historis
│   ├── _DATASET_NEW/                  # Parquet & Zarr terproses
│   └── _DATASET_V0 -> ...             # Symlink dataset baseline referensi
│
├── S2S_DL_Training/                   # Deep Learning Subsystem
│   ├── srdrn.py                       # Arsitektur SRDRN
│   ├── data_preprocessing.py          # Data loader
│   ├── evaluation.py                  # Evaluasi metrik
│   └── config.py                      # Konfigurasi hyperparameter
│
├── S2S_Ops -> ../../S2S_Operational/Predict/RH # Symlink mesin generator operasional
├── MODEL/                             # Bobot model terlatih (*.pth) & mean/std
├── cache_cleaner.py                   # Pembersih cache memory & VRAM GPU
└── master_orchestrator.py             # Orkestrator training sekuensial
```

---

## 🚀 Panduan Eksekusi

### 1. Pelatihan Model ML Koreksi Bias RH (Historis)
```bash
python Met_ML_Training/_1_RH_Correction_ML_Model/main.py --compare
```

### 2. Eksekusi Generator Termodinamika RH Operasional
```bash
# Melalui orkestrator operasional utama
python S2S_Operational/main_operational.py --vars rh --date 2026-08-23

# Atau via modul generator mandiri
python S2S_Operational/Predict/ops_rh.py
```

### 3. Visualisasi Hasil
```bash
python S2S_Operational/Predict/RH/visualize.py
```
Peta visualisasi 2-panel disimpan di `S2S_Operational/Predict/RH/VIZ/`.
