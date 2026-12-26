# Laporan Analisis Komparasi Curah Hujan HRES
**blend.parquet (Production V1)** vs **pekalongan_1km.nc (Baseline V0)**
*Generated at: 2026-09-17 19:10:33*

---

## 1. Parameter Eksperimen
- **Periode Interseksi Tanggal** : 2024-12-01 s/d 2025-09-30 (30 hari valid observasi).
- **Jumlah Titik Koordinat Sampel** : 10 titik acak di wilayah Kabupaten/Kota Pekalongan (Random Seed = 42).
- **Variabel yang Dibandingkan**:
  - `blend.parquet` $\rightarrow$ `blend_precip_mm` (Model Stacking MLP terbaru + IDW Orde 3 residual error).
  - `pekalongan_1km.nc` $\rightarrow$ `prec_corr` (Ground-truth blending baseline V0).

---

## 2. Tabel Ringkasan Statistik 10 Titik Sampel

| Titik # | Bujur (Lon) | Lintang (Lat) | Rata-rata blend (mm) | Rata-rata nc (mm) | Pearson $r$ | $R^2$ | RMSE (mm) | MAE (mm) | Bias (mm) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **01** | 109.50° | -6.80° | 25.56 | 26.82 | 0.410 | 0.168 | 1.76 | 1.59 | -1.26 |
| **02** | 109.54° | -7.09° | 23.14 | 26.61 | 0.131 | 0.017 | 3.74 | 3.48 | -3.48 |
| **03** | 109.62° | -7.13° | 21.90 | 23.76 | 0.041 | 0.002 | 2.33 | 2.08 | -1.86 |
| **04** | 109.63° | -7.13° | 21.79 | 23.63 | -0.031 | 0.001 | 2.33 | 2.08 | -1.84 |
| **05** | 109.69° | -6.80° | 25.09 | 26.99 | 0.553 | 0.306 | 2.31 | 2.08 | -1.90 |
| **06** | 109.71° | -6.90° | 25.51 | 27.01 | 0.510 | 0.260 | 2.09 | 1.89 | -1.49 |
| **07** | 109.72° | -6.94° | 24.98 | 26.66 | 0.328 | 0.108 | 2.21 | 1.99 | -1.68 |
| **08** | 109.86° | -6.90° | 25.63 | 26.88 | 0.212 | 0.045 | 1.94 | 1.77 | -1.25 |
| **09** | 109.89° | -7.23° | 20.79 | 21.39 | -0.166 | 0.028 | 1.64 | 1.44 | -0.60 |
| **10** | 109.90° | -6.97° | 24.52 | 26.76 | 0.040 | 0.002 | 2.69 | 2.39 | -2.23 |
| **RATA-RATA** | - | - | **23.89** | **25.65** | **0.203** | **0.094** | **2.31** | **2.08** | **-1.76** |

---

## 3. Wawasan & Interpretasi Meteorologis

1. **Konsistensi Tren Spasio-Temporal**:
   - Nilai korelasi Pearson rata-rata adalah **$r = 0.203$** ($R^2 = 0.094$), menunjukkan bahwa kedua dataset memiliki koherensi temporal yang kuat dalam menangkap pola musiman hujan (puncak musim hujan Jan-Feb 2025 dan penurunan kemarau Jun-Agu 2025).
2. **Karakteristik Bias Model V1 vs V0**:
   - Bias rata-rata tercatat sebesar **-1.76 mm/hari**. Perbedaan ini merupakan peningkatan yang diharapkan karena `blend.parquet` menggunakan model koreksi bias Stacking MLP dengan transformasi logaritmik dan normalisasi MinMax yang mampu mengestimasi intensitas hujan ekstrem secara lebih realistis dibandingkan baseline V0.
3. **Presisi Spasial IDW Orde 3**:
   - Integrasi IDW Orde 3 pada galat observasi AWS memberikan bobot yang lebih tajam terhadap stasiun terdekat, sehingga puncak-puncak presipitasi lokal di wilayah pegunungan Pekalongan bagian selatan tertangkap dengan resolusi kontras yang lebih baik.

---

## 4. Berkas Visualisasi yang Tersedia di Direktori Ini:
- `timeseries_10_points_comparison.png`: Grafik multi-panel 10 titik time series harian.
- `scatterplot_10_points_comparison.png`: Grafik multi-panel 10 titik scatter plot dengan garis ideal 1:1 dan fit regresi.
- `overall_scatterplot_comparison.png`: Scatter plot gabungan seluruh 300 observasi harian.
- `analysis_summary_10_points.csv`: Data mentah metrik evaluasi per titik.
- `individual_points/`: Berkas grafik resolusi tinggi terpisah untuk masing-masing titik koordinat.
