# AWQM_MODEL_SELECTION (Forecast System)

Modul ini bertanggung jawab untuk mengevaluasi, membandingkan, dan mempromosikan model kandidat hasil pelatihan terbaru dari `AWQM_MODEL_TRAINING_AUTOMATIC/_3_MODEL_TRAIN/` ke folder operasional produksi `AWQM_FORECAST/FORECAST_MODEL/`.

## Kriteria Evaluasi Seleksi
- **Metrik Utama (Primary Metric)**: `test_R2` (koefisien determinasi tertinggi).
- **Metrik Sekunder (Secondary Metric)**: `test_RMSE` (Root Mean Squared Error terkecil jika $R^2$ seimbang).
- **Horizon Evaluasi**: Lead times $t+1$ s.d. $t+10$ hari.

## Penggunaan
```bash
# Menjalankan untuk semua stasiun dan variabel
python3 main.py

# Menjalankan untuk stasiun tertentu
python3 main.py --station AWQ1

# Menjalankan untuk variabel spesifik
python3 main.py --station AWQ1 --var "DO (mg/L)"
```
