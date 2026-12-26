# AWQM_FORECAST (Operational Subsystem)

Folder operasional produksi untuk pelaksanaan peramalan kualitas air harian (horizon 10 hari ke depan, $t+1 \dots t+10$).

## Struktur Direktori
- `FORECAST_MODEL/`: Repositori model Machine Learning produksi hasil seleksi dari `AWQM_MODEL_SELECTION`.
- `CORRECTION_MODEL/`: Model koreksi bias aktif (Direct vs Error Approach) yang dideploy dari `AWQM_POSTPROCESSING`.
- `forecast_output/`: Penyimpanan berkas CSV hasil peramalan 10-hari (tersinkronisasi dengan root `FORECAST_OUTPUT/`).
- `forecast.py`: Engine proyeksi peramalan (`DoForecast`).
- `bias_correction.py`: Engine koreksi bias operasional (`HybridBiasCorrector`).
- `data_preparation.py`: Pemuatan observasi bersih dan Copernicus Marine.
- `data_preprocessing.py`: Feature engineering lag 1-10 dan variabel fisika.
- `main.py`: Skrip eksekusi operasional.

## Eksekusi Operasional
```bash
# Peramalan seluruh stasiun dan variabel
python3 main.py

# Peramalan stasiun tertentu
python3 main.py --station AWQ1

# Peramalan parameter tertentu
python3 main.py --station AWQ1 --var "DO (mg/L)"
```
