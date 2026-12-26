# Subsistem ENSO (NOAA CPC RONI & Long Paddock SOI)

Script operasional untuk mengambil dan men-generate **3 file CSV utama** data ENSO:
- **RONI Real-Time** (komponen lautan — NOAA CPC ERSSTv6)
- **SOI Real-Time** (komponen atmosfer — Queensland Government Long Paddock Troup SOI)
- **Prediksi & Probabilitas ENSO Terpadu** (9 musim ke depan — NOAA CPC RONI)

## Sumber Resmi

1. **RONI Real-Time ERSSTv6 (12 musim / 1 tahun terakhir)**  
   `https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni/`
2. **RONI Outlook (Prediksi Indeks 9 Musim, Persentil 5%–95%)**  
   `https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni/outlook/`
3. **ENSO Probabilities (La Niña / Neutral / El Niño %)**  
   `https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni/probabilities/`
4. **ENSO Strength Probabilities (9 Kategori Kekuatan, inkremen ±0.5°C)**  
   `https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni/strengths/`
5. **SOI Real-Time 30 Hari Terakhir (Troup SOI, 1887–1989 base)**  
   `https://www.longpaddock.qld.gov.au/soi/`  
   Feed data: `https://data.longpaddock.qld.gov.au/SeasonalClimateOutlook/SouthernOscillationIndex/30DaySOIValues/Last30daysSOIindexValues.ribs`

## Cara Menjalankan

```bash
python3 ENSO/generate_enso_roni.py
```

Opsi CLI:
- `--output-dir <path>` : Direktori output CSV (default: `../Output/ENSO`)
- `--latest-roni-window <n>` : Jumlah musim 3-bulanan terbaru di `enso_roni_realtime_latest.csv` (default: `12`)
- `--no-soi` : Lewati pengambilan SOI real-time dari Long Paddock
- `--timeout <detik>` : Timeout HTTP (default: `45`)
- `--retries <jumlah>` : Jumlah percobaan ulang HTTP (default: `3`)

> Tidak memerlukan dependensi di luar Python standard library (otomatis memakai `requests` jika tersedia, fallback ke `urllib.request`).

## Daftar Output CSV (`Output/ENSO/`)

| File | Isi | Kegunaan untuk Developer |
| :--- | :--- | :--- |
| `enso_roni_realtime_latest.csv` | 12 musim 3-bulanan RONI terbaru (`season_label`, `center_date`, `roni_c`, `official_episode`, `instant_phase`, `strength_category`, `is_preliminary_estimate`) | **Komponen Lautan:** baris terakhir untuk KPI status RONI terkini; seluruh 12 baris untuk garis tren 1 tahun menuju prediksi |
| `enso_soi_realtime.csv` | 30 hari terakhir SOI real-time (`date`, `tahiti_mslp_hpa`, `darwin_mslp_hpa`, `soi_daily_contribution`, `soi_30day_avg`, `soi_90day_avg`, `soi_30day_phase`, `soi_90day_phase`) | **Komponen Atmosfer (update harian):** baris terakhir untuk KPI SOI 30-hari & 90-hari (ambang ±7); seluruh 30 baris untuk grafik tren SOI harian |
| `enso_forecast_combined.csv` | 9 musim prediksi terpadu: persentil RONI (`roni_p05`–`roni_p95`), probabilitas fase (`prob_la_nina_pct`, `prob_neutral_pct`, `prob_el_nino_pct`, `dominant_phase`, `dominant_prob_pct`), dan probabilitas 9 kategori kekuatan (`str_*_pct`, `dominant_strength`) | **Prediksi & Probabilitas:** sumber tunggal untuk Fan Chart prediksi RONI, Bar Chart probabilitas fase, dan tooltip kekuatan ENSO |

## Rekomendasi Jadwal Crontab (WIB)

Long Paddock memperbarui SOI setiap hari sekitar pukul 19:00 AEST (~16:00 WIB), sehingga aman dijalankan harian (mis. pukul 17:00 WIB atau 06:15 WIB):

```cron
# ENSO RONI + SOI Real-Time & Forecast CSV (Harian 17:00 WIB)
0 17 * * * $PYTHON_BIN $CIS_ROOT/ENSO/generate_enso_roni.py >> $CIS_ROOT/ENSO/enso_roni.log 2>&1
```
