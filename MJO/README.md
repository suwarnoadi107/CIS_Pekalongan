# Subsistem MJO (Madden-Julian Oscillation — Real-Time & Prediksi)

Script operasional untuk mengambil dan men-generate data **MJO Real-Time** (Wheeler-Hendon RMM harian) serta **Prediksi MJO 15 Hari ke Depan** (tabel CSV prediksi statistik AR + grafik prediksi resmi GEFS/ECMWF/Statistik NOAA CPC) untuk ekosistem `CIS_Pekalongan`.

## Sumber Resmi

1. **Wheeler-Hendon Real-Time Multivariate MJO (RMM1/RMM2 harian — standar CPC & BoM)**  
   `https://www.bom.gov.au/clim_data/IDCKGEM000/rmm.74toRealtime.txt`  
   *(sumber data harian yang sama dengan diagram observasi `whindex.shtml` pada portal NOAA CPC)*
2. **Prediksi Dinamik & Statistik Resmi NOAA CPC**  
   `https://www.cpc.ncep.noaa.gov/products/precip/CWlink/MJO/mjo.shtml#forecast`
   - Ensemble GFS Bias-Corrected (15 hari): `/products/precip/mjo/img/GEFS_BC.png`
   - ECMWF Bias-Corrected (15 hari): `/products/precip/mjo/img/ECMF_BC.png`
   - Statistical CA/ARM/PCL (15 hari): `/products/precip/mjo/img/rmm_stat.png`

> **Catatan Teknis:** NOAA CPC tidak mempublikasikan file CSV/ASCII mentah untuk proyeksi ensemble dinamik (GEFS/ECMWF) pada halaman `mjo.shtml#forecast`—hanya grafik PNG resmi. Untuk kebutuhan plot/API numerik di dashboard, script ini juga menghasilkan **`mjo_rmm_forecast_stat.csv`** menggunakan regresi Direct Multi-Step Autoregressive (`Statistical_AR_RMM`, 15 hari) yang dilatih langsung dari arsip RMM resmi (analogis dengan kurva statistik `ARM`/`PCL` pada `rmm_stat.png`).

## Cara Menjalankan

```bash
# Lengkap (CSV + 3 grafik prediksi resmi NOAA CPC)
python3 MJO/generate_mjo.py

# CSV saja tanpa mengunduh PNG
python3 MJO/generate_mjo.py --no-images
```

Opsi CLI:
- `--output-dir <path>` : Direktori output (default: `../Output/MJO`)
- `--rmm-window <n>` : Jumlah hari observasi RMM terbaru (default: `40`)
- `--forecast-days <n>` : Horizon prediksi statistik RMM dalam hari (default: `15`)
- `--no-images` : Lewati pengunduhan grafik PNG prediksi resmi NOAA CPC
- `--timeout <detik>` / `--retries <n>` : Konfigurasi HTTP

> Tidak memerlukan dependensi di luar Python standard library (otomatis memakai `requests` jika tersedia, fallback ke `urllib.request`).

## Daftar Output (`Output/MJO/`)

| File | Isi | Kegunaan untuk Developer |
| :--- | :--- | :--- |
| `mjo_rmm_realtime_latest.csv` | 40 hari terakhir RMM harian (`date`, `rmm1`, `rmm2`, `phase`, `amplitude`, `is_active`, `strength_category`, `phase_region`, `indonesia_impact`) | KPI status MJO hari ini (baris terakhir) + lintasan observasi 40 hari pada Phase Diagram (RMM1 vs RMM2) |
| `mjo_rmm_forecast_stat.csv` | Prediksi numerik 15 hari ke depan (`init_date`, `lead_day`, `forecast_date`, `model`, `rmm1`, `rmm2`, `phase`, `amplitude`, `is_active`, `strength_category`, `phase_region`, `indonesia_impact`) | Garis proyeksi lanjutan 15 hari pada Phase Diagram & timeline Fase/Amplitudo di dashboard |
| `mjo_forecast_gefs_cpc.png` | Grafik prediksi resmi 15-hari GEFSv12 (BC) NOAA CPC | Referensi visual ensemble dinamik GEFS *(opsional, bisa dimatikan dengan `--no-images`)* |
| `mjo_forecast_ecmwf_cpc.png` | Grafik prediksi resmi 15-hari ECMWF (BC) NOAA CPC | Referensi visual ensemble dinamik ECMWF *(opsional)* |
| `mjo_forecast_stat_cpc.png` | Grafik prediksi resmi 15-hari CA/ARM/PCL NOAA CPC | Referensi visual prediksi statistik CPC *(opsional)* |

## Panduan Singkat Fase MJO untuk Indonesia (Pekalongan)

- **Amplitudo `< 1.0`** (*di dalam lingkaran unit*): MJO **tidak aktif / lemah**, dampaknya terhadap hujan tidak signifikan.
- **Fase 3, 4, 5 dengan Amplitudo `≥ 1.0`**: Fase aktif **basah** saat pusat konveksi MJO melintasi Samudra Hindia Timur → **Benua Maritim (Indonesia)** — meningkatkan potensi curah hujan di Jawa/Pekalongan.
- **Fase 8, 1, 2 (atau 7) dengan Amplitudo `≥ 1.0`**: Fase **kering / tertekan** di Indonesia karena konveksi terkonsentrasi di Afrika/Belahan Barat/Pasifik.

## Rekomendasi Jadwal Crontab (WIB)

```cron
# MJO Real-Time & Forecast (Harian 06:30 WIB)
30 6 * * * $PYTHON_BIN $CIS_ROOT/MJO/generate_mjo.py >> $CIS_ROOT/MJO/mjo.log 2>&1
```
