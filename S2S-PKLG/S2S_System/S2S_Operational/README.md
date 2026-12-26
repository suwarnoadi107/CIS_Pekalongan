# 🌐 S2S_Operational: Subsistem Operasional Terpusat (Pekalongan 1 km)

Subsistem operasional terpusat untuk memproduksi prakiraan iklim resolusi tinggi (1 km) Subseasonal-to-Seasonal (S2S) di wilayah Pekalongan hingga lead time **34 hari ke depan**.

Arsitektur operasional ditata secara terpadu menjadi **3 pilar utama** berbasis **Cloud-Native Zarr Storage**:
1. **`Output/`**: Pusat penyimpanan produk data final HRES per variabel dalam format **Master Zarr Store tunggal** (`<var>_operational.zarr`), yang di-append secara inkremental setiap hari di sepanjang dimensi `time`.
2. **`Pulling/`**: Pusat penarikan data mentah GCM S2S (ECMWF, JMA, KMA) dan pra-pemrosesan regridding intermediate.
3. **`Predict/`**: Pusat mesin inferensi spasial downscaling Deep Learning (SRDRN), penegakan konsistensi fisika (*Physical Governor*), dan generasi produk statistik ensemble (Opsi B) untuk seluruh 8 variabel meteorologi.

> [!TIP]
> **Production Deployment SOP**: Untuk panduan lengkap deployment di server produksi, konfigurasi Cron Job, spesifikasi hardware, dan SOP pemeliharaan, baca [**DEPLOYMENT.md**](../DEPLOYMENT.md).

---

## 📁 Struktur Direktori Terpusat (3 Subfolder Utama)

```text
S2S_Operational/
├── 1. Output/                              # PUSAT PENYIMPANAN PRODUK DATA FINAL HRES (MASTER ZARR TUNGGAL)
│   ├── Precip/                             # HRES Curah Hujan (mm/hari)
│   │   ├── precip_operational.zarr/        # Master Zarr Store (Inkremental append harian)
│   │   └── PROB-HRES/                      # Ekstraksi titik stasiun AWS (CSV) harian
│   ├── Tavg/                               # HRES Suhu Rata-rata (°C)
│   │   └── tavg_operational.zarr/          # Master Zarr Store (Statistik ensemble Opsi B)
│   ├── Tmin/                               # HRES Suhu Minimum (°C)
│   │   └── tmin_operational.zarr/          # Master Zarr Store (Statistik ensemble Opsi B)
│   ├── Tmax/                               # HRES Suhu Maksimum (°C)
│   │   └── tmax_operational.zarr/          # Master Zarr Store (Statistik ensemble Opsi B)
│   ├── D2M/                                # HRES Titik Embun / Dew Point (°C)
│   │   └── d2m_operational.zarr/           # Master Zarr Store (Statistik ensemble Opsi B)
│   ├── RH/                                 # HRES Kelembaban Relatif (%)
│   │   └── rh_operational.zarr/            # Master Zarr Store (August-Roche-Magnus dari Tavg & D2M)
│   ├── SSRD/                               # HRES Radiasi Surya (W/m²)
│   │   └── ssrd_operational.zarr/          # Master Zarr Store (Statistik ensemble Opsi B)
│   └── Wind/                               # HRES Angin 10m (Kecepatan Angin)
│       └── wind_operational.zarr/          # Master Zarr Store (Statistik ensemble Opsi B)
│
├── 2. Pulling/                             # PUSAT PENARIKAN DATA GCM S2S TERPUSAT
│   ├── gcms2s_data_pulling.py              # Skrip unduh MARS / ECMWF / JMA / KMA
│   ├── gcms2s_preprocessing.py             # Regridding ke 5x5 derajat & standardisasi koordinat
│   ├── run_pulling.py                      # Runner penarikan harian
│   ├── config.py                           # Konfigurasi parameter pulling & latency
│   ├── RAW/                                # File mentah GRIB2 harian
│   └── PROCESSED/                          # Intermediate regridded datasets
│
├── 3. Predict/                             # PUSAT MESIN INFERENSI DOWNSCALING & PREDIKSI
│   ├── Precip/                             # Engine downscaling SRDRN & Produk Curah Hujan (Probabilitas BMKG)
│   ├── Tavg/                               # Engine downscaling SRDRN & Produk Suhu Rata-rata (IS_TERRAIN=True)
│   ├── Tmin/                               # Engine downscaling SRDRN & Produk Suhu Minimum (PRIMARY_VAR='mn2t')
│   ├── Tmax/                               # Engine downscaling SRDRN & Produk Suhu Maksimum (PRIMARY_VAR='mx2t')
│   ├── D2M/                                # Engine downscaling SRDRN Titik Embun (PRIMARY_VAR='d2m')
│   ├── RH/                                 # Generator Termodinamika RH (August-Roche-Magnus dari Master Zarr)
│   ├── SSRD/                               # Engine downscaling SRDRN Radiasi Surya (PRIMARY_VAR='srds')
│   ├── Wind/                               # Engine downscaling Magnitude Scaling Angin (PRIMARY_VAR='wind')
│   ├── Shared/                             # Aset bersama (Grid DEM Topografi & Shapefile Garis Pantai)
│   │   ├── Dataset/_DATA_TOPO.parquet
│   │   ├── ne_10m_coastline/
│   │   └── housekeeping.py
│   ├── physical_governor.py                # Atmospheric Physical Governor & Consistency Auditor (Audit Zarr)
│   ├── ops_precip.py                       # Skrip operasional HRES Precip
│   ├── ops_tavg.py                         # Skrip operasional HRES Tavg
│   ├── ops_tmin.py                         # Skrip operasional HRES Tmin
│   ├── ops_tmax.py                         # Skrip operasional HRES Tmax
│   ├── ops_d2m.py                          # Skrip operasional HRES D2M
│   ├── ops_rh.py                           # Skrip operasional HRES RH
│   ├── ops_ssrd.py                         # Skrip operasional HRES SSRD
│   └── ops_wind.py                         # Skrip operasional HRES Wind
│
├── config_operational.py                   # Konfigurasi orkestrator terpusat
├── main_operational.py                     # Orkestrator CLI Utama Operasional
├── zarr_storage.py                         # Core Storage Engine: Manajemen Master Zarr & Idempotent Append
└── logs/                                   # Log eksekusi harian
```

---

## 🗄️ Spesifikasi Format Penyimpanan Data (Master Zarr Store)

Sistem operasional menggunakan arsitektur **Master Zarr Store tunggal per variabel** (menggantikan format NetCDF lama):

1. **Struktur Dimensi Master Zarr**:
   - `time`: Tanggal inisialisasi prakiraan (bertambah harian).
   - `model`: 4 model (`ECMWF`, `KMA`, `JMA`, `ALL`).
   - `step`: 34 hari lead step prakiraan (1 s.d. 34).
   - `lat`: 60 grid lintang ($-7.27^\circ\text{S}$ s.d. $-6.78^\circ\text{S}$).
   - `lon`: 60 grid bujur ($109.41^\circ\text{E}$ s.d. $109.90^\circ\text{E}$).

2. **Skema Variabel (Rasionalisasi Opsi B)**:
   - **Variabel Kontinu (`Tavg`, `Tmin`, `Tmax`, `D2M`, `SSRD`, `Wind`, `RH`)**:
     - `mean`   : Rata-rata ensemble multi-model
     - `std`    : Standar deviasi ensemble (sebaran/ketidakpastian)
     - `min`    : Nilai minimum ensemble
     - `max`    : Nilai maksimum ensemble
     - `median` : Median ensemble
     *(Probabilitas ambang batas dinonaktifkan untuk efisiensi komputasi dan ukuran disk)*
   - **Variabel Curah Hujan (`Precip`)**:
     - `mean`, `std`, `min`, `max`, `median`
     - Probabilitas ambang batas kategori BMKG: `prob_0_1`, `prob_1_2.5`, `prob_2.5_10`, `prob_10_20`, `prob_20_50`, `prob_50_100`, `prob_100`.

3. **Idempotensi Penulisan Data**:
   - Jika operasional dijalankan ulang untuk tanggal yang sama, fungsi `append_or_update_operational_zarr` secara otomatis mereplace irisan tanggal tersebut tanpa membuat duplikat waktu atau merusak riwayat tanggal sebelumnya.

---

## 🔗 Integrasi Subsistem (Backward Compatibility)
Seluruh referensi lama pada subsistem tetap terhubung secara transparan melalui symlink yang mengarah ke dalam `Predict/`:
- `S2S_Precip/S2S_Ops`  -> `../../S2S_Operational/Predict/Precip`
- `S2S_Tavg/S2S_Ops`    -> `../../S2S_Operational/Predict/Tavg`
- `S2S_Tmin/S2S_Ops`    -> `../../S2S_Operational/Predict/Tmin`
- `S2S_Tmax/S2S_Ops`    -> `../../S2S_Operational/Predict/Tmax`
- `S2S_D2M/S2S_Ops`     -> `../../S2S_Operational/Predict/D2M`
- `S2S_RH/S2S_Ops`      -> `../../S2S_Operational/Predict/RH`
- `S2S_SSRD/S2S_Ops`    -> `../../S2S_Operational/Predict/SSRD`
- `S2S_Wind/S2S_Ops`    -> `../../S2S_Operational/Predict/Wind`

---

## ⚡ Panduan Eksekusi Operasional

### 1. Menjalankan Orkestrator Terpusat
```bash
# Menjalankan seluruh variabel operasional
python S2S_Operational/main_operational.py --date 2026-08-23 --vars all

# Menjalankan variabel tertentu
python S2S_Operational/main_operational.py --vars precip
python S2S_Operational/main_operational.py --vars tavg
```

### 2. Menjalankan Modul Predict Secara Mandiri
```bash
# Menjalankan verifikasi dan inferensi harian
python S2S_Operational/Predict/ops_precip.py
python S2S_Operational/Predict/ops_tavg.py
python S2S_Operational/Predict/ops_rh.py

# Audit konsistensi fisika atmosfer (membaca langsung dari Master Zarr)
python S2S_Operational/Predict/physical_governor.py --date 20260823
```

### 3. Visualisasi Peta Prakiraan Operasional
Skrip visualisasi di setiap folder variabel membaca langsung dari Master Zarr store:
```bash
python S2S_Operational/Predict/Precip/visualize.py
python S2S_Operational/Predict/Tavg/visualize.py
python S2S_Operational/Predict/Tmax/visualize.py
python S2S_Operational/Predict/Tmin/visualize.py
python S2S_Operational/Predict/D2M/visualize.py
python S2S_Operational/Predict/RH/visualize.py
python S2S_Operational/Predict/SSRD/visualize.py
python S2S_Operational/Predict/Wind/visualize.py
```
Hasil plot peta spasial 2 panel (Mean + Spread/Ekstrem) akan otomatis disimpan di folder `VIZ/` pada masing-masing modul.
