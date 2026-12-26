# DOKUMENTASI TEKNIS OUTPUT OPERASIONAL EKOSISTEM `CIS_PEKALONGAN`

**Kode Dokumen:** `DOC-TECH-OUTPUT-CIS-PKLG-2026-V1.1`  
**Sistem:** Climate Information System (CIS) Terpadu DAS & Pesisir Pekalongan  
**Direktori Referensi:** `CIS_Pekalongan/Output/`  
**Cakupan:** 7 Subsistem Operasional → 9 Domain Output Terpusat (Cuaca, Kualitas Air, Iklim S2S 1 km, Peringatan Dini Multi-Sektor & Harga Pangan)  
**Zona Waktu Operasional:** Waktu Indonesia Barat (`WIB` / `Asia/Jakarta`, `UTC+7`)

---

## BAB 1 — Ringkasan Eksekutif & Arsitektur Direktori Output Terpusat

### 1.1 Tujuan Dokumen
Dokumen ini merupakan **spesifikasi teknis dan kamus data resmi (*Data Dictionary & Output Specification*)** yang menjelaskan secara menyeluruh struktur berkas, skema kolom/atribut, daftar parameter, satuan fisik, resolusi spasial, resolusi temporal, horizon prediksi, ambang batas peringatan dini (*Early Warning System* / EWS), serta panduan integrasi untuk seluruh keluaran operasional ekosistem **`CIS_Pekalongan`** yang dipusatkan pada direktori **`Output/`**.

Dokumen disusun berdasarkan inspeksi langsung terhadap seluruh artefak aktual di direktori `Output/` serta kode sumber produsen di ketujuh subsistem operasional, sehingga dapat digunakan langsung sebagai acuan oleh:
- **Tim Backend, API & Dashboard GIS** untuk pemetaan *endpoint*, visualisasi peta *grid* Zarr 1 km, grafik *time-series*, dan panel peringatan dini.
- **Ilmuwan Iklim, Hidrologi & Kualitas Air** untuk interpretasi fisik variabel, ketakpastian ansambel (*ensemble spread* / kuantil), dan validasi model.
- **Operator Produksi HPC** untuk pemantauan kesegaran data (*freshness monitoring*) dan verifikasi integritas keluaran harian.

### 1.2 Matriks Master 9 Domain Output Operasional

Seluruh 7 subsistem operasional `CIS_Pekalongan` menulis produk finalnya secara terpusat ke **9 subdirektori domain** di bawah `CIS_Pekalongan/Output/`:

| No | Subdirektori `Output/` | Subsistem Penghasil | Format Berkas | Resolusi Temporal | Horizon / Jendela | Resolusi Spasial | Jadwal Update (WIB) | Jumlah Artefak Utama |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | `Weather_RealTime/` | `OBS_REALTIME` | CSV + JSON | **5 menit** | *Rolling* 24 jam (288 baris) | 4 titik AWS | Tiap 5 menit (`*/5`) | 4 CSV + 1 JSON |
| **2** | `WaterQuality_RealTime/` | `OBS_REALTIME` | CSV + JSON | **5 menit** | *Rolling* 24 jam (288 baris) | 3 titik AWQ | Tiap 5 menit (`*/5`) | 3 CSV + 1 JSON |
| **3** | `Weather_Nowcast/` | `forecast_wundermap` | CSV | **1 jam** | **240 jam** (10 hari penuh) | 4 titik AWS (`IPEKAL5–8`) | Tiap jam (`:02`) | 5 CSV (1 gabung + 4 stasiun) |
| **4** | `Weather_Forecast/` | `forecast_wundermap` | CSV | **1 hari** & **12 jam** (*daypart*) | **11 hari** (H0 s.d. H+10) | 4 titik AWS (`IPEKAL5–8`) | Tiap jam (`:02`) | 10 CSV (5 harian + 5 *daypart*) |
| **5** | `WaterQuality_Nowcast/` | `AWQM_SYSTEM` | CSV + JSON | **1 jam** | **24 jam** (`t+1` s.d. `t+24`) | 3 titik AWQ | Tiap jam (`:05`) | 26 CSV + 1 matriks CSV + 1 JSON |
| **6** | `WaterQuality_Forecast/` | `AWQM_FORECAST_SYSTEM` | CSV + JSON | **1 hari** | **10 hari** (`t+1` s.d. `t+10`) | 3 titik AWQ | Harian `00:30` | 31 CSV + 1 matriks CSV + 1 JSON |
| **7** | `Weather_S2S/` | `S2S-PKLG/S2S_System` | **Zarr v2** + CSV (Harian, Mingguan, Dasarian BMKG, Gabungan) | **1 hari**, **Mingguan (`W1–W5`)**, **Dasarian Kalender BMKG** | **34 hari** (`step 1–34`) | **Grid 60×60 (~0,92 km)** + 4 titik | Harian `01:00` | 8 var × (2 Zarr + 3 CSV) + 2 CSV gabungan = **42 artefak** |
| **8** | `WaterQuality_S2S/` | `AWQM_S2S_SYSTEM` | CSV + Parquet + JSON | **1 hari**, **Mingguan (W1–W5)**, **Dasarian (D1–D3)** | **34 hari** (*seamless* H1–H34) | 3 titik AWQ | Harian `02:45` | 7 CSV + 1 Parquet + 1 JSON |
| **9** | `FoodPrice/` | `harga_pangan` | CSV | **Harian** | *Snapshot* harga terkini | Kota & Kab. Pekalongan (3 pasar detail) | Harian `08:00` | 2 CSV (agregat + detail pasar) |

> [!NOTE]
> **Kelengkapan 9 Domain Output**: Seluruh **9 subdirektori domain** pada `CIS_Pekalongan/Output/` telah termaterialisasi penuh, termasuk keluaran harian/mingguan/dasarian BMKG di `Output/Weather_S2S/` dan 3 lapisan proyeksi kualitas air di `Output/WaterQuality_S2S/`.

### 1.3 Alur Ketergantungan Data (*End-to-End Data Lineage*)

Seluruh produk di `Output/` membentuk rantai integrasi multi-skala waktu (*seamless* dari 5 menit hingga 34 hari):

1. **Skala Real-Time (5 menit):** `OBS_REALTIME` menarik telemetri sensor ZCRA → `Output/Weather_RealTime/` & `Output/WaterQuality_RealTime/`.
2. **Skala Jam & 10 Hari Cuaca:** `forecast_wundermap` menarik API Weather.com / Wunderground → `Output/Weather_Nowcast/` (240 jam) & `Output/Weather_Forecast/` (11 hari).
3. **Skala Nowcasting Kualitas Air (24 jam) & EWS Taktis:** `AWQM_SYSTEM` menghasilkan prediksi eksperimental 24 jam ke `Output/WaterQuality_Nowcast/`, sementara **EWS Taktis 11 skenario (`ews_engine.py`, v3.0.0)** secara *default* **dilepas dari model ML AWQ** dan digerakkan langsung oleh observasi real-time 5-menitan tervalidasi QA/QC + prakiraan cuaca 24 jam + Model C (4-in-1) & MHEWI dinamis.
4. **Skala Forecasting Kualitas Air (10 hari) & EWS Strategis:** `AWQM_FORECAST_SYSTEM` menghasilkan proyeksi eksperimental 10 hari ke `Output/WaterQuality_Forecast/`, sementara **EWS Strategis 10 Hari (`ews_strategic_engine.py`, v2.0.0)** secara *default* digerakkan oleh prakiraan cuaca DAS 10 hari + pasang surut astronomis (`moon_phase_day`) + jangkar real-time Hari-0 + aturan fisika empiris.
5. **Skala Iklim Sub-Seasonal 1 km (34 hari):** `S2S-PKLG/S2S_System` menarik Multi-GCM (`ECMWF`, `JMA`, `KMA`) dan melakukan *downscaling* SRDRN berbasis GPU ke grid resolusi ~1 km → `Output/Weather_S2S/` (8 variabel iklim).
6. **Skala Outlook Kualitas Air S2S (1–34 hari) & EWS S2S:** `AWQM_S2S_SYSTEM` mengekspor proyeksi kuantil kualitas air ke `Output/WaterQuality_S2S/`, sementara **EWS S2S (`ews_s2s_engine.py`, v2.0.0)** secara *default* berjalan pada mode **`S2S_CLIMATE_TIDAL_PHYSICS`** (iklim S2S Multi-GCM 1 km + harmonik pasang surut astronomis + jangkar real-time Hari-0 + fisika risiko empiris) tanpa bergantung pada model ML kuantil AWQ berkeyakinan rendah.
7. **Skala Sosial-Ekonomi Pangan:** `harga_pangan` menarik data portal harga resmi Pemkot & Pemkab Pekalongan → `Output/FoodPrice/`.

---

## BAB 2 — Referensi Geografis, Jaringan Stasiun & Domain Spasial

### 2.1 Jaringan Stasiun Cuaca Otomatis (`AWS1`–`AWS4` / `IPEKAL5`–`IPEKAL8`)

Ekosistem `CIS_Pekalongan` memantau gradien hidrometeorologi DAS Pekalongan dari pesisir hingga pegunungan selatan melalui **4 stasiun AWS**:

| ID ZCRA | ID Wunderground | Lokasi S2S | Nama Lengkap Stasiun | Lintang (°LS) | Bujur (°BT) | Elevasi API / Topografi | Zona Hidrologi |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| `AWS1` | `IPEKAL5` | `Krapyak` | AWS ZCRA-1 — Kelurahan Krapyak, Pekalongan | `-6,869` | `109,691` | 1 m *(±5 m)* | Pesisir Timur / Muara |
| `AWS2` | `IPEKAL6` | `Jeruksari` | AWS ZCRA-2 — B. Desa Jeruksari, Pekalongan | `-6,874` | `109,658` | 0 m *(±3 m)* | Pesisir Barat / Tambak |
| `AWS3` | `IPEKAL7` | `Jolotigo` | AWS ZCRA-3 — B. Desa Jolotigo, Pekalongan | `-7,077` | `109,743` | 236 m *(hulu tengah)* | Hulu Tengah DAS |
| `AWS4` | `IPEKAL8` | `Simego` | AWS ZCRA-4 — B. Desa Simego, Pekalongan | `-7,181` | `109,707` | 476 m *(hulu atas)* | Hulu Atas Pegunungan |

### 2.2 Jaringan Stasiun Kualitas Air Otomatis (`AWQ1`–`AWQ3`)

Pemantauan dan peramalan kualitas air dilakukan pada **3 stasiun AWQ** yang mewakili klaster akuakultur, irigasi sawah pesisir, dan hilir sungai/industri:

| ID Stasiun | Nama Lengkap Stasiun | Koordinat Referensi (Lat, Lon) | AWS Pendamping | Sisi DAS & Bobot Hujan (AWS1–4) | Peran Sektoral Utama |
| :---: | :--- | :---: | :---: | :--- | :--- |
| `AWQ1` | AWQ ZCRA-1 — Kualitas Air Jeruksari Utara | `-6,87, 109,66` | `AWS2` (`Jeruksari`) | **DAS Barat:** AWS2 `0,35` · AWS3 `0,30` · AWS4 `0,20` · AWS1 `0,15` | Akuakultur tambak pesisir barat & muara |
| `AWQ2` | AWQ ZCRA-2 — Kualitas Air Jeruksari Selatan | `-6,87, 109,66` | `AWS2` (`Jeruksari`) | **DAS Barat:** AWS2 `0,35` · AWS3 `0,30` · AWS4 `0,20` · AWS1 `0,15` | Estuari, saluran tambak & irigasi padi pesisir |
| `AWQ3` | AWQ ZCRA-3 — Kualitas Air Degayu | `-6,87, 109,69` | `AWS1` (`Krapyak`) | **DAS Timur:** AWS1 `0,35` · AWS4 `0,25` · AWS3 `0,25` · AWS2 `0,15` | Sungai hilir timur, muara & zona terdampak limbah batik |

### 2.3 Domain Spasial Grid Resolusi Tinggi (`Weather_S2S` 1 km)

Produk spasial Zarr pada `Output/Weather_S2S/` mencakup seluruh wilayah Kota dan Kabupaten Pekalongan (dari garis pantai Laut Jawa di utara hingga punggungan hulu di selatan):

| Properti Spasial | Spesifikasi Aktual pada Berkas Zarr |
| :--- | :--- |
| **Sistem Koordinat (CRS)** | Geografis `WGS 84` (`EPSG:4326`), koordinat reguler 1D (`lat`, `lon`) |
| **Batas Lintang (`lat`)** | `-7,27°` s.d. `-6,78°` (`Δ = 0,49°`) |
| **Batas Bujur (`lon`)** | `109,41°` s.d. `109,90°` (`Δ = 0,49°`) |
| **Dimensi Grid Aktual** | **`60 × 60` piksel** (`3.600` sel grid) |
| **Resolusi Spasial Efektif** | **`0,008305° × 0,008305°`** (`0,49° / 59`) ≈ **`0,92 km × 0,92 km`** (~1 km) |
| **Pemetaan Titik Stasiun** | *Nearest-neighbor lookup* (`Grid_Lat`, `Grid_Lon`) dari koordinat target 4 stasiun (`Jeruksari`, `Krapyak`, `Jolotigo`, `Simego`) |

> [!IMPORTANT]
> **Catatan Konsistensi Metadata Grid**: Atribut global `.zattrs["domain"]` pada Zarr mencantumkan teks deskriptif `"Pekalongan 1km (50x50)"`, namun **dimensi array aktual** yang tersimpan pada seluruh 16 *Zarr store* adalah **`60 × 60`** (`lat: 60`, `lon: 60`). Aplikasi GIS/visualisasi wajib membaca dimensi langsung dari array koordinat `lat` dan `lon` di dalam Zarr.

---

## BAB 3 — Domain 1 & 2: Observasi Real-Time (`Weather_RealTime/` & `WaterQuality_RealTime/`)

### 3.1 Karakteristik Operasional
- **Subsistem Penghasil:** `OBS_REALTIME/retrieve_realtime_zcra.py`
- **Frekuensi Pembaruan:** Setiap **5 menit** (`*/5 * * * *`)
- **Resolusi Temporal:** **5 menit** (*native high-resolution*)
- **Jendela Data (*Rolling Window*):** **24 jam terakhir** = **288 baris** per stasiun (mode *overwrite* penuh setiap siklus agar ukuran file selalu ringan dan konstan ~16–22 KB).

### 3.2 Skema Metadata Status (`realtime_status.json`)
Tersedia di `Output/Weather_RealTime/realtime_status.json` dan `Output/WaterQuality_RealTime/realtime_status.json` untuk pemantauan kesehatan sensor dan *heartbeat* sistem:

| Kunci JSON | Tipe | Deskripsi |
| :--- | :---: | :--- |
| `last_ retrieved_at` *(perhatikan spasi!)* | `string` | Timestamp eksekusi pengambilan terakhir (`YYYY-MM-DD HH:MM:SS` WIB). **Catatan:** terdapat 1 spasi setelah `last_` pada berkas produksi aktual. |
| `temporal_resolution` | `string` | `"5 Minutes"` |
| `rolling_window_hours` | `int` | `24` |
| `domain` | `string` | `"Weather_RealTime"` atau `"WaterQuality_RealTime"` |
| `stations.<ID>.station_name` | `string` | Nama resmi stasiun ZCRA |
| `stations.<ID>.file` | `string` | Nama berkas CSV terkait (`AWS1.csv` s.d. `AWQ3.csv`) |
| `stations.<ID>.status` | `string` | Status akuisisi (`"OK"`, dll.) |
| `stations.<ID>.total_rows_24h` | `int` | Total baris dalam jendela 24 jam (nominal `288`) |
| `stations.<ID>.active_sensor_rows` | `int` | Jumlah baris valid yang terekam dari sensor aktif |
| `stations.<ID>.window_start_wib` | `string` | Timestamp awal jendela data (`YYYY-MM-DD HH:MM:SS` WIB) |
| `stations.<ID>.window_end_wib` | `string` | Timestamp data sensor terakhir (`YYYY-MM-DD HH:MM:SS` WIB) — berguna untuk mendeteksi sensor *stale/offline* |

### 3.3 Kamus Parameter `Weather_RealTime/` (`AWS1.csv` s.d. `AWS4.csv` — 9 Kolom)

| No | Nama Kolom Aktual | Satuan | Tipe | Deskripsi Teknis |
| :-: | :--- | :---: | :---: | :--- |
| 1 | `Waktu (WIB)` | `YYYY-MM-DD HH:MM:SS` | `datetime` | Timestamp observasi dalam zona waktu WIB |
| 2 | `Intensitas Hujan (mm/5 menit)` | `mm/5 menit` | `float` | Akumulasi curah hujan per interval 5 menit |
| 3 | `Suhu Udara (°C)` | `°C` | `float` | Temperatur udara ambien ketinggian 2 m |
| 4 | `Suhu Titik Embun (°C)` | `°C` | `float` | *Dew point temperature* |
| 5 | `Kelembapan Udara (%)` | `%` | `float` | Kelembapan relatif (*Relative Humidity*, 0–100%) |
| 6 | `Radiasi Matahari (W/m²)` | `W/m²` | `float` | Iradiansi surya global (*solar irradiance*) |
| 7 | `Tekanan Udara (hPa)` | `hPa` | `float` | Tekanan atmosfer permukaan |
| 8 | `Kecepatan Angin (m/s)` | `m/s` | `float` | Kecepatan angin rata-rata 5 menit |
| 9 | `Arah Angin (°)` | `°` (0–360) | `float` | Azimut arah datang angin (0°/360° = Utara, 90° = Timur) |

### 3.4 Kamus Parameter `WaterQuality_RealTime/` (`AWQ1.csv` s.d. `AWQ3.csv` — 11 Kolom)

| No | Nama Kolom Aktual | Satuan | Tipe | Deskripsi Teknis & Batasan Sensor |
| :-: | :--- | :---: | :---: | :--- |
| 1 | `Waktu (WIB)` | `YYYY-MM-DD HH:MM:SS` | `datetime` | Timestamp observasi dalam zona waktu WIB |
| 2 | `Pasang Surut (cm)` | `cm` | `float` | Tinggi muka air / elevasi pasang surut relatif |
| 3 | `Suhu Air (°C)` | `°C` | `float` | Temperatur badan air |
| 4 | `pH` | `pH` (0–14) | `float` | Derajat keasaman/kebasaan perairan |
| 5 | `DO (mg/L)` | `mg/L` | `float` | Oksigen terlarut (*Dissolved Oxygen*) |
| 6 | `BOD1 (mg/L)` | `mg/L` | `float` | *Biochemical Oxygen Demand* 1-hari (indikator organik cepat) |
| 7 | `BOD5 (mg/L)` | `mg/L` | `float` | *Biochemical Oxygen Demand* 5-hari |
| 8 | `COD (mg/L)` | `mg/L` | `float` | *Chemical Oxygen Demand* (indikator beban kimia/limbah batik) |
| 9 | `TDS (ppm)` | `ppm` | `float` | *Total Dissolved Solids* — **catatan:** sensor mengalami saturasi perangkat keras pada batas atas **`1.000 ppm`** |
| 10 | `EC (µS/cm)` | `µS/cm` | `float` | Daya hantar listrik (*Electrical Conductivity*) — parameter utama intrusi garam |
| 11 | `Salinitas (ppt)` | `ppt` (‰) | `float` | Kadar garam terlarut perairan payau/estuari |

---

## BAB 4 — Domain 3 & 4: Prakiraan Cuaca Per Jam & Harian (`Weather_Nowcast/` & `Weather_Forecast/`)

Kedua domain ini dihasilkan secara bersamaan setiap jam pada menit **`:02 WIB`** oleh subsistem **`forecast_wundermap/fetch_wunderground_forecast.py`** untuk 4 stasiun (`IPEKAL5` Krapyak, `IPEKAL6` Jeruksari, `IPEKAL7` Jolotigo, `IPEKAL8` Simego).

### 4.1 `Weather_Nowcast/` — Prakiraan Cuaca Per Jam 240 Jam (10 Hari)

- **Daftar Berkas (5 CSV):**
  - `hourly_forecast_all_stations.csv` (**960 baris** = 4 stasiun × 240 jam, **38 kolom**, ~217 KB)
  - `hourly_forecast_ipekal5.csv`, `hourly_forecast_ipekal6.csv`, `hourly_forecast_ipekal7.csv`, `hourly_forecast_ipekal8.csv` (masing-masing **240 baris**, ~54 KB)
- **Resolusi Temporal & Horizon:** **1 jam**, rentang **240 jam ke depan (10 hari penuh)**.

| Kelompok | Daftar Kolom Aktual (38 Kolom) | Satuan / Format |
| :--- | :--- | :--- |
| **Identitas Spasial (5)** | `station_id`, `station_name`, `latitude`, `longitude`, `elevation_m` | ID, teks, `°`, `°`, `m` |
| **Indeks Waktu (6)** | `date`, `time_24h`, `Time`, `Day_Of_Week`, `Day_Or_Night`, `Valid_Time_Local`, `Valid_Time_Utc` *(7 kolom total lintas kelompok)* | `YYYY-MM-DD`, `HH:MM:SS`, `D`/`N`, ISO-8601, epoch UTC |
| **Suhu & Termal (5)** | `Temp_C`, `Feels_Like_C`, `Dew_Point_C`, `Heat_Index_C`, `Wind_Chill_C` | `°C` |
| **Hujan & Awan (8)** | `Precip_Chance_Pct`, `Precip_Amount_mm`, `Precip_Type`, `QPF_Rain_mm`, `QPF_Snow_cm`, `QPF_Ice_mm`, `Cloud_Cover_Pct`, `Humidity_Pct` | `%`, `mm`, teks, `mm`, `cm`, `mm`, `%`, `%` |
| **Angin (5)** | `Wind`, `Wind_Speed_kmh`, `Wind_Gust_kmh`, `Wind_Direction_Deg`, `Wind_Direction_Cardinal` | ringkasan, `km/h`, `km/h`, `°`, mata angin (`SW`, dll.) |
| **Atmosfer & UV (4)** | `Pressure_hPa`, `Visibility_km`, `UV_Index`, `UV_Description` | `hPa`, `km`, indeks `0–11+`, kategori |
| **Kondisi & Ikon (4)** | `Conditions`, `Wx_Phrase_Short`, `Wx_Severity`, `Icon_Code` | deskripsi cuaca, kode severitas, kode ikon Weather.com |

### 4.2 `Weather_Forecast/` — Prakiraan Cuaca Harian & *Daypart* (11 Hari)

Domain ini menyediakan **2 granularitas produk** (masing-masing terdiri dari 1 berkas gabungan + 4 berkas per stasiun):

1. **Prakiraan Harian Penuh (`daily_forecast_*.csv` — 65 Kolom, 11 hari × 4 stasiun = 44 baris):**
   - **Identitas & Waktu (9):** `station_id`, `station_name`, `latitude`, `longitude`, `elevation_m`, `date`, `valid_time_local`, `valid_time_utc`, `day_of_week`.
   - **Ringkasan Suhu & Hujan Harian (13):** `temp_high_c`, `temp_low_c`, `temperature_max_c`, `temperature_min_c`, `calendar_day_temp_max_c`, `calendar_day_temp_min_c`, `conditions`, `precip_chance_pct`, `qpf_mm`, `qpf_rain_mm`, `qpf_snow_cm`, `qpf_ice_mm`, `narrative`.
   - **Data Astronomi & Fase Bulan (7):** `sunrise_time_local`, `sunset_time_local`, `moonrise_time_local`, `moonset_time_local`, `moon_phase`, `moon_phase_code`, `moon_phase_day` *(sangat relevan untuk analisis pasang purnama/mati — spring/neap tide)*.
   - **Detail Siang (`day_*`, 18 kolom):** `day_part_name`, `day_wx_phrase`, `day_temp_c`, `day_heat_index_c`, `day_wind_chill_c`, `day_precip_chance_pct`, `day_precip_type`, `day_qpf_mm`, `day_relative_humidity_pct`, `day_cloud_cover_pct`, `day_wind_speed_kmh`, `day_wind_dir_deg`, `day_wind_dir_cardinal`, `day_wind_phrase`, `day_uv_index`, `day_uv_description`, `day_thunder_category`, `day_narrative`.
   - **Detail Malam (`night_*`, 18 kolom):** struktur identik dengan prefix `night_*`.

2. **Prakiraan Segmen 12-Jam (`daily_daypart_forecast_*.csv` — 31 Kolom, 22 segmen × 4 stasiun = 88 baris):**
   - Resolusi **12 jam** (`day_or_night` = `D` siang / `N` malam; `daypart_name` seperti `"Today"`, `"Tonight"`, `"Monday"`, `"Monday night"`).
   - Kolom lengkap: `station_id`, `station_name`, `latitude`, `longitude`, `elevation_m`, `date`, `day_of_week`, `daypart_name`, `day_or_night`, `wx_phrase_long`, `wx_phrase_short`, `temperature_c`, `temperature_heat_index_c`, `temperature_wind_chill_c`, `precip_chance_pct`, `precip_type`, `qpf_mm`, `qpf_rain_mm`, `qpf_snow_cm`, `relative_humidity_pct`, `cloud_cover_pct`, `wind_speed_kmh`, `wind_direction_deg`, `wind_direction_cardinal`, `wind_phrase`, `uv_index`, `uv_description`, `thunder_category`, `thunder_index`, `qualifier_phrase`, `narrative`.

---

## BAB 5 — Domain 5: Nowcasting Kualitas Air 24 Jam & EWS Taktis (`WaterQuality_Nowcast/`)

- **Subsistem Penghasil:** `AWQM_SYSTEM/AWQM_NOWCAST/main.py`
- **Jadwal Update:** Setiap jam pada menit **`:05 WIB`**
- **Resolusi & Horizon:** **1 jam**, jendela **24 jam ke depan (`t+1` s.d. `t+24` jam)**
- **Metodologi Mesin:** Ensemble ML + *Hybrid Bias Correction* (`error` / *quantile* / *raw*) + **ANALYZE_CH_AWQ Model C (4-in-1)** + **MHEWI (0–100)** + *QA/QC Guard* + *t+18h Hysteresis Recovery Lock*.

### 5.1 Matriks 26 Berkas Prediksi Per Stasiun (`NOWCAST_<ST>_<VAR>_latest.csv`)

| Parameter Kualitas Air | Satuan | `AWQ1` (9 var) | `AWQ2` (8 var) | `AWQ3` (9 var) | Pola Nama Berkas |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `DO` (Oksigen Terlarut) | `mg/L` | Ya | Ya | Ya | `NOWCAST_<ST>_DO_mg-L_latest.csv` |
| `pH` | `pH` | Ya | Ya | Ya | `NOWCAST_<ST>_pH_latest.csv` |
| `Suhu Air` | `°C` | Ya | Ya | Ya | `NOWCAST_<ST>_Suhu_Air_C_latest.csv` |
| `Salinitas` | `ppt` | Ya | Ya | Ya | `NOWCAST_<ST>_Salinitas_ppt_latest.csv` |
| `EC` (Konduktivitas) | `µS/cm` | Ya | Ya | Ya | `NOWCAST_<ST>_EC_uS-cm_latest.csv` |
| `TDS` | `ppm` | Ya | Ya | Ya | `NOWCAST_<ST>_TDS_ppm_latest.csv` |
| `BOD5` | `mg/L` | Ya | Ya | Ya | `NOWCAST_<ST>_BOD5_mg-L_latest.csv` |
| `COD` | `mg/L` | Ya | Ya | Ya | `NOWCAST_<ST>_COD_mg-L_latest.csv` |
| `Pasang Surut` | `cm` | Ya | *(tidak dimodelkan)* | Ya | `NOWCAST_<ST>_Pasang_Surut_cm_latest.csv` |

**Skema 5 Kolom Setiap Berkas `NOWCAST_*.csv` (24 baris):**

| Kolom | Tipe | Deskripsi |
| :--- | :---: | :--- |
| `Waktu` | `datetime` | Timestamp target per jam (`YYYY-MM-DD HH:MM:SS` WIB, `t+1` s.d. `t+24`) |
| `<Nama Variabel>` | `float` | Nilai prediksi final pasca-koreksi bias (*post-processed*) — **nilai utama untuk dashboard/EWS** |
| `<Nama Variabel>_raw` | `float` | Nilai prediksi mentah langsung dari ensemble ML sebelum koreksi bias |
| `<Nama Variabel>_correction_delta` | `float` | Besaran koreksi bias yang diterapkan (`final − raw`) |
| `Correction_Approach` | `string` | Metode koreksi bias terpilih (mis. `error`, `raw`, dsb.) |

### 5.2 Matriks Keputusan EWS Taktis (`EWS_REALTIME_DECISION_MATRIX_latest.csv`)

Terdiri dari **10 kolom** (`Scenario_ID`, `Unified_Scenario_Key`, `Scenario_Name`, `Sector`, `Status`, `Color_Code`, `Trigger_Metric`, `Lead_Time_EWS_Hours`, `Predicted_Impact`, `Recommended_Action`) dan mencakup **11 skenario bahaya operasional**:

| `Scenario_ID` | `Unified_Scenario_Key` | Cakupan Fenomena Bahaya | Sektor Terdampak |
| :--- | :--- | :--- | :--- |
| `SKENARIO_1` | `S1_DO_Hypoxia` | Badai hujan hulu (`IPEKAL7` Jolotigo / `IPEKAL8` Simego) & gelombang banjir organik | Akuakultur Tambak & Muara (`AWQ2`/`AWQ3`) |
| `SKENARIO_2` | `S1_DO_Hypoxia` | Badai hujan lokal pesisir & *urban first-flush* (`IPEKAL5`/`IPEKAL6`) | Akuakultur Tambak & Estuari (`AWQ1–3`) |
| `SKENARIO_3` | `S1_DO_Hypoxia` | Hujan persisten (*tipping point ≥ 4 jam*) & *photosynthetic blackout* (Model C 4-in-1) | Manajemen Energi & Aerasi Tambak (`AWQ2`/`AWQ3`) |
| `SKENARIO_4` | `S9_Compound_Flooding` | Banjir majemuk (*compound flooding*: hujan + pasang rob > 10 cm) | Pertanian Padi Pesisir & Drainase Kota |
| `SKENARIO_5` | `S2_Salinity_Halocline` | Syok salinitas mendadak (*flash osmotic shock*) | Akuakultur Udang/Bandeng (`AWQ2`/`AWQ3`) |
| `SKENARIO_5B_PADDY_EC` | `S5_Paddy_Salinity` | Intrusi salinitas irigasi padi pesisir (`EC > 3.000 µS/cm`) | Pertanian Padi Sawah Pesisir (`AWQ1`/`AWQ3`) |
| `SKENARIO_6` | `S8_Batik_Chemical_Plume` | Gelombang limbah kimia batik (`COD/BOD5 ~ 6,73`) & toksisitas `H2S` | Kualitas Air Tambak & Sanitasi (`AWQ2`/`AWQ3`) |
| `SKENARIO_7` | `S4_H2S_NH3_Toxicity` | Syok termal air & reduksi pakan tambak (*Feed Reduction Ratio*) | Manajemen Pakan Akuakultur (`AWQ2`) |
| `SKENARIO_8` | `S7_Livestock_Heat_THI` | Cekaman panas ternak pesisir (*THI & Daily Heat Load*) | Peternakan Sapi & Unggas (`IPEKAL5`/`IPEKAL6`) |
| `SKENARIO_9` | `S1_DO_Hypoxia` | Propagasi hidrodinamika antar-stasiun (`AWQ1→AWQ2 +3j`, `AWQ1↔AWQ3 +4j`) | Redundansi Peringatan Dini Muara-Estuari |
| `SUPERPOSISI_DAS` | `S1_DO_Hypoxia` | Superposisi hujan multi-lokasi (gelombang ganda Hulu + Pesisir) | Koordinasi Terpadu Seluruh DAS Pekalongan |

### 5.3 Struktur Payload JSON (`EWS_REALTIME_ALERT_latest.json` — `schema_version: 3.0.0`)

Berkas JSON utama (~25 KB) yang dirancang siap konsumsi oleh REST API / sistem notifikasi dengan arsitektur **terlepas dari model ML nowcast AWQ secara *default*** (`awq_ml_used_for_alerts: false`):
- **Metadata Mode & Status Global:** `schema_version` (`3.0.0`), `ews_mode` (`REALTIME_OBS_AND_WEATHER_PHYSICS` *default*, `REALTIME_OBS_ONLY` via `--realtime-only`, atau `LEGACY_HYBRID_WITH_AWQ_ML` via `--use-awq-ml`), `awq_ml_used_for_alerts`, `weather_forecast_used`, `generated_at`, `overall_status` (`NORMAL`, `WASPADA`, `SIAGA`, `AWAS / KRITIS`), `overall_color_code` (`HIJAU`, `KUNING`, `ORANYE`, `MERAH`), `overall_status_legacy`.
- **`awq_telemetry_health`:** Ringkasan kesehatan sensor per stasiun (`AWQ1–3`): `health` (`ONLINE`, `DEGRADED`, `SENSOR_FAULT`, `STALE_OFFLINE`), `obs_source` (memilih sumber paling segar antara `Output/WaterQuality_RealTime` 5-menitan & `obs_raw_2`), `latest_timestamp`, `age_hours`, `valid_variables`, dan daftar `faulty_variables` — sensor rusak tidak lagi diam-diam diganti prediksi ML.
- **`watershed_mhewi`:** Indeks Peringatan Dini Multi-Bahaya Dinamis (`max_score` skala 0–100, `critical_station`, rincian `per_station` beserta `active_weight_coverage_pct` yang otomatis merenormalisasi bobot saat probe tertentu rusak/`null`).
- **`hysteresis_recovery`:** Pengunci pemulihan pasca-badai (`hysteresis_window_hours: 18`, `recovery_lock_active`, `hours_remaining`, `gate_reopen_safe_after`, `advisory`).
- **`aws_telemetry_health`:** Deteksi otomatis stasiun AWS *offline* & metadata kesegaran per stasiun (`AWS1–4`) dari `Output/Weather_RealTime/`.
- **`watershed_superposition`:** Analisis superposisi bimodal hulu-pesisir (`Phi_multi`, `L_multi_west_AWQ1_AWQ2`, `L_multi_east_AWQ3`, `effective_shock_west/east`).
- **`weather_stations_24h` & `station_assessments`:** Ringkasan 24 jam per 4 AWS dan asesmen risiko rinci per 3 AWQ (termasuk `rate_of_change` 3–6 jam, `do_baseline_source`, serta proksi hidrodinamika `awq1_hydrodynamic_proxy` bila probe DO AWQ2 bermasalah).
- **`key_mitigation_quantities`:** Kuantifikasi logistik operasional instan (`AWQ1/2/3_DO_min_hybrid_mg_L`, `AWQ2_DO_min_model_c_4in1_mg_L`, `AWQ2/3_COD_max_est_mg_L` — bernilai `null` bila sensor COD/BOD5 rusak, `AWQ2_H2S_toxic_fraction_pct`, `paddy_EC_max_uS_cm`, **`diesel_fuel_needed_L_per_ha`**, **`dolomite_lime_dose_kg_per_ha`**).
- **`scenarios`:** Array lengkap 11 objek skenario yang selaras dengan `EWS_REALTIME_DECISION_MATRIX_latest.csv`.

---

## BAB 6 — Domain 6: Forecasting Kualitas Air 10 Hari & EWS Strategis (`WaterQuality_Forecast/`)

- **Subsistem Penghasil:** `AWQM_FORECAST_SYSTEM/master_orchestrator.py --daily-run --skip-retrieval`
- **Jadwal Update:** Harian pukul **`00:30 WIB`** (setelah data observasi D-1 tuntas `00:00 WIB`)
- **Resolusi & Horizon:** **1 hari**, jendela **10 hari ke depan (`t+1` s.d. `t+10`)**

### 6.1 Matriks Prediksi 10 Hari (`FORECAST_<ST>_<VAR>_latest.csv`)

Domain ini memprediksi **28 pasangan stasiun-variabel unik** — mencakup seluruh parameter *Nowcast* ditambah **`Turbidity (NTU)`** pada `AWQ2` dan `AWQ3`:

| Stasiun | Variabel Unik yang Diprediksi | Jumlah Variabel Unik |
| :---: | :--- | :---: |
| `AWQ1` | `BOD5`, `COD`, `DO`, `EC`, `Pasang Surut`, `Salinitas`, `Suhu Air`, `TDS`, `pH` | **9** |
| `AWQ2` | `BOD5`, `COD`, `DO`, `EC`, `Salinitas`, `Suhu Air`, `TDS`, **`Turbidity (NTU)`**, `pH` | **9** |
| `AWQ3` | `BOD5`, `COD`, `DO`, `EC`, `Pasang Surut`, `Salinitas`, `Suhu Air`, `TDS`, **`Turbidity (NTU)`**, `pH` | **10** |

> [!NOTE]
> **Catatan Kompatibilitas Nama File EC**: Di dalam `Output/WaterQuality_Forecast/` terdapat 31 file `FORECAST_*.csv` karena parameter konduktivitas (`EC`) pada ketiga stasiun memiliki pasangan berkas identik dengan ejaan ASCII (`FORECAST_AWQ*_EC_uS-cm_latest.csv`) dan Unicode (`FORECAST_AWQ*_EC_µS-cm_latest.csv`). Keduanya berisi data identik (ukuran & nilai sama persis); konsumen API disarankan mengutamakan varian ASCII (`EC_uS-cm`) untuk kompatibilitas lintas-OS.

**Skema 9 Kolom Setiap Berkas `FORECAST_*.csv` (10 baris):**
`Station`, `Variable`, `Base_Date` (tanggal dasar), `Forecast_Date` (`YYYY-MM-DD`), `Lead_Time_Days` (`1–10`), `Predicted_Value`, `Model_Engine` (mis. `ML_Ensemble`), `Correction_Approach`, `Correction_Delta`.

### 6.2 Matriks Strategis 10 Hari (`EWS_10DAY_STRATEGIC_MATRIX_latest.csv` — 27 Kolom × 10 Baris)

Menyajikan proyeksi bahaya harian beserta rencana operasional dan logistik pada setiap hari `t+1` s.d. `t+10`:
- **Indeks & Status (4):** `Lead_Day` (`t+1`..`t+10`), `Target_Date`, `Overall_Status`, `Color_Code`.
- **Metrik Hidrologi & Kualitas Air Kunci (11):** `Watershed_Rain_L_multi_mm`, `Watershed_Phi_Factor`, `Effective_Rain_West_mm`, `Rain_Streak_Days`, `Forecast_Min_DO_mgL`, `Forecast_Min_pH`, `Forecast_EC_Paddy_mScm`, `Forecast_Max_COD_mgL`, `Forecast_COD_BOD_Ratio`, `Forecast_Water_Level_m`, `Livestock_THI`.
- **9 Status Skenario Risiko Terpadu (`S1`–`S9`):** `S1_DO_Hypoxia`, `S2_Salinity_Halocline`, `S3_Alkalinity_pH_Crash`, `S4_H2S_NH3_Toxicity`, `S5_Paddy_Salinity`, `S6_Paddy_Flood_Leaching`, `S7_Livestock_Heat_THI`, `S8_Batik_Chemical_Plume`, `S9_Compound_Flooding`.
- **Kalkulator Logistik & Tindakan Harian (3):** `Extra_Solar_Fuel_L_per_Ha`, `Dolomite_Lime_kg_per_Ha`, `Sluice_Gate_Action` (instruksi buka/tutup pintu air tambak & irigasi).

### 6.3 Payload JSON Strategis (`EWS_10DAY_STRATEGIC_ALERT_latest.json` — `schema_version: 2.0.0`)
Merangkum ringkasan eksekutif 10 hari ke depan (~12 KB) yang secara *default* beroperasi pada mode **`WEATHER_PHYSICS_AND_REALTIME_ANCHOR`** (`awq_ml_used_for_alerts: false`; opsi *legacy* tersedia via `--use-awq-ml`):
- `schema_version` (`2.0.0`), `ews_mode`, `awq_ml_used_for_alerts`, `do_anchor_source`, `realtime_anchor_health` (audit QA/QC Hari-0 `AWQ1–3`), `generated_at`, `horizon_days` (`10`), `overall_10day_peak_status`, `critical_dates`, `siaga_dates`.
- `strategic_early_harvest_window` & `strategic_harvest_advisory`: rekomendasi jendela panen dini / parsial udang-ikan yang dievaluasi khusus dari skenario akuakultur (`S1–S4`, `S8`, `S9`) agar tidak tercampur dengan stres panas ternak (`S7`).
- `logistics_10day_procurement_per_ha`: total estimasi pengadaan 10 hari per hektare tambak (`total_extra_solar_fuel_liters_per_ha`, `total_dolomite_lime_kg_per_ha`, `recommended_probiotic_molasses_kg_per_ha`).
- `daily_strategic_matrix`: array lengkap 10 hari (selaras dengan berkas CSV matriks; tanggal target selalu mengikuti prakiraan cuaca DAS 10 hari terbaru dan fase bulan astronomis `moon_phase_day`).

---

## BAB 7 — Domain 7: Iklim Sub-Seasonal Resolusi Tinggi 1 km (`Weather_S2S/`)

- **Subsistem Penghasil:** `S2S-PKLG/S2S_System/S2S_Operational/main_operational.py --vars all` (dijalankan sekuensial pasca-pulling via `run_s2s_daily.sh`)
- **Jadwal Update:** Harian pukul **`01:00 WIB`** (akselerasi GPU NVIDIA A100 MIG, *downscaling* SRDRN + *bias correction* Multi-GCM)
- **Resolusi Spasial:** Grid **`60 × 60`** (~0,92 km / ~1 km) mencakup `[-7,27°, -6,78°]` LS × `[109,41°, 109,90°]` BT + ekstraksi titik 4 stasiun
- **Resolusi & Horizon Temporal:** Harian, **34 hari ke depan (`step 1` s.d. `step 34`)**
- **Anggota Multi-GCM (`model`, 4 nilai):** `ECMWF`, `JMA`, `KMA`, dan `ALL` (komposit Multi-Model Ensemble).

### 7.1 Arsitektur 5 Artefak Per Variabel + 2 Ringkasan Lintas-Variabel (Total 42 Artefak)

Setiap subfolder variabel (`D2M/`, `Precip/`, `RH/`, `SSRD/`, `Tavg/`, `Tmax/`, `Tmin/`, `Wind/`) menyimpan **5 artefak baku** ditambah **2 berkas ringkasan gabungan** di root `Output/Weather_S2S/`:
1. **`<var>_operational.zarr`**: *Zarr v2 store* untuk tanggal inisialisasi terbaru (*overwrite* harian, `time=1`) — optimal untuk render peta raster harian tercepat.
2. **`<var>_master_compiled.zarr`**: *Zarr v2 store* kompilasi historis operasional (*idempotent append* sepanjang dimensi `time`) — optimal untuk verifikasi dan evaluasi arsip.
3. **`s2s_<var>_stations.csv`**: Ekstraksi titik **harian** pada 4 lokasi stasiun × 4 model (`ECMWF`, `JMA`, `KMA`, `ALL`) × 34 *lead time* = **544 baris**.
4. **`s2s_<var>_stations_weekly.csv`**: Agregasi **Mingguan (`W1`–`W5`)** = 4 lokasi × 4 model × 5 minggu = **80 baris** (`W1`: H1–7, `W2`: H8–14, `W3`: H15–21, `W4`: H22–28, `W5`: H29–34).
5. **`s2s_<var>_stations_dasarian.csv`**: Agregasi **Dasarian Kalender BMKG** (Tgl 1–10 = Dasarian I, Tgl 11–20 = Dasarian II, Tgl 21–akhir bulan = Dasarian III, mis. `2026-10_D3`, `2026-11_D1`, `2026-11_D2`, `2026-11_D3` = **48–64 baris**), lengkap dengan penanda `Days_Count`, `Calendar_Days`, dan `Is_Partial`.
6. **`Output/Weather_S2S/s2s_all_vars_weekly.csv`** (**45 kolom**, 80 baris) & **`Output/Weather_S2S/s2s_all_vars_dasarian.csv`** (**46 kolom**, 48–64 baris): Ringkasan gabungan seluruh 8 variabel iklim dalam satu tabel *wide* siap konsumsi dashboard/API.

### 7.2 Katalog 8 Variabel Iklim S2S & Rentang Fisik Aktual

| Folder | Kode Variabel | Deskripsi Parameter | Satuan Aktual | Rentang Sampel Stasiun | Metode Produksi |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `Precip/` | `precip` | Curah hujan harian (*total precipitation*) | **`mm/hari`** | `0,30 – 62,03` | Downscaling SRDRN GPU + 7 kelas probabilitas hujan |
| `Tavg/` | `t2m` | Suhu udara rata-rata harian 2 m | **`°C`** | `26,11 – 26,46` | Downscaling SRDRN GPU |
| `Tmax/` | `mx2t` | Suhu udara maksimum harian 2 m | **`°C`** | `32,32 – 33,28` | Downscaling SRDRN GPU |
| `Tmin/` | `mn2t` | Suhu udara minimum harian 2 m | **`°C`** | `21,99 – 23,34` | Downscaling SRDRN GPU |
| `D2M/` | `d2m` | Suhu titik embun harian 2 m (*dew point*) | **`°C`** | `21,68 – 23,29` | Downscaling SRDRN GPU |
| `RH/` | `rh` | Kelembapan relatif harian 2 m | **`%`** | `75,98 – 82,84` | Derivasi termodinamika **August-Roche-Magnus** dari `Tavg` & `D2M` |
| `SSRD/` | `srds` | Radiasi surya permukaan (*downward solar irradiance*) | **`W/m²`** | `165,00 – 225,42` | Downscaling SRDRN GPU *(konversi ke `MJ/m²/hari` = × `0,0864`)* |
| `Wind/` | `wind` | Kecepatan angin permukaan harian | **`m/s`** | `0,16 – 1,20` | Downscaling SRDRN GPU |

### 7.3 Spesifikasi Teknis Array 5D pada Zarr Store (`zarr_format: 2`)

- **Kompresi & Penyimpanan:** `blosc` (`lz4`, `clevel=5`, `shuffle=1`), *consolidated metadata* (`.zmetadata`), format Zarr v2 yang ditulis menggunakan Zarr library v3 (`zarr>=3.0.0`, `numcodecs>=0.15.0`) + `xarray>=2025`.
- **Koordinat:**
  - `time`: `(T,)` `int64` (`days since <init_date>`) — tanggal inisialisasi (*init time*)
  - `model`: `(4,)` `<U16` (`['ECMWF', 'JMA', 'KMA', 'ALL']`)
  - `step`: `(34,)` `int64` (`1` s.d. `34` hari *lead time*)
  - `lat`: `(60,)` `float64` (`-7,27` s.d. `-6,78`)
  - `lon`: `(60,)` `float64` (`109,41` s.d. `109,90`)
  - `valid_time`: `(T, 34)` `datetime64[ns]` *(tersedia pada 7 variabel SRDRN; khusus `RH` derivasi memakai `time + step` tanpa array `valid_time` eksplisit)*
- **Variabel Statistik Ansambel 5D — dimensi `(time, model, step, lat, lon)`, `dtype float32`, `chunks (1, 4, 34, 60, 60)`:**
  - Tersedia di **semua 8 variabel:** `mean`, `std`, `min`, `max`, `median`.
  - **Tambahan 7 Kanal Probabilitas Intensitas Hujan (khusus `Precip`, skala `0,0 – 1,0` atau fraksi probabilitas ansambel):**
    - `prob_0_1`: Hujan sangat ringan / tidak hujan (`0 – 1 mm/hari`)
    - `prob_1_2.5`: Gerimis / sangat ringan (`1 – 2,5 mm/hari`)
    - `prob_2.5_10`: Hujan ringan (`2,5 – 10 mm/hari`)
    - `prob_10_20`: Hujan ringan–sedang (`10 – 20 mm/hari`)
    - `prob_20_50`: Hujan sedang (`20 – 50 mm/hari`)
    - `prob_50_100`: Hujan lebat (`50 – 100 mm/hari`)
    - `prob_100`: Hujan sangat lebat / ekstrem (`≥ 100 mm/hari`)

### 7.4 Skema CSV Titik Stasiun (Harian, Mingguan, Dasarian BMKG & Gabungan)

1. **Harian (`s2s_<var>_stations.csv` — 544 baris):**
   - **7 Variabel Non-Hujan (13 kolom):** `Lokasi`, `GCM`, `Target_Lon`, `Target_Lat`, `Step`, `Valid_Date`, `Grid_Lat`, `Grid_Lon`, `Mean`, `Std`, `Min`, `Max`, `Median`.
   - **Khusus `s2s_precip_stations.csv` (20 kolom):** ke-13 kolom di atas + `prob_0_1`, `prob_1_2.5`, `prob_2.5_10`, `prob_10_20`, `prob_20_50`, `prob_50_100`, `prob_100`.
2. **Mingguan (`s2s_<var>_stations_weekly.csv`) & Dasarian Kalender BMKG (`s2s_<var>_stations_dasarian.csv`):**
   - **Identitas & Metadata Periode (18 kolom):** `Init_Date`, `Lokasi`, `GCM`, `Target_Lon`, `Target_Lat`, `Grid_Lat`, `Grid_Lon`, `Period_Type` (`WEEKLY`/`DASARIAN`), `Period_Seq` (`W1..W5` / `D1..D4`), `Period_Bin` (`W1..W5` / `YYYY-MM_D1..D3`), `Period_Label`, `Lead_Start`, `Lead_End`, `Start_Date`, `End_Date`, `Days_Count`, `Calendar_Days`, `Is_Partial`.
   - **Variabel Non-Akumulatif (28 kolom; `SSRD` 30 kolom):** `Unit`, `Period_Mean`, `Period_Median`, `Period_Min`, `Period_Max`, `Temporal_Std`, `Ensemble_Std_Mean`, `Ensemble_Min`, `Ensemble_Max`, `GCM_Spread_Std` *(khusus `SSRD` ditambah `Daily_Mean_MJ_m2` & `Total_Energy_MJ_m2`)*.
   - **Khusus `Precip` (42 kolom mingguan / 43 kolom dasarian):** `Total_Precip_mm`, `Total_Precip_Median_mm`, `Total_Precip_Min_mm`, `Total_Precip_Max_mm`, `Total_Precip_Std_mm`, `Daily_Mean_mm`, `Daily_Std_mm`, `Peak_Day_mm`, `Peak_Day_Date`, `Rainy_Days_ge1mm`, `Dry_Days_lt1mm`, `Wet_Days_ge10mm`, `Heavy_Rain_Days_ge20mm`, `VeryHeavy_Days_ge50mm`, **`Max_Dry_Spell_Days`** (CDD `<1 mm/hari`), **`Max_Wet_Spell_Days`** (CWD `≥1 mm/hari`), **`Max_Heavy_Wet_Spell_Days`** (`≥10 mm/hari`), `Prob_AnyDay_Rain_ge1mm`, `Prob_AnyDay_ge10mm`, `Prob_AnyDay_ge20mm`, `Prob_AnyDay_ge50mm`, `Prob_AnyDay_ge100mm`, `GCM_Spread_Std`, serta **`BMKG_Dasarian_Category`** *(khusus dasarian: `Rendah (0-50 mm)`, `Menengah (50-150 mm)`, `Tinggi (150-300 mm)`, `Sangat Tinggi (>300 mm)`)*.
3. **Ringkasan Gabungan Lintas-Variabel (`s2s_all_vars_weekly.csv` 45 kolom & `s2s_all_vars_dasarian.csv` 46 kolom):**
   - Menggabungkan metadata periode + seluruh metrik kunci `Precip` (termasuk *Dry/Wet Spell*, probabilitas ekstrem, & kategori BMKG pada dasarian) + `Tavg`, `Tmin`, `Tmax`, `D2M`, `RH`, `SSRD` (`W/m²` & `MJ/m²`), dan `Wind` dalam 1 berkas *wide* terpadu.

---

## BAB 8 — Domain 8: Outlook Kualitas Air Sub-Seasonal 1–34 Hari (`WaterQuality_S2S/`)

- **Subsistem Penghasil:** `AWQM_S2S_SYSTEM/master_orchestrator.py --daily-run`
- **Jadwal Update:** Harian pukul **`02:45 WIB`** (selesai sebelum `03:00 WIB`, pasca `WaterQuality_Forecast` & `Weather_S2S`)
- **Mekanisme *Seamless Blending*:**
  - Hari `H+1` s.d. `H+7`: 100% dari `WaterQuality_Forecast` (`Blend_Weight_S2S = 0,00`)
  - Hari `H+8`, `H+9`, `H+10`: transisi linier (`Blend_Weight_S2S = 0,25`, `0,50`, `0,75`)
  - Hari `H+11` s.d. `H+34`: 100% model respons kuantil S2S + harmonik pasang surut (`Blend_Weight_S2S = 1,00`)
- **Agregasi Periode:** **5 Minggu** (`W1`: H1–7, `W2`: H8–14, `W3`: H15–21, `W4`: H22–28, `W5`: H29–34) dan **3 Dasarian** (`D1`: H1–10, `D2`: H11–20, `D3`: H21–34).

### 8.1 Struktur 3 Lapisan Output (9 Berkas `*_latest.*`)

| Lapisan | Nama Berkas di `Output/WaterQuality_S2S/` | Granularitas & Volume | Skema Kolom / Struktur Utama |
| :---: | :--- | :--- | :--- |
| **Layer 1** | `AWQ_S2S_WEEKLY_OUTLOOK_latest.csv` | 5 minggu × 28 pasangan = **140 baris**, 29 kolom | `Init_Date`, `Generated_At`, `Period_Type`, `Period_Bin`, `Lead_Start`, `Lead_End`, `Start_Date`, `End_Date`, `Station`, `Variable`, `Unit`, `Predictability_Tier`, `P10`, `P25`, `Median_P50`, `Mean`, `P75`, `P90`, `Period_Extreme_Risk_Val`, `Climatology_Mean`, `Anomaly`, `Anomaly_Category`, `Prob_Normal`, `Prob_Waspada`, `Prob_Siaga`, `Prob_Kritis`, `Dominant_Status`, `GCM_Agreement_Pct`, `Skill_Confidence` |
| **Layer 1** | `AWQ_S2S_DASARIAN_OUTLOOK_latest.csv` | 3 dasarian × 28 pasangan = **84 baris**, 29 kolom | Skema 29 kolom identik dengan *Weekly Outlook* (`Period_Type = DASARIAN`, `Period_Bin = D1–D3`) |
| **Layer 2** | `AWQ_S2S_DAILY_AWQ1_latest.csv`, `AWQ_S2S_DAILY_AWQ2_latest.csv`, `AWQ_S2S_DAILY_AWQ3_latest.csv` | Harian H1–H34 per stasiun (`GCM = ALL`), 20 kolom | `Init_Date`, `Valid_Date`, `Lead_Day`, `Week_Bin`, `Dasarian_Bin`, `Station`, `Variable`, `Unit`, `Predictability_Tier`, `GCM`, `Source_Blend`, `Blend_Weight_S2S`, `P10`, `P25`, `Median_P50`, `Mean`, `P75`, `P90`, `Climatology_Mean`, `Physical_Clip_Applied` |
| **Layer 2** | `AWQ_S2S_DAILY_ALL_latest.parquet` | Harian H1–H34 seluruh stasiun & seluruh GCM (`ECMWF`, `JMA`, `KMA`, `ALL`) | Format Apache Parquet 20 kolom (optimal untuk *analytics* cepat & *data lake*) |
| **Layer 3** | `EWS_S2S_WEEKLY_MATRIX_latest.csv` & `EWS_S2S_DASARIAN_MATRIX_latest.csv` | 5 baris (mingguan) / 3 baris (dasarian), **33 kolom** | Status & kode warna, akumulasi hujan DAS Barat/Timur, `Prob_Heavy_Rain_AnyDay_ge20mm`, `Spring_Tide_Peak_Index`, `Coastal_THI_Max`, proyeksi median `AWQ1_DO`/`Salinitas`/`AWQ2_EC`, probabilitas Siaga+ untuk **9 skenario `S1–S9`**, estimasi anggaran solar & dolomit (`P50` & `P90` per ha), `GCM_Agreement_Pct`, `Skill_Confidence` |
| **Layer 3** | `EWS_S2S_OUTLOOK_latest.json` | JSON (`schema_version: 2.0.0`) | `ews_mode` (`S2S_CLIMATE_TIDAL_PHYSICS` *default*, terlepas dari model ML kuantil AWQ; opsi `--use-awq-ml` tersedia), `awq_ml_used_for_alerts`, `realtime_anchor_health`, `s2s_init_date`, `forecast_10d_base_date`, `alignment_mode`, `overall_s2s_outlook_status`, `high_risk_weeks`, `high_risk_dasarians`, `gcm_consensus_score_pct`, `station_summaries` (`AWQ1–3` termasuk status kesehatan sensor real-time), `sectoral_cycle_advisories` (akuakultur, padi pesisir, peternakan, estuari), `logistics_34day_budget_per_ha` (solar, dolomit, probiotik/molase), `weekly_risk_matrix`, `dasarian_risk_matrix` |

### 8.2 Klasifikasi *Predictability Tier* & Ambang Batas EWS 10 Parameter Kualitas Air

Sistem menetapkan 3 tingkat prediktabilitas sub-seasonal dan 4 level peringatan (`NORMAL`/Hijau, `WASPADA`/Kuning, `SIAGA`/Oranye, `AWAS/KRITIS`/Merah):

| Parameter Kualitas Air | Satuan | *Predictability Tier* | Batas Fisik (*Clip*) | Ambang `WASPADA` | Ambang `SIAGA` | Ambang `KRITIS` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `Pasang Surut` | `cm` | `Tier_1_Numeric` | `-200 s.d. 200` | `≥ 25` | `≥ 40` | `≥ 55` |
| `Suhu Air` | `°C` | `Tier_1_Numeric` | `20 s.d. 40` | `< 26,0` atau `> 32,0` | `< 24,5` atau `> 33,5` | `< 23,0` atau `> 35,0` |
| `Salinitas` | `ppt` | `Tier_1_Numeric` | `0 s.d. 45` | `≤ 10,0` | `≤ 5,0` | `≤ 2,0` |
| `EC` *(default / irigasi)* | `µS/cm` | `Tier_1_Numeric` | `0 s.d. 80.000` | `≥ 1.500` *(AWQ1: `<15k/>48k`)* | `≥ 2.500` | `≥ 4.000` |
| `DO` | `mg/L` | `Tier_1_Numeric` | `0 s.d. 20` | `≤ 4,5` | `≤ 3,5` | `≤ 2,5` |
| `pH` | `pH` | `Tier_2_Range` | `4,0 s.d. 11,5` | `< 7,5` atau `> 8,8` | `< 7,2` atau `> 9,2` | `< 6,8` atau `> 9,6` |
| `Turbidity` | `NTU` | `Tier_2_Range` | `0 s.d. 5.000` | `≥ 100` | `≥ 300` | `≥ 700` |
| `TDS` | `ppm` | `Tier_2_Range` | `0 s.d. 1.000` | `≥ 700` | `≥ 850` | `≥ 950` |
| `BOD5` | `mg/L` | `Tier_3_RiskIndex` | `0 s.d. 100` | `≥ 10` | `≥ 15` | `≥ 25` |
| `COD` | `mg/L` | `Tier_3_RiskIndex` | `0 s.d. 500` | `≥ 50` | `≥ 85` | `≥ 110` |

---

## BAB 9 — Domain 9: Monitoring Harga Pangan Strategis (`FoodPrice/`)

- **Subsistem Penghasil:** `harga_pangan/scraper.py`
- **Jadwal Update:** Harian pukul **`08:00 WIB`** (menunggu publikasi input harga pasar pagi)
- **Sumber Data Resmi:**
  1. **SIPOKMAS Kota Pekalongan** (`https://sipokmas.pekalongankota.go.id/`, `tingkat = kota`) — mencakup rata-rata kota dan rincian **3 pasar tradisional**: **Pasar Banjarsari**, **Pasar Banyurip**, dan **Pasar Grogolan**.
  2. **Dinas Ketahanan Pangan & Pertanian Kab. Pekalongan** (`https://dishanpanpekalongankab.org/data-pangan/`, `tingkat = provinsi`).

### 9.1 Daftar Berkas & Skema 6 Kolom

| Nama Berkas | Jumlah Baris | Cakupan | Skema Kolom (6 Kolom) |
| :--- | :---: | :--- | :--- |
| `harga_pangan.csv` | **30 baris** | 20 komoditas agregat `kota` + 10 komoditas referensi `provinsi` | `tanggal_update`, `komoditas/barang`, `satuan`, `harga` (IDR numerik), `sumber`, `tingkat` |
| `harga_pangan_detail_pasar.csv` | **90 baris** | 30 baris agregat + 60 baris rincian per pasar (20 komoditas × 3 pasar Kota Pekalongan) | Skema 6 kolom identik (kolom `komoditas/barang` dan `sumber` mencantumkan nama pasar terkait) |

### 9.2 Katalog Komoditas Terpantau
- **Tingkat Kota Pekalongan (20 komoditas):** Beras Premium (`1 kg`), Beras Medium Mangga (`1 kg`), Gula Pasir Kristal Putih (`1 kg`), Minyak Curah (`1 L`), Minyak Goreng Kemasan Premium (`1 L`), Minyak Kita (`1 L`), Daging Sapi Murni Has Luar (`1 kg`), Daging Ayam Ras (`1 kg`), Daging Ayam Kampung (`1 kg`), Telur Ayam Ras (`1 kg`), Telur Ayam Kampung (`1 kg` / per 21 butir), Susu Bubuk Indomilk Coklat (`400 g`), Susu Bubuk Dancow FC (`400 g`), SKM Bendera Coklat (`385 g`), SKM Indomilk Plain (`385 g`), Susu Balita SGM 5+ (`400 g`), Jagung Pipilan Kering (`1 kg`), Tepung Terigu Segitiga Biru (`1 kg`), Tepung Terigu Protein Sedang (`1 kg`), Tepung Terigu Protein Rendah (`1 kg`).
- **Tingkat Provinsi / Referensi Kab. Pekalongan (10 komoditas):** Beras Medium, Beras Premium, Cabai Merah Keriting, Cabai Rawit, Telur Ayam Ras, Minyak Goreng Curah, Minyak Goreng Kemasan, Gula Pasir, Daging Sapi, Daging Ayam (seluruhnya per `1 kg`).

---

## BAB 10 — Panduan Konsumsi Data, Integrasi API & Catatan Teknis Penting

### 10.1 Contoh Snippet Pembacaan Data (Python — Backend / GIS / Analytics)

```python
import json
import pandas as pd
import xarray as xr

OUT = "/raid/AFQ_CIS_Automation/CIS_Pekalongan/Output"

# 1. Membaca observasi real-time 5-menitan & status sensor
aws1 = pd.read_csv(f"{OUT}/Weather_RealTime/AWS1.csv", parse_dates=["Waktu (WIB)"])
rt_status = json.loads(open(f"{OUT}/Weather_RealTime/realtime_status.json", encoding="utf-8").read())

# 2. Membaca peringatan dini taktis (24 jam) & strategis (10 hari)
ews_24h = json.loads(open(f"{OUT}/WaterQuality_Nowcast/EWS_REALTIME_ALERT_latest.json", encoding="utf-8").read())
ews_10d = json.loads(open(f"{OUT}/WaterQuality_Forecast/EWS_10DAY_STRATEGIC_ALERT_latest.json", encoding="utf-8").read())

# 3. Membaca grid spasial S2S 1 km (60x60) menggunakan xarray + zarr>=3.0
ds_precip = xr.open_zarr(f"{OUT}/Weather_S2S/Precip/precip_operational.zarr", consolidated=True)
rain_all_step1 = ds_precip["mean"].sel(model="ALL", step=1).isel(time=-1)  # array 2D (60, 60) mm/hari
prob_heavy_step1 = ds_precip["prob_50_100"].sel(model="ALL", step=1).isel(time=-1)

# 4. Membaca outlook S2S kualitas air (mingguan & JSON)
awq_s2s_weekly = pd.read_csv(f"{OUT}/WaterQuality_S2S/AWQ_S2S_WEEKLY_OUTLOOK_latest.csv")
ews_s2s = json.loads(open(f"{OUT}/WaterQuality_S2S/EWS_S2S_OUTLOOK_latest.json", encoding="utf-8").read())
```

### 10.2 Daftar *Edge-Case* & Catatan Penting untuk Tim Integrator

| No | Area | Temuan Aktual pada Output | Rekomendasi Penanganan pada API / Dashboard |
| :-: | :--- | :--- | :--- |
| 1 | `realtime_status.json` | Kunci timestamp aktual bernama **`"last_ retrieved_at"`** (ada spasi setelah `last_`). | Gunakan *fallback* `data.get("last_ retrieved_at") or data.get("last_retrieved_at")`. |
| 2 | `WaterQuality_Forecast/` | Tersedia pasangan berkas identik `EC_uS-cm` (ASCII) dan `EC_µS-cm` (UTF-8). | Prioritaskan membaca varian ASCII (`EC_uS-cm`) dan dedup saat pemindaian direktori. |
| 3 | `Weather_S2S/` Zarr | Atribut `.zattrs["domain"]` bertuliskan `50x50`, tetapi bentuk array aktual **`60×60`**. | Selalu ambil ukuran raster dari `ds.sizes["lat"], ds.sizes["lon"]` dan nilai koordinat aktual. |
| 4 | `Weather_S2S/RH/` Zarr | Tidak memiliki array koordinat `valid_time` (berbeda dari 7 variabel SRDRN lainnya). | Hitung `valid_time = time + pd.to_timedelta(step, unit="D")` secara dinamis. |
| 5 | `Weather_S2S/SSRD/` | Satuan asli output adalah **`W/m²`** (iradiansi rata-rata harian). | Kalikan dengan **`0,0864`** apabila aplikasi hilir membutuhkan `MJ/m²/hari`. |
| 6 | Sensor `TDS (ppm)` | Sensor lapangan ZCRA mengalami saturasi perangkat keras pada **`1.000 ppm`**. | Gunakan `EC (µS/cm)` dan `Salinitas (ppt)` sebagai indikator primer intrusi air payau/asin. |
| 7 | Versi Pustaka Zarr | Zarr store ditulis dalam `zarr_format=2` memakai Zarr v3 (`zarr>=3.0.0`, `xarray>=2025`). | Pastikan lingkungan pembaca API/GIS memakai `xarray>=2025.1.0`, `zarr>=3.0.0`, dan `numcodecs>=0.15.0`. |
| 8 | Stale Sensor Detection | Pada *snapshot* observasi, `window_end_wib` tiap AWQ/AWS dapat berbeda bila salah satu sensor sedang *maintenance*. | Selalu tampilkan timestamp `window_end_wib` per stasiun di UI, jangan hanya memakai `last_ retrieved_at` global. |
| 9 | Mode EWS Terlepas dari ML AWQ | Mulai v3.0 (24j) & v2.0 (10-hari/S2S), seluruh EWS berjalan dengan `awq_ml_used_for_alerts: false`. Nilai parameter seperti `COD_max_est_mg_L` atau `S_COD` dapat bernilai `null` saat probe lapangan `SENSOR_FAULT`/`STALE_OFFLINE`. | Tampilkan lencana kesehatan sensor dari `awq_telemetry_health` / `realtime_anchor_health` di UI, tangani nilai `null` secara anggun (tampilkan *"Sensor Bermasalah"*), dan jadikan berkas prediksi ML (`NOWCAST_*.csv` / `FORECAST_*.csv`) sebagai grafik referensi eksperimental terpisah. |

### 10.3 Ringkasan Kebijakan Pembaruan & Retensi
- **Mode *Overwrite* Terbaru (`*_latest.*`, `AWS*.csv`, `AWQ*.csv`, `*_operational.zarr`, `harga_pangan*.csv`):** Ukuran disk tetap terkendali dan *path* konstan untuk integrasi API.
- **Mode *Append* Historis (`*_master_compiled.zarr` & `AWQM_S2S_SYSTEM/_archive/`):** Menyimpan rekam jejak multi-hari secara *idempotent* untuk keperluan verifikasi ilmiah dan audit.
- **Rotasi Log & Pembersihan Otomatis:** Dijalankan setiap hari Minggu pukul `00:15 WIB` (`housekeeping.py --retention-days 365`, retensi log tahunan 365 hari, serta pembersihan berkas sementara `*.idx`, `*.tmp`, `*.part`).
