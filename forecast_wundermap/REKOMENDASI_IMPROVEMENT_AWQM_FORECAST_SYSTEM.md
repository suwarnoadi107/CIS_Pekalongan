# Analisis Sinergi `forecast_wundermap` + `ANALYZE_CH_AWQ` & Rekomendasi Improvement untuk `AWQM_FORECAST_SYSTEM`

Dokumen ini menyajikan analisis mendalam terhadap keterkaitan antara:
1. **[`forecast_wundermap`](../forecast_wundermap)**: Sistem penarikan data prakiraan cuaca 10–15 hari ke depan (Daily & 240-Hour Hourly Forecast) dari Weather Underground untuk 4 stasiun AWS DAS Pekalongan (`IPEKAL5` Krapyak, `IPEKAL6` Jeruksari, `IPEKAL7` Jolotigo, `IPEKAL8` Simego).
2. **[`ANALYZE_CH_AWQ`](../ANALYZE_CH_AWQ)**: Hasil riset empiris hidrologi DAS Kali Pekalongan & pesisir (Matriks 48 kombinasi lag time AWS $\rightarrow$ AWQ, kopling antar-stasiun AWQ $\leftrightarrow$ AWQ, titik kritis durasi hujan $\ge 4\text{ jam}$, superposisi hujan multi-lokasi, dan 9 skenario rumus matematis EWS).
3. **[`AWQM_FORECAST_SYSTEM`](../AWQM_FORECAST_SYSTEM)**: Sistem operasional peramalan kualitas air 10 hari ke depan ($t+1 \dots t+10$) berbasis Machine Learning Multi-Horizon, Copernicus Marine (CMEMS), dan 4-Way Bias Correction Tournament.

---

## 1. Diagnosis Kesenjangan Utama (*Key Bottlenecks*) pada `AWQM_FORECAST_SYSTEM` Saat Ini

Berdasarkan bedah kode pada [`AWQM_FORECAST_SYSTEM/AWQM_FORECAST/config.py`](../AWQM_FORECAST_SYSTEM/AWQM_FORECAST/config.py), [`data_preparation.py`](../AWQM_FORECAST_SYSTEM/AWQM_FORECAST/data_preparation.py), [`data_preprocessing.py`](../AWQM_FORECAST_SYSTEM/AWQM_FORECAST/data_preprocessing.py), dan [`forecast.py`](../AWQM_FORECAST_SYSTEM/AWQM_FORECAST/forecast.py), ditemukan **6 celah kritis** yang membatasi akurasi sistem (terutama pada *lead time* $t+4 \dots t+10$ di mana nilai $R^2_{\text{test}}$ saat ini turun menjadi negatif):

| No | Aspek pada `AWQM_FORECAST_SYSTEM` Saat Ini | Kesenjangan Terhadap Temuan [`ANALYZE_CH_AWQ`](../ANALYZE_CH_AWQ) | Solusi dari [`forecast_wundermap`](../forecast_wundermap) & [`ANALYZE_CH_AWQ`](../ANALYZE_CH_AWQ) |
| :-: | :--- | :--- | :--- |
| **1** | **Tidak Ada Fitur Cuaca Masa Depan (*Zero Future Weather Covariates*)**: Saat memprediksi $y_{t+1} \dots y_{t+10}$, model hanya diberi input cuaca masa lalu ($\mathbf{X}_t, \mathbf{X}_{t-1} \dots \mathbf{X}_{t-10}$). Model "buta" terhadap hujan yang akan turun besok hingga H+10. | Di `ANALYZE_CH_AWQ`, curah hujan adalah penggerak utama anoksia ($DO \to 0.0\text{ mg/L}$) dan syok salinitas ($\Delta S = -6.18\text{ ppt}$) dengan lag $10\text{--}16\text{ jam}$ (< 1 hari). Tanpa prediksi hujan $t+k$, model ML mustahil memprediksi kejatuhan DO pada $t+4 \dots t+10$. | Integrasikan output CSV dari **`forecast_wundermap`** (`qpf_mm`, `precip_chance_pct`, `temp_high_c`, `wind_speed_kmh`) pada horizon $t+1 \dots t+10$ sebagai *Known Future Covariates* ($\mathbf{W}_{t+k}$)! |
| **2** | **Buta terhadap Stasiun Hulu (`IPEKAL7` Jolotigo & `IPEKAL8` Simego)**: `STATION_PAIRS` di `config.py` hanya memetakan `AWQ1/AWQ2 -> AWS2 (IPEKAL6)` dan `AWQ3 -> AWS1 (IPEKAL5)`. | `ANALYZE_CH_AWQ` membuktikan bahwa banjir organik terparah di tambak `AWQ2` ($BOD_5 = 28.02\text{ mg/L}, DO = 0.00\text{ mg/L}$) dipicu oleh hujan ekstrem di **Hulu `IPEKAL7` (+236m) & `IPEKAL8` (+476m)** serta efek **Superposisi Hulu + Pesisir ($\Phi_{\text{multi}} = 1.65$)**! | Masukkan keempat stasiun (`IPEKAL5`, `IPEKAL6`, `IPEKAL7`, `IPEKAL8`) dari `forecast_wundermap` ke dalam matriks fitur setiap stasiun AWQ dengan rumus bobot spasial $L_{\text{multi}}$. |
| **3** | **Kehilangan Informasi Sub-Harian (*Intraday Aggregation Loss*)**: Data cuaca di `AWQM_FORECAST_SYSTEM` diagregasi menjadi total harian (`mm/hari`), sehingga hujan $30\text{ mm}$ dalam $1\text{ jam}$ dianggap sama dengan gerimis $30\text{ mm}$ sepanjang $15\text{ jam}$. | `ANALYZE_CH_AWQ` menemukan **Titik Kritis Non-Linear (*Tipping Point*) Durasi Hujan $D_{\text{rain}} \ge 4\text{ jam}$** dan pengaruh **Intensitas Puncak Jam-jaman ($I_{\text{peak}}$)** yang menentukan waktu tiba gelombang polutan ($T_{\text{EWS}} = T_{\text{base}} - 0.26\sqrt{I_{\text{peak}}} - 2$). | Gunakan `hourly_forecast_all_stations.csv` (240 jam) dari `forecast_wundermap` untuk mengekstrak fitur harian baru: **`I_peak_mm_h`**, **`D_rain_hours`** ($\ge 1\text{ mm/jam}$), dan **`photosynthetic_blackout_flag`**! |
| **4** | **Isolasi Antar-Stasiun Kualitas Air (Tidak Ada Fitur Lintas AWQ)**: Model `AWQ1`, `AWQ2`, dan `AWQ3` dilatih dan diprediksi secara terpisah (sendiri-sendiri). | `ANALYZE_CH_AWQ` membuktikan kopling hidrodinamika kuat: **`AWQ1` (Laut) $\leftrightarrow$ `AWQ2` (Tambak)** ($r = +0.624$ pada DO, dan `AWQ1` mendahului `AWQ2` $3\text{ jam}$ untuk $BOD_5/COD$), serta propagasi salinitas Barat $\rightarrow$ Timur (`AWQ1` $\rightarrow$ `AWQ3`). | Tambahkan fitur *Cross-Station Spatial Lag* (`AWQ1_DO_lag1`, `AWQ1_BOD5_lag1`, `gradient_Sal_AWQ1_AWQ2`) ke dalam `data_preprocessing.py`. |
| **5** | **Aturan Fisika-Kimia $BOD_5 / COD$ Kurang Spesifik terhadap Karakter Limbah Batik Pekalongan**: Saat ini `main.py` memotong $BOD_5 \le 0.40 \times COD$ dan `data_preprocessing.py` membatasi rasio di $[0.05, 0.50]$. | `ANALYZE_CH_AWQ` menemukan sidik jari limbah kimia batik rekalsitran di DAS Pekalongan memiliki rasio konstan **$COD / BOD_5 \approx 6.60\text{--}6.74$** ($r = +1.00$), atau $BOD_5 / COD \approx \mathbf{0.148\text{--}0.151}$, serta hubungan erat pH + DO rendah dengan lonjakan gas racun **$H_2S$ bebas**. | Perbaiki fitur rasio dan konstrain post-processing sesuai rasio empiris DAS Pekalongan ($COD \approx 6.73 \times BOD_5$) serta tambahkan indeks risiko toksisitas $H_2S$ ($f_{H_2S}$). |
| **6** | **Belum Ada Modul *Sub-Daily Nowcasting & Early Warning System (EWS)* Multi-Sektor**: Output `AWQM_FORECAST_SYSTEM` saat ini murni tabel angka harian ($t+1 \dots t+10$) tanpa status peringatan dini jam-jaman maupun rekomendasi aksi mitigasi. | `ANALYZE_CH_AWQ` telah merumuskan **9 Skenario EWS Lengkap** (kapan harus menutup pintu intake tambak pada jam ke-$X$, berapa liter solar genset yang harus disiapkan, dosis kapur dolomit $\text{kg/ha}$, rasio puasa pakan $FRR\%$, pompa sawah, dan kipas kandang $THI$). | Bangun **Stage 7 (`AWQM_EWS_ENGINE`)** di `AWQM_FORECAST_SYSTEM` yang menggabungkan prediksi `forecast_wundermap` (240 jam) + rumus 9 skenario `ANALYZE_CH_AWQ` + prediksi ML harian! |

---

## 2. Arsitektur Baru yang Direkomendasikan untuk `AWQM_FORECAST_SYSTEM` (v2.0)

```mermaid
flowchart TD
    subgraph S0["[BARU] Forecast Exogenous Ingestion (forecast_wundermap)"]
        WU["Wunderground API\n(IPEKAL5, IPEKAL6, IPEKAL7, IPEKAL8)"] --> FW["fetch_wunderground_forecast.py\n(10-Day Daily & 240-Hour Hourly CSV)"]
        FW --> FEAT_WU["Ekstraksi Fitur Masa Depan (t+1..t+10):\n- R_tot, I_peak, D_rain (>=4h)\n- L_multi & Phi_multi (Hulu + Pesisir)\n- THI Ternak & Durasi Mendung"]
    end

    subgraph S1_S2["Stage 1 & 2: Ingestion, 6-Stage QC & Enhanced Preprocessing"]
        OBS["Observasi ZCRA\n(AWQ 1-3 & AWS 5-8)"] --> QC["6-Stage QC"]
        CMEMS["Copernicus Marine\n(Physics, Bio, Carbon, Tide)"] --> QC
        QC --> PREP["Enhanced data_preprocessing.py:\n1. Historical Lags (t-1..t-10)\n2. Cross-Station AWQ1<->AWQ2<->AWQ3\n3. Hulu-Hilir Weighted Rain (IPEKAL 5-8)\n4. Future Weather Covariates (t+k)"]
        FEAT_WU --> PREP
    end

    subgraph S3_S5["Stage 3, 4, 5: Multi-Horizon ML & Bias Correction"]
        PREP --> ML["Direct Multi-Lead ML (t+1..t+10)\n$\hat{y}_{t+k} = f_k(X_t, W_{t+1..t+k})$"]
        ML --> CORR["4-Way Bias Correction Tournament\n(Direct, Error, Champion, Passthrough)"]
    end

    subgraph S6_S7["Stage 6 & [BARU] Stage 7: Operational Forecast & 9-Scenario EWS"]
        CORR --> FC["10-Day Water Quality Forecast\n(AWQ1, AWQ2, AWQ3)"]
        FEAT_WU --> EWS["[BARU] AWQM_EWS_ENGINE (Sub-Daily 240h & 10d)\n9 Skenario Mitigasi Multi-Sektor:\n- Jam Tutup Intake Tambak (T_EWS)\n- Estimasi DO_min, COD_max, Fraksi H2S\n- Kebutuhan Solar Genset & Dosis Dolomit\n- Pompa Sawah (Rob+Hujan) & Kipas Ternak (THI)"]
        FC --> EWS
        EWS --> OUT["FORECAST_OUTPUT/ + EWS_ALERTS_JSON/CSV"]
    end
```

---

## 3. Rincian 6 Rekomendasi Improvement Teknis pada `AWQM_FORECAST_SYSTEM`

### Improvement 1: Integrasi `forecast_wundermap` sebagai *Known Future Weather Covariates* ($\mathbf{W}_{t+k}$) untuk Mengatasi $R^2$ Negatif di Horizon $t+4 \dots t+10$
* **Masalah Saat Ini:** Pada tabel evaluasi di [`DOKUMENTASI_LENGKAP_METODOLOGI_DAN_EVALUASI_AWQM_FORECAST.md`](../AWQM_FORECAST_SYSTEM/DOKUMENTASI_LENGKAP_METODOLOGI_DAN_EVALUASI_AWQM_FORECAST.md), untuk horizon $t+5 \dots t+10$, model kesulitan menebak lonjakan $BOD_5$, $COD$, atau jatuhnya $DO$ karena belum mengetahui kapan hujan akan turun di minggu depan.
* **Solusi:**
  - Saat **Training (Stage 2 & 3)** pada waktu $t$ untuk memprediksi target $y_{t+k}$, masukkan fitur cuaca aktual pada hari $t+k$ dan $t+k-1$ (sebagai representasi *forecasted weather* untuk hari target $t+k$).
  - Saat **Inferensi Operasional (Stage 6)** di [`AWQM_FORECAST/forecast.py`](../AWQM_FORECAST_SYSTEM/AWQM_FORECAST/forecast.py), ambil prediksi cuaca hari ke-$t+k$ langsung dari file [`daily_forecast_all_stations.csv`](../forecast_wundermap/daily_forecast_all_stations.csv) dan [`hourly_forecast_all_stations.csv`](../forecast_wundermap/hourly_forecast_all_stations.csv) yang dihasilkan oleh [`forecast_wundermap`](../forecast_wundermap)!
  - Fitur masa depan yang disuntikkan untuk setiap lead time $k \in \{1 \dots 10\}$:
    - `future_rain_qpf_mm` (pada $t+k$ dan akumulasi 2 hari $t+k-1 \dots t+k$)
    - `future_precip_chance_pct`
    - `future_temp_max_c`, `future_temp_min_c`
    - `future_wind_speed_kmh`, `future_cloud_cover_pct`, `future_uv_index`

---

### Improvement 2: Perluasan Konfigurasi `STATION_PAIRS` Mencakup Seluruh 4 Stasiun AWS (`IPEKAL5`, `IPEKAL6`, `IPEKAL7`, `IPEKAL8`) & Fitur Superposisi Hulu–Hilir
* **Masalah Saat Ini:** Di [`AWQM_FORECAST/config.py`](../AWQM_FORECAST_SYSTEM/AWQM_FORECAST/config.py#L27-L31):
  ```python
  STATION_PAIRS = {
      "AWQ1": {"aws": "AWS2", "marine": "MARINE_AWQ1_AWQ2.csv"},
      "AWQ2": {"aws": "AWS2", "marine": "MARINE_AWQ1_AWQ2.csv"},
      "AWQ3": {"aws": "AWS1", "marine": "MARINE_AWQ3.csv"}
  }
  ```
  Konfigurasi ini mengabaikan `IPEKAL7` (Jolotigo, +236m) dan `IPEKAL8` (Simego, +476m).
* **Solusi:**
  1. Ubah [`DataPreparation.prepare_merged_dataset()`](../AWQM_FORECAST_SYSTEM/AWQM_FORECAST/data_preparation.py#L61-L83) agar menggabungkan keempat stasiun AWS (`IPEKAL5`, `IPEKAL6`, `IPEKAL7`, `IPEKAL8`).
  2. Tambahkan fitur **Beban Hujan Efektif Gabungan ($L_{\text{multi}}$)** dan **Faktor Amplifikasi Sinergi ($\Phi_{\text{multi}}$)** dari Bab V.10 [`ANALYZE_CH_AWQ/LAPORAN_TERPADU_AWQ_AWS_DAN_METODOLOGI_EWS.md`](../ANALYZE_CH_AWQ/LAPORAN_TERPADU_AWQ_AWS_DAN_METODOLOGI_EWS.md#L343-L357) ke dalam [`data_preprocessing.py`](../AWQM_FORECAST_SYSTEM/AWQM_FORECAST/data_preprocessing.py):
     - Untuk **AWQ1 & AWQ2 (Barat)**:
       $$L_{\text{multi, Barat}} = 0.35 L_{\text{IPEKAL6}} + 0.30 L_{\text{IPEKAL7}} + 0.20 L_{\text{IPEKAL8}} + 0.15 L_{\text{IPEKAL5}}$$
     - Untuk **AWQ3 (Timur)**:
       $$L_{\text{multi, Timur}} = 0.35 L_{\text{IPEKAL5}} + 0.25 L_{\text{IPEKAL8}} + 0.25 L_{\text{IPEKAL7}} + 0.15 L_{\text{IPEKAL6}}$$
     - Di mana $L_k = 0.045 \cdot I_{\text{peak}, k} + 0.015 \cdot R_{\text{tot}, k}$.
     - Kalikan dengan faktor superposisi $\Phi_{\text{multi}} = 1.65$ apabila hujan terjadi serentak di zona **Hulu (`IPEKAL7/8`) DAN Pesisir (`IPEKAL5/6`)** (*Two-Stage Knockdown*).

---

### Improvement 3: Ekstraksi Fitur Sub-Harian (*Intraday Features*) dari `hourly_forecast_all_stations.csv`
* **Temuan Kunci di `ANALYZE_CH_AWQ`:**
  - Hujan berdurasi $1\text{--}3\text{ jam}$ hanya menurunkan $DO_{\min}$ di tambak `AWQ2` ke $2.57\text{--}2.76\text{ mg/L}$.
  - Begitu durasi hujan menembus **$D_{\text{rain}} \ge 4\text{ jam}$**, terjadi *tipping point* non-linear yang menjatuhkan $DO_{\min}$ ke **$0.26\text{--}0.66\text{ mg/L}$**!
* **Solusi:**
  Buat fungsi agregator harian dari data 240 jam di [`forecast_wundermap`](../forecast_wundermap) untuk menghasilkan 5 fitur prediktor baru per hari untuk setiap stasiun:
  1. `I_peak_mm_h`: Intensitas hujan jam-jaman tertinggi dalam hari tersebut ($\max_{h \in 1..24} \text{qpf}_h$).
  2. `D_rain_hours`: Durasi jam hujan beruntun maksimum dengan $\text{qpf}_h \ge 1.0\text{ mm/jam}$ atau `precip_chance >= 60%`.
  3. `rain_persistence_penalty`: $\max(0, \; D_{\text{rain}} - 3) \times 0.45$ (sesuai rumus penalti durasi di `ANALYZE_CH_AWQ`).
  4. `effective_sunshine_hours` ($D_{\text{sun}}$): Jumlah jam siang (07:00–17:00) dengan `Cloud_Cover_Pct < 75%` dan `UV_Index >= 2`. Jika $D_{\text{sun}} < 5\text{ jam}$, aktifkan `photosynthetic_blackout_flag = 1.0`.
  5. `daily_heat_load_thi` ($DHL$): Jumlah $\sum_{h=1}^{24} \max(0, \text{THI}_h - 79.0)$ dari `Temp_C` dan `Humidity_Pct`.

---

### Improvement 4: Penambahan Fitur Kopling Antar-Stasiun Kualitas Air (`AWQ1` $\leftrightarrow$ `AWQ2` $\leftrightarrow$ `AWQ3`)
* **Temuan Kunci di `ANALYZE_CH_AWQ`:**
  - Korelasi DO antara `AWQ1` (Laut) dan `AWQ2` (Tambak) mencapai $r = +0.624$.
  - `AWQ1` mendahului `AWQ2` sebesar $+3\text{ jam}$ untuk pergerakan polutan $BOD_5$ & $COD$ saat pasang naik.
  - `AWQ1` (Barat) mendahului `AWQ3` (Timur) sebesar $+4\text{ jam}$ untuk propagasi gelombang salinitas pantai.
* **Solusi di [`data_preprocessing.py`](../AWQM_FORECAST_SYSTEM/AWQM_FORECAST/data_preprocessing.py):**
  Saat memproses `AWQ2`, sertakan kolom observasi terkini dari `AWQ1` (`AWQ1_DO_lag1`, `AWQ1_BOD5_lag1`, `AWQ1_Salinitas_lag1`, serta selisih gradien muara-tambak `diff_DO_AWQ1_AWQ2 = AWQ1_DO - AWQ2_DO`). Hal ini juga berfungsi sebagai *fallback* otomatis (Skenario 9 di `ANALYZE_CH_AWQ`) jika sensor cuaca mengalami gangguan.

---

### Improvement 5: Kalibrasi Batas Fisika-Kimia Spesifik DAS Pekalongan & Indeks Toksisitas Gas $H_2S$
* **Temuan Kunci di `ANALYZE_CH_AWQ`:**
  - Di DAS Pekalongan, rasio limbah batik rekalsitran sangat konsisten pada **$COD / BOD_5 \approx 6.60\text{--}6.74$** (atau $BOD_5 / COD \approx 0.148\text{--}0.151$).
  - Saat $DO < 1.0\text{ mg/L}$ dan pH turun ke $6.4$ pasca hujan, fraksi gas beracun $H_2S$ tak terionisasi melonjak menjadi **$79.9\%$** ($f_{H_2S} = \frac{1}{1 + 10^{\text{pH}-7.0}}$).
* **Solusi di [`AWQM_FORECAST/main.py`](../AWQM_FORECAST_SYSTEM/AWQM_FORECAST/main.py) & [`data_preprocessing.py`](../AWQM_FORECAST_SYSTEM/AWQM_FORECAST/data_preprocessing.py):**
  1. Tambahkan fitur `h2s_un_ionized_fraction = 1.0 / (1.0 + 10.0 ** (df["pH"] - 7.0))` dan `h2s_lethality_index = h2s_un_ionized_fraction * (df["DO (mg/L)"] < 1.5)`.
  2. Pada penyelarasan akhir di [`AWQM_FORECAST/main.py`](../AWQM_FORECAST_SYSTEM/AWQM_FORECAST/main.py#L76-L87), selain membatasi batas atas $BOD_5 \le 0.40 \times COD$, tambahkan penjaga konsistensi rasio stoikiometri spesifik Pekalongan agar prediksi $COD$ dan $BOD_5$ tidak melenceng jauh dari koridor empiris $[5.5, 7.5] \times BOD_5$.

---

### Improvement 6: Pembuatan Modul Baru `AWQM_EWS_ENGINE` (Translasi Otomatis Prediksi Menjadi Keputusan Mitigasi 9 Skenario)
* **Konsep:** Menggabungkan prediksi 240 jam dari [`forecast_wundermap`](../forecast_wundermap) dan prediksi 10 hari dari [`AWQM_FORECAST`](../AWQM_FORECAST_SYSTEM/AWQM_FORECAST) ke dalam mesin aturan matematis dari Bab V & VI [`ANALYZE_CH_AWQ`](../ANALYZE_CH_AWQ/LAPORAN_TERPADU_AWQ_AWS_DAN_METODOLOGI_EWS.md).
* **Output Baru yang Dihasilkan setiap hari di `FORECAST_OUTPUT/EWS_DECISION_MATRIX_latest.csv` & `.json`:**
  1. **Jendela Waktu Tutup Pintu Intake Tambak ($T_{\text{EWS}}$):** Menghitung jam pasti kapan gelombang banjir organik dari `IPEKAL8` (Simego) / `IPEKAL7` (Jolotigo) atau *first-flush* lokal `IPEKAL5/6` akan tiba di tambak `AWQ2` dan muara `AWQ3`.
  2. **Prediksi Puncak Anoksia ($\widehat{DO}_{\min}^*$):** Menggabungkan prediksi ML dengan persamaan deterministik superposisi multi-lokasi ($\widehat{DO}_{\min,\text{multi}}$).
  3. **Rekomendasi Kuantitatif Presisi per Sektor:**
     - **Sektor Tambak (`AWQ2` & `AWQ3`):** Jam tutup pintu intake, durasi nyala kincir ($\widehat{D}_{\text{hypoxia}}$), **kebutuhan liter solar genset per hektar**, **dosis kapur dolomit ($\text{kg/ha}$)** untuk meredam syok salinitas $\widehat{\Delta S}$ & menjaga $\text{pH} \ge 7.8$ dari gas $H_2S$, serta **persentase pemangkasan pakan ($FRR\%$)**.
     - **Sektor Pertanian Padi Pesisir:** Peringatan *Compound Flooding* (hujan lebat di `forecast_wundermap` + prediksi pasang tinggi di `AWQ1/AWQ3` $> 10\text{ cm}$) dan batas waktu maksimum pengoperasian pompa pembuangan sawah ($< 24\text{ jam}$).
     - **Sektor Peternakan Pesisir (`IPEKAL5` & `IPEKAL6`):** Perhitungan profil 240 jam indeks **THI** dan **Daily Heat Load ($DHL$)** dari data jam-jaman `forecast_wundermap`, dilengkapi rekomendasi kecepatan kipas kandang ($V_{\text{fan}}$ dalam $\text{m/s}$) dan penggeseran jadwal pakan malam.

---

## 4. Peta Jalan Implementasi (*Actionable Implementation Plan*)

Jika Anda setuju untuk mengimplementasikan peningkatan ini ke dalam [`AWQM_FORECAST_SYSTEM`](../AWQM_FORECAST_SYSTEM), berikut urutan langkah eksekusi yang paling aman dan terstruktur:

1. **Langkah 1 — Konektor `forecast_wundermap` $\rightarrow$ `AWQM_FORECAST_SYSTEM`:**
   - Menambahkan modul `wunderground_connector.py` di `AWQM_MODEL_TRAINING_AUTOMATIC/_0_DATA_RETRIEVAL/` dan `AWQM_FORECAST/` yang otomatis memanggil [`fetch_wunderground_forecast.py`](./fetch_wunderground_forecast.py) dan merangkum fitur harian + sub-harian (`I_peak`, `D_rain`, `L_multi`, `Phi_multi`, `THI`, `D_sun`) untuk `IPEKAL5`, `IPEKAL6`, `IPEKAL7`, dan `IPEKAL8`.
2. **Langkah 2 — Upgrade `data_preprocessing.py` & `config.py`:**
   - Memperluas pasangan stasiun agar memuat ke-4 AWS (hulu + pesisir), menambahkan fitur kopling lintas-AWQ (`AWQ1` $\leftrightarrow$ `AWQ2` $\leftrightarrow$ `AWQ3`), serta menyuntikkan *Known Future Weather Covariates* ($\mathbf{W}_{t+k}$) dari `forecast_wundermap`.
3. **Langkah 3 — Pembuatan `AWQM_EWS_ENGINE` (`ews_decision_engine.py`):**
   - Mengodekan ke-9 rumus skenario dari `ANALYZE_CH_AWQ` agar setiap kali `master_orchestrator.py --daily-run` dijalankan, sistem tidak hanya mengeluarkan angka kualitas air 10 hari ke depan, tetapi juga mengeluarkan **Laporan Peringatan Dini Jam-Jaman (240 Jam) & Rekomendasi Tindakan Mitigasi Multi-Sektor**.
