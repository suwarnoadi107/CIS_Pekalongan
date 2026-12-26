# Panduan & Strategi Quality Control (QC) Data serta Data Cleaning AWQM

Dokumen ini berisi dokumentasi terperinci mengenai **Strategi Quality Control (QC) & Data Cleaning** yang diimplementasikan pada pipeline data Automatic Weather Station (AWS) dan Automatic Water Quality (AWQ) di repositori **AWQM_MODEL_TRAIN**.

---

## 💡 Filosofi & Pendekatan Utama

Variabel meteorologi (AWS) dan kualitas air (AWQ) memiliki sifat fisik dan dinamika spasio-temporal yang sangat unik. **Pendekatan *one-size-fits-all* akan merusak integritas data**:
- **Kasus Curah Hujan**: Berada di nilai `0.0 mm/jam` selama berhari-hari lalu tiba-tiba melonjak ke `10.0 mm` atau `50.0 mm/jam` saat badai adalah **kejadian alami (*intermittent event*) yang valid**, bukan *flatline stuck sensor* ataupun *anomaly spike*.
- **Kasus Suhu Air vs Suhu Udara**: Suhu udara bisa bervariasi cepat (fluktuasi > 5°C/jam), sedangkan suhu air laut/tambak berubah lebih perlahan karena kapasitas kalor air yang tinggi.
- **Kasus Radiasi Matahari**: Bernilai `0.0 W/m²` secara konsisten pada malam hari adalah kondisi fisik yang mutlak.

Oleh karena itu, pipeline di **AWQM_MODEL_TRAIN** menerapkan **Pembersihan Berbasis Domain Terpisah (*Domain-Aware Data Cleaning*)** melalui 6 tahapan pemrosesan.

---

## 🔄 Alur Pipeline Pembersihan Data

```text
Data Mentah (CSV) ➔ Standardisasi Skema & Grid ➔ Validasi Batas Fisik ➔ Aturan Logika Domain ➔ Deteksi Sensor Macet ➔ Filter Anomali & Spike ➔ Imputasi Cerdas ➔ Data Clean (Siap ML)
```

Seluruh aturan dikonfigurasi pada `config/rules.py` dan diatur oleh modul-modul di `src/`.

---

## 📊 Strategi Terperinci per Variabel

### 1. AWS (Automatic Weather Station) — Parameter Meteorologi

| Variabel | Karakteristik Fisik | Strategi QC & Pembersihan Khusus | Referensi Kode |
| :--- | :--- | :--- | :--- |
| **Curah Hujan (`mm/jam`)** | *Intermittent* (banyak nilai `0.0`, lonjakan mendadak saat hujan lebat). | • **Dikecualikan dari Deteksi Sensor Macet (Flatline)** via `ZERO_ALLOWED_FLATLINE`. Nilai 0 kontinu tidak di-NaN-kan.<br>• **Batas Fisik Ekstrem**: `0.0 - 300.0 mm/jam` (menampung badai pesisir tropical).<br>• Tidak menyaring lonjakan sebagai *Hampel Outlier* secara gegabah agar event hujan tidak hilang. | [rules.py:L66-L72](config/rules.py#L66-L72) |
| **Radiasi Matahari (`W/m²`)** | Siklus diurnal (puncak siang ~800–1200 W/m², nol pada malam hari). | • **Dikecualikan dari Flatline** pada malam hari.<br>• **Aturan Logika Malam Hari**: Pukul 18:00–05:00, jika terbaca noise kecil ($\le 50\text{ W/m}^2$) di-force ke `0.0`. Jika $> 50\text{ W/m}^2$ (misal sorot lampu lokal) di-NaN-kan.<br>• *Rate of Change Threshold*: Maksimal lonjakan `800 W/m²/jam`. | [validation.py:L56-L70](src/validation.py#L56-L70) |
| **Suhu Udara & Suhu Titik Embun (`°C`)** | Kontinu, bervariasi mengikuti radiasi & tutupan awan. | • **Batas Fisik**: `18.0°C - 42.0°C` (pesisir Pekalongan).<br>• **Aturan Antar-Variabel (*Cross-Variable Rule*)**: $\text{Suhu Titik Embun} \le \text{Suhu Udara} + 0.5^\circ\text{C}$. Jika lebih tinggi, data titik embun di-NaN-kan.<br>• **Pemeriksaan Range**: $\text{Suhu Min} \le \text{Suhu Maks}$.<br>• **Sensor Macet**: Di-flag jika bernilai persis konstan selama $\ge 12\text{ jam}$.<br>• *Step Jump*: Maksimal perubahan `6.0°C/jam`. | [validation.py:L72-L89](src/validation.py#L72-L89) |
| **Kelembapan (`%`)** | Tinggi di area pesisir (70–100%). | • **Batas Fisik**: `30.0% - 100.0%`.<br>• *Step Jump Threshold*: Maksimal `30%/jam`. | [rules.py:L20](config/rules.py#L20) |
| **Tekanan Udara (`hPa`)** | Sangat stabil pada permukaan laut, fluktuasi kecil. | • **Batas Fisik**: `970.0 - 1030.0 hPa`.<br>• *Step Jump Threshold*: Maksimal `10.0 hPa/jam` (perubahan drastis mengindikasikan gangguan sensor tekanan). | [rules.py:L23](config/rules.py#L23) |
| **Kecepatan Angin (`m/s`)** | Fluktuatif (angin darat/laut), sering `0.0 m/s` saat tenang. | • **Dikecualikan dari Flatline** untuk nilai `0.0 m/s`.<br>• **Batas Fisik**: `0.0 - 45.0 m/s`.<br>• *Step Jump Threshold*: Maksimal `18.0 m/s per jam`. | [rules.py:L24](config/rules.py#L24) |

---

### 2. AWQ (Automatic Water Quality) — Parameter Kualitas Air Pesisir & Tambak

| Variabel | Karakteristik Fisik | Strategi QC & Pembersihan Khusus | Referensi Kode |
| :--- | :--- | :--- | :--- |
| **Pasang Surut (`cm`)** | Sinusoidal mengikuti siklus bulan (pasut Pekalongan -60 cm s.d +100 cm, rob hingga +180 cm). | • **Batas Fisik**: `-150.0 cm s.d +200.0 cm`.<br>• **Flatline Detection Active**: Jika sensor konstan 12 jam (misal pelampung/sensor terendam lumpur/tersangkut), data di-NaN-kan. | [rules.py:L37](config/rules.py#L37) |
| **Suhu Air (`°C`)** | Perubahan termal lambat karena inersia panas air. | • **Batas Fisik**: `20.0°C - 40.0°C`.<br>• *Step Jump Threshold*: Maksimal `4.0°C/jam` (lebih ketat dari suhu udara `6.0°C`). | [rules.py:L38](config/rules.py#L38) |
| **BOD5 & COD (`mg/L`)** | Indikator beban pencemaran organik. | • **Aturan Logika Kimia Air Mutlak**: Secara definisi biologis & kimiawi, $\text{BOD}_5$ adalah bagian dari $\text{COD}$. Aturan diuji: **$\text{BOD}_5 \le \text{COD}$**. Jika $\text{BOD}_5 > \text{COD}$, data $\text{BOD}_5$ pada jam tersebut dianggap invalid dan diganti `NaN`.<br>• **Batas Fisik**: BOD5 (`0-200 mg/L`), COD (`0-800 mg/L`). | [validation.py:L92-L98](src/validation.py#L92-L98) |
| **DO / Oksigen Terlarut (`mg/L`)** | Dinamika fotosintesis tinggi (puncak siang hari di tambak, drop malam hari). | • **Batas Fisik**: `0.0 - 18.0 mg/L` (menampung kondisi *supersaturation* siang hari akibat fotosintesis alga).<br>• *Rate of Change Threshold*: Maksimal `6.0 mg/L per jam`. | [rules.py:L40](config/rules.py#L40) |
| **Salinitas (`ppt`), TDS (`ppm`), EC (`µS/cm`)** | Laut Pekalongan (AWQ1/AWQ3 ~28–35 ppt), Tambak (AWQ2 payau 5–35 ppt). | • **Batas Fisik**: Salinitas (`0-55 ppt`), TDS (`0-45,000 ppm`), EC (`0-85,000 µS/cm`).<br>• *Step Jump Threshold*: Salinitas maksimal `10.0 ppt/jam`. Lonjakan mendadak di luar batas ini menandakan sensor tertutup lumpur atau *biofouling*. | [rules.py:L43-L45](config/rules.py#L43-L45) |
| **Kekeruhan / Turbidity (`NTU`)** | Sering melonjak drastis saat hujan/adukan sedimen dasar pantai & tambak. | • **Batas Fisik Toleran**: `0.0 - 3000.0 NTU`.<br>• *Step Jump Threshold*: `1200.0 NTU/jam` (ambang batas tinggi untuk mengakomodasi pengadukan lumpur alami saat rob/badai). | [rules.py:L46](config/rules.py#L46) |
| **pH Air** | Stabil pada air laut (~8.1), tambak (7.0–8.5). | • **Batas Fisik**: `4.5 - 11.0`.<br>• *Step Jump Threshold*: Maksimal `2.0 unit pH per jam`. | [rules.py:L39](config/rules.py#L39) |

---

## 🔬 Metode Deteksi Anomali Statistik & Pembersihan (Step Jump & Hampel Filter)

Implementasi di `src/anomaly.py`:

1. **Step Jump / Rate-of-Change Filter**:
   - Membandingkan selisih nilai antar jam berturut-turut: $|\text{Data}_t - \text{Data}_{t-1}| > \text{Threshold}$.
   - Mencegah pergeseran sensor instan (*sensor glitch/power spike*).

2. **Hampel Filter (Rolling Median & Median Absolute Deviation - MAD)**:
   - Digunakan untuk menangkap *spike* kontekstual berdurasi pendek.
   - Menggunakan *rolling window* 7 jam (`HAMPEL_WINDOW_SIZE = 7`) dan `HAMPEL_N_SIGMA = 3.0`.
   - Menggunakan MAD ($k \times \text{median}(|x_i - \tilde{x}|)$) alih-alih standar deviasi biasa agar **tahan (*robust*) terhadap pencilan ekstrem**.

---

## 🩹 Strategi Imputasi Cerdas Berbasis Waktu (*Smart Imputation*)

Implementasi di `src/imputation.py`:

Data yang di-NaN-kan dari proses validasi & QC diolah dengan strategi imputasi 2 tingkat:

```text
Data Hilang (NaN) 
  ├── Gap ≤ 6 jam  ➔ Time-Aware Linear Interpolation (Memperhatikan interval waktu asli)
  ├── Gap ≤ 2 jam (di pinggir dataset) ➔ Bounded Forward Fill / Backward Fill
  └── Gap > 6 jam  ➔ Biarkan NaN (Flagged Gap)
```

> [!IMPORTANT]
> **Mengapa Gap > 6 Jam Dibiarkan NaN?**
> Memaksa imputasi pada sensor mati berhari-hari akan menciptakan **data sintetis palsu** yang merusak kemampuan model Machine Learning dalam mempelajari tren alami lingkungan.

---

## 📁 Ringkasan Modul Berkas dalam Repositori

- **Configuration Rules**: `config/rules.py`
- **Standardizer Skema**: `src/schema.py`
- **Validator Fisik & Domain**: `src/validation.py`
- **Deteksi Anomali**: `src/anomaly.py`
- **Imputasi Cerdas**: `src/imputation.py`
- **Orchestrator Pipeline**: `src/pipeline.py`
