# 🌊 AWQM Daily Forecast System
### Automated Daily Water Quality & Coastal Meteorological Forecasting System
**Kawasan Pesisir, Muara, dan Tambak Pekalongan, Jawa Tengah**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Copernicus Marine](https://img.shields.io/badge/Data-Copernicus%20Marine-005a9c.svg)](https://marine.copernicus.eu/)
[![ML Framework: Scikit--Learn--LightGBM--XGBoost--CatBoost](https://img.shields.io/badge/ML-Ensemble%20Pipelines-green.svg)](https://scikit-learn.org/)

---

## 📌 Gambaran Umum Sistem

**AWQM Daily Forecast System** adalah platform otomatisasi terpadu untuk pengumpulan data, kontrol kualitas, rekayasa fitur, pelatihan model *Machine Learning* *multi-horizon*, seleksi model produksi, koreksi bias *post-processing*, dan operasional prakiraan harian kualitas air pesisir Pekalongan hingga 10 hari ke depan (*lead time* harian $t+1 \dots t+10$).

Arsitektur sistem dibangun selaras dengan sistem saudara `AWQM_SYSTEM`, terdiri atas 4 modul inti utama:
1. **`AWQM_MODEL_TRAINING_AUTOMATIC`**: Pengumpulan data sensor ZCRA & Copernicus Marine (tanpa NetCDF), 6-stage QC harian, *feature engineering* domain-fisika, dan pelatihan *machine learning multi-lead time* (10-hari).
2. **`AWQM_MODEL_SELECTION`**: Evaluasi model kandidat vs model aktif berdasarkan *primary metric* ($R^2$) dan *secondary metric* ($RMSE$), serta promosi otomatis ke folder produksi.
3. **`AWQM_FORECAST`**: Sub-sistem operasional harian terdedikasi untuk inferensi peramalan 10-hari dengan integrasi model ML terbaik, *Hybrid Bias Correction*, dan penegakan batas fisika-kimia air ($BOD_5 \le 0.40 \times COD$, $TDS \le 1000\text{ ppm}$).
4. **`AWQM_POSTPROCESSING`**: Modul *post-processing* turnamen koreksi bias (*Direct Approach* vs *Error/Residual Approach* vs *Champion* vs *Adaptive Passthrough*) dan *deployment* otomatis model koreksi bias.

```mermaid
flowchart TD
    subgraph T1["[Stage 1] Ingestion & Daily QC"]
        A1["Sensor AWS 1 & 2<br/>(Meteorologi Darat)"] --> M0["run_retrieval_and_merge.py"]
        A2["Sensor AWQ 1, 2, 3<br/>(Kualitas Air In-Situ)"] --> M0
        A3["Copernicus Marine CMEMS<br/>(Physics, BGC Bio, BGC Carbon, Tide)"] -->|In-Memory Streaming / No NetCDF| C0["automate_marine_model_retrieval.py"]
        M0 --> D0["DATASET_V0 / DATASET"]
        C0 -->|10 Kolom Standar| D0
        D0 --> QC["6-Stage Daily QC<br/>(Batas Fisik, Hampel, Flatline, Step Jump)"]
        QC --> CD["_1_DATA_QC/CLEAN_DATASET/"]
    end

    subgraph T2["[Stage 2] Feature Engineering (Pilar 1)"]
        CD --> FE["data_preprocessing.py<br/>(Lag 1-10d, Garcia-Gordon DOsat, Arrhenius, EC25, First-Flush, CMEMS Marine Covariates, Salt/Shear Stress)"]
    end

    subgraph T3["[Stage 3] Adaptive ML Training (Pilar 2 & 3)"]
        FE --> TR["best_model_training.py<br/>(Lead-Time Adaptive Pool: t<=3, 4-7, 8-10; Stacking Pruned for t>=4; Selection Score Evaluation)"]
        TR --> CAND["_3_MODEL_TRAIN/NOWCAST_MODEL*/"]
    end

    subgraph T4["[Stage 4] Overfitting-Penalized Selection (Pilar 3)"]
        CAND --> SEL["AWQM_MODEL_SELECTION<br/>(Primary Metric: selection_score dengan Penalti Generalization Gap)"]
        SEL --> PROD["AWQM_FORECAST/FORECAST_MODEL/"]
    end

    subgraph T5["[Stage 5] Post-Processing Bias Correction (Pilar 4)"]
        PROD --> POST["AWQM_POSTPROCESSING<br/>(Turnamen 4-Arah: Direct vs Error vs Champion vs Gated Fallback)"]
        POST --> CORR["AWQM_FORECAST/CORRECTION_MODEL/"]
    end

    subgraph T6["[Stage 6] Operational 10-Day Forecasting"]
        PROD --> FC["AWQM_FORECAST/forecast.py<br/>(Inferensi 10-Hari t+1 s.d. t+10)"]
        CORR --> FC
        FC -->|Physical Bounds & Clamping| OUT["AWQM_FORECAST/forecast_output/<br/>& FORECAST_OUTPUT/"]
    end

    ORCH["master_orchestrator.py / orchestrator.py<br/>(--daily-run, --stage, --check-health)"] -.-> T1
    ORCH -.-> T2
    ORCH -.-> T3
    ORCH -.-> T4
    ORCH -.-> T5
    ORCH -.-> T6
```

---

## 🔬 4 Pilar Pendekatan Ilmiah Pemodelan Multi-Horizon

Sistem menerapkan metodologi pemodelan prediktif berbasis 4 Pilar Ilmiah yang berlaku konsisten untuk **seluruh variabel kualitas air dan cuaca** (Suhu Air, DO, pH, Salinitas, TDS, EC, BOD5, COD, Turbidity, Pasang Surut):

1. **Pilar 1: Integrasi Kovariat Fisika & Oseanografi (Physical & Marine Covariates)**
   - Menghubungkan dinamika perairan estuari/tambak dengan dinamika laut terbuka menggunakan data analisis Copernicus Marine (CMEMS): suhu potensial laut (`cop_thetao`), salinitas (`cop_so`), elevasi pasang surut astronomis (`cop_ocean_tide`), serta lag dan tendensinya.
   - Formulasi biogeokimia domain spesifik: Kelarutan jenuh oksigen Garcia-Gordon ($DO_{sat}$), faktor bio-kinetika suhu Arrhenius ($\theta_{bio}$), konduktivitas standar 25°C ($EC_{25}$), beban bilasan pertama curah hujan (*First-Flush Index*), dan proksi gaya geser pasut ($\tau_b \propto (\Delta\text{Tide})^2$). Seluruh fitur dijamin lolos penyaringan korelasi melalui prefiks domain (`cop_`, `tide_`, `weather_`, `diff_`).

2. **Pilar 2: Lead-Time Adaptive Pool & Stacking Pruning**
   - **Karakteristik Horizon**: Kerumitan model disesuaikan dengan horizon prediksi (*lead time* harian $t+1 \dots t+10$). Pada horizon jauh ($t \ge 4$), hubungan non-linier mikro melemah dan model non-linier kompleks (khususnya *Stacking dengan Meta-Learner MLP 3-layer*) rentan mengalami kegagalan generalisasi (*overparameterization/catastrophic overfitting*).
   - **Lead-Time Adaptive Pool**:
     - *Short Horizon* ($t \le 3$): Pool lengkap pohon ensemble (LightGBM, CatBoost, XGBoost, Random Forest, ExtraTrees, GradientBoosting) + model linier terregularisasi + *Ensemble Stacking/Voting*.
     - *Mid Horizon* ($4 \le t \le 7$): Model ensemble pohon dengan regularisasi lebih ketat + Ridge/BayesianRidge/ElasticNet; **Stacking Regressor dilarang keras**.
     - *Long Horizon* ($8 \le t \le 10$): Didominasi model linier robust dengan regularisasi $L_1/L_2$ (Ridge, BayesianRidge, ElasticNet, Lasso, Huber, RANSAC) dan ensemble pohon berbobot kecil; **Stacking Regressor dilarang keras**.

3. **Pilar 3: Overfitting-Penalized Selection Score**
   - Menggantikan metrik seleksi tunggal $R^2_{test}$ konvensional yang kerap meloloskan model "hafal data latih" namun ambruk di data uji.
   - Formulasi matematis:
     $$\text{Selection Score} = R^2_{test} - \lambda(t) \cdot \max(0, R^2_{train} - R^2_{test})$$
   - Bobot penalti $\lambda(t)$ meningkat secara adaptif seiring bertambahnya lead time:
     $$\lambda(t) = \begin{cases} 0.15, & t \le 3 \quad (\text{Short}) \\ 0.35, & 4 \le t \le 7 \quad (\text{Mid}) \\ 0.60, & 8 \le t \le 10 \quad (\text{Long}) \end{cases}$$
   - **Double Penalty Guardrail**: Jika model menghasilkan $R^2_{test} < 0$, penalti digandakan ($2 \times |R^2_{test}|$) sehingga model gagal generalisasi langsung tersingkir dari seleksi kandidat dan promosi produksi di `AWQM_MODEL_SELECTION`.

4. **Pilar 4: Stage 5 Post-Processing Bias Correction Tournament**
   - Turnamen 4-arah pada tahap pasca-pemodelan:
     1. *Direct Correction* ($\hat{y} = f(y_{raw}, \dots)$).
     2. *Error / Residual Correction* ($\hat{e} = f(y - y_{raw}, \dots); \hat{y} = y_{raw} + \hat{e}$).
     3. *Defending Champion* (Model aktif sebelumnya dari arsip berstempel waktu).
     4. *Gated Fallback Passthrough* (Nilai mentah diteruskan tanpa manipulasi jika koreksi tidak meningkatkan performa).
   - Menjamin prinsip *Zero-Regression Guarantee* (model produksi tidak pernah mengalami degradasi performa).

---

## 📍 Jaringan Stasiun & Koordinat Grid Model

Sistem memantau dan memprakirakan kondisi lingkungan pada 5 stasiun observasi dan 2 titik grid model laut:

| Kode Stasiun | Tipe Sensor | Bujur (Lon) | Lintang (Lat) | Lingkungan Pemantauan |
| :--- | :--- | :---: | :---: | :--- |
| **AWS1** | Weather Station | 109.682 | -6.871 | Pesisir / Muara Pekalongan |
| **AWS2** | Weather Station | 109.675 | -6.883 | Pesisir Pekalongan |
| **AWQ1** | Water Quality | 109.661 | -6.847 | Tepi Laut Jawa Pekalongan |
| **AWQ2** | Water Quality | 109.668 | -6.862 | Kolam Tambak Budidaya Air Payau |
| **AWQ3** | Water Quality | 109.709 | -6.859 | Muara / Perairan Pantai Pekalongan |
| **MARINE_AWQ1_AWQ2** | Copernicus Model | 109.661 | -6.847 | Grid Laut Jawa Dekat AWQ1 & AWQ2 |
| **MARINE_AWQ3** | Copernicus Model | 109.709 | -6.859 | Grid Laut Jawa Dekat AWQ3 |

### Skema 10 Parameter Standar Model Laut Copernicus
Berkas `MARINE_AWQ1_AWQ2.csv` dan `MARINE_AWQ3.csv` disimpan dengan skema seragam:
```
time, lon, lat, salinitas, do, tide_min, tide_avg, tide_max, sea_water_temp, ph
```
- **Tanpa Jejak NetCDF**: Pengambilan data menggunakan Zarr/ARCO *cloud in-memory streaming* via `copernicusmarine.open_dataset()`. Tidak ada berkas biner `.nc` yang tersimpan di disk.
- **Arsip Otomatis**: Setiap proses *retrieval* otomatis menduplikasi salinan berlabel rentang tanggal ke folder `_0_COPERNICUS_RETRIEVAL/ARCHIVE/`.

---

## 📁 Struktur Direktori Proyek

```text
AWQM_FORECAST_SYSTEM/
├── master_orchestrator.py       # Master Production Orchestrator (6 Tahap Produksi & Diagnostik)
├── orchestrator.py              # Shortcut alias untuk master_orchestrator.py
├── config.py                    # Konfigurasi global sistem ramalan 10-hari
├── requirements.txt             # Daftar dependensi lengkap sistem
├── .gitignore                   # Aturan ignoransi Git (NetCDF, Cache, Model PKL, Logs)
├── FORECAST_OUTPUT/             # Direktori luaran hasil prakiraan operasional 10-hari (tersinkronisasi)
├── logs/                        # Direktori catatan eksekusi sistem terpusat
│
├── AWQM_MODEL_TRAINING_AUTOMATIC/
│   ├── _0_DATA_RETRIEVAL/       # Modul pengambilan data observasi & Copernicus Marine
│   │   ├── _0_COPERNICUS_RETRIEVAL/
│   │   │   ├── automate_marine_model_retrieval.py
│   │   │   ├── config.py
│   │   │   ├── DATASET_V0/
│   │   │   └── ARCHIVE/
│   │   └── run_retrieval_and_merge.py
│   ├── _1_DATA_QC/              # Modul 6-Stage Daily Quality Control
│   │   ├── run_pipeline.py
│   │   ├── DATASET/
│   │   └── CLEAN_DATASET/
│   ├── _2_DATA_PREPROCESS/      # Modul Feature Engineering & Lag Generator (t-1 s.d. t-10)
│   │   └── data_preprocessing.py
│   └── _3_MODEL_TRAIN/          # Modul Pelatihan Machine Learning 10 Lead Times
│       ├── base_model_selection.py
│       ├── best_model_training.py
│       └── model_config.py
│
├── AWQM_MODEL_SELECTION/        # Modul Seleksi Model Terbaik & Promosi ke Produksi
│   ├── best_model_selection.py  # Evaluasi metrik R2/RMSE dan transfer bobot
│   ├── config.py                # Konfigurasi path asal training & tujuan produksi
│   ├── main.py                  # CLI runner seleksi model
│   └── run_model_selection.sh   # Bash wrapper seleksi model
│
├── AWQM_FORECAST/               # Folder Operasional Produksi Inferensi Ramalan 10-Hari
│   ├── FORECAST_MODEL/          # Repositori model produksi aktif per stasiun & parameter
│   ├── CORRECTION_MODEL/        # Model koreksi bias aktif (deployed dari postprocessing)
│   ├── forecast_output/         # Direktori luaran peramalan lokal operasional
│   ├── forecast.py              # Engine proyeksi ramalan 10-hari (DoForecast)
│   ├── bias_correction.py       # Engine koreksi bias operasional (HybridBiasCorrector)
│   ├── data_preparation.py      # Pemuatan observasi bersih & Copernicus Marine
│   ├── data_preprocessing.py    # Ekstraksi fitur lag 1-10 & kovariat fisika laut
│   ├── error_handler.py         # Penanganan kesalahan sistem otomatis
│   └── main.py                  # Skrip utama inferensi operasional
│
└── AWQM_POSTPROCESSING/         # Modul Turnamen Koreksi Bias Pasca-Prediksi
    ├── OUTPUT_FIRST_MODEL/      # Pembangkitan prediksi model awal historis & penyelarasan waktu
    │   ├── generate_first_model_output.py
    │   ├── align_first_model_output.py
    │   ├── CSV/
    │   └── CSV_ALLIGN/
    ├── MODEL_CORRECTION/        # Pelatihan pendekatan Direct (Target: y = var)
    │   └── train_correction_models.py
    ├── MODEL_CORRECTION_ERROR_APPROACH/ # Pelatihan pendekatan Error/Residual (Target: e = var - pred)
    │   └── train_error_approach_models.py
    ├── compare_correction_approaches.py # Turnamen komparasi Direct vs Error vs Champion
    └── version_manager.py       # Manajemen cadangan arsip & deployment ke AWQM_FORECAST
```

---

## 🚀 Panduan Eksekusi Sistem

### 1. Pemeriksaan Kesehatan Sistem (*Health Check*)
Lakukan verifikasi integritas seluruh direktori, dataset, dan berkas eksekusi:
```bash
python3 master_orchestrator.py --check-health
```

### 2. Eksekusi Operasional Harian Cepat (*Daily Run*)
Menjalankan alur rutin harian: **Stage 1 (Retrieval & QC) $\rightarrow$ Stage 2 (Preprocessing) $\rightarrow$ Stage 6 (10-Day Forecast)**:
```bash
# Menjalankan alur harian standar
python3 master_orchestrator.py --daily-run

# Menjalankan alur harian dengan pengambilan data kelautan Copernicus Marine
python3 master_orchestrator.py --daily-run --with-marine

# Mengambil data kelautan Copernicus Marine saja
python3 master_orchestrator.py --marine-only --start-date 2026-09-01 --end-date 2026-10-04
```

### 3. Eksekusi Seluruh 6 Tahap (*End-to-End*)
Menjalankan pipeline lengkap dari pengambilan data, QC, preprocessing, re-training ML 10-hari, seleksi model, turnamen koreksi bias, hingga inferensi:
```bash
python3 master_orchestrator.py --stage all
```

### 4. Eksekusi Tahap Spesifik
```bash
# Tahap 1: Ingestion & 6-Stage QC
python3 master_orchestrator.py --stage 1

# Tahap 2: Feature Engineering & Preprocessing
python3 master_orchestrator.py --stage 2

# Tahap 3: Automated ML Training (Stasiun tertentu)
python3 master_orchestrator.py --stage 3 --station AWQ1

# Tahap 4: Seleksi Model Terbaik & Promosi ke AWQM_FORECAST
python3 master_orchestrator.py --stage 4

# Tahap 5: Turnamen Post-Processing Bias Correction
python3 master_orchestrator.py --stage 5

# Tahap 6: Inferensi Operasional Ramalan 10-Hari
python3 master_orchestrator.py --stage 6
```

### 5. Eksekusi Pelatihan di Latar Belakang (*Background Training*) & Lanjutkan Otomatis (*Resume*)
Gunakan skrip `resume_training.sh` untuk melatih model secara aman di latar belakang (*nohup/detached*), memantau log, atau melanjutkan dari pos pemeriksaan (*checkpoint*):
```bash
# Menjalankan pelatihan di latar belakang (background)
./resume_training.sh --bg

# Memeriksa status proses latar belakang
./resume_training.sh --status

# Memantau kemajuan log pelatihan secara realtime (live tail)
./resume_training.sh --tail

# Menghentikan proses pelatihan latar belakang secara aman
./resume_training.sh --stop

# Menjalankan di latar depan secara interaktif
./resume_training.sh
```

---

## 📖 Dokumentasi Teknis Lengkap

Dokumentasi komprehensif arsitektur 7-tahap, validasi empiris CMEMS vs observasi, metodologi 10-hari, evaluasi 28 variabel × 10 *lead days* (280 horizon), EWS strategis 9 skenario, kalkulator logistik, dan keluaran terpusat di `CIS_Pekalongan/Output/WaterQuality_Forecast/` tersedia pada berkas publikasi resmi terpadu:
* **[DOKUMENTASI_KOMPREHENSIF_AWQM_FORECAST_SYSTEM.docx](DOKUMENTASI_KOMPREHENSIF_AWQM_FORECAST_SYSTEM.docx)** — Laporan Dokumentasi Komprehensif Format Microsoft Word (`.docx`) dengan grafik standar jurnal.
* **[DOKUMENTASI_KOMPREHENSIF_AWQM_FORECAST_SYSTEM.pdf](DOKUMENTASI_KOMPREHENSIF_AWQM_FORECAST_SYSTEM.pdf)** — Laporan Dokumentasi Komprehensif Format PDF (`.pdf`) siap cetak & distribusi.

---
*Dikembangkan oleh Tim Riset AWQM Pekalongan (Kolaborasi IPB University & Prosper Global Indonesia).*

