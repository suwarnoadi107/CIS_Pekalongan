# 🌊 AWQM SYSTEM (Automated Water Quality & Weather Nowcasting System)
### Sistem Otomatisasi Pemantauan, Kontrol Kualitas, Pemodelan Ensemble, dan Prakiraan Kualitas Air & Cuaca Maritim 24 Jam
**Wilayah Muara & Kawasan Pertambakan Kabupaten Pekalongan, Jawa Tengah**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Architecture: S2S Master Orchestrator](https://img.shields.io/badge/Architecture-S2S_Master_Orchestrator-0A3A60.svg)](#-system-architecture--workflow)
[![System Status: 100% Operational](https://img.shields.io/badge/Status-100%25_Operational_Ready-success.svg)](#-quickstart--panduan-eksekusi)
[![Docs: Dokumentasi Komprehensif](https://img.shields.io/badge/Docs-Dokumentasi_Komprehensif_PDF-teal.svg)](DOKUMENTASI_KOMPREHENSIF_AWQM_NOWCAST_SYSTEM.pdf)

---

## 📌 Gambaran Umum Proyek

**AWQM SYSTEM** (*Automated Water Quality Monitoring System*) adalah ekosistem otomasi *end-to-end* tingkat produksi (*production-grade*) untuk pemantauan kualitas air, kontrol kualitas observasi sensor (*6-Stage QC*), rekayasa fitur hidrometeorologi tingkat lanjut, pelatihan model *Machine Learning* untuk 24 jam ke depan (*hourly lead times*), seleksi model otomatis, **Post-Processing Hybrid Bias Correction** (*Champion vs Challenger*), serta prakiraan (*nowcasting*) operasional harian di perairan estuari dan tambak budidaya Pekalongan.

Sistem menerapkan arsitektur **Master Production Pipeline Orchestrator** berbasis Python murni (`master_orchestrator.py` & alias cepat `orchestrator.py`), mengintegrasikan seluruh subsistem dan menggantikan skema skrip shell (`.sh`) yang sebelumnya terfragmentasi menjadi satu kontrol pipeline terpadu (mengadopsi arsitektur `S2S_System`).

---

## 🏗 System Architecture & Workflow

Ekosistem **AWQM SYSTEM** mengintegrasikan 6 Tahap Produksi Terpadu:

```text
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │ 🌟 MASTER PRODUCTION ORCHESTRATOR (master_orchestrator.py / orchestrator.py)            │
 ├────────────────────────────────────────────────────────────────────────────────────────┤
 │ [Stage 1] Observation Data Ingestion, Copernicus Marine Hourly & Quality Control (QC)    │
 │           • Pengambilan data sensor AWQ/AWS via ZCRA API                               │
 │           • Copernicus Marine Hourly CMEMS (so, thetao, ocean_tide cm) [Zero-NetCDF]   │
 │           • 6-Stage QC: Batas Fisik, Rule Logika, Flatline (Sensor Macet), Step Jump   │
 │           • Output: AWQM_MODEL_TRAINING_AUTOMATIC/_1_DATA_QC/CLEAN_DATASET/            │
 │                                                                                        │
 │ [Stage 2] Feature Engineering & Diurnal Invariance (Pilar 1)                           │
 │           • 24h Diurnal Differencing: diff24h = y(t-1) - y(t-25)                       │
 │           • Solar Diurnal Flux: Radiasi x sin(hour) & Benson-Krause DOsat              │
 │           • Harmonik pasut M2, S2, K1, bio-kinetika Arrhenius, first-flush, EC25       │
 │                                                                                        │
 │ [Stage 3] Hourly Adaptive ML Training (Pilar 2 & 3)                                    │
 │           • Adaptive Complexity: Short (1-4h), Mid (5-12h), Long (13-24h)              │
 │           • Pelarangan Stacking (MLP) untuk lead time t >= 5 guna mencegah overfit     │
 │           • Integrasi Ridge, BayesianRidge, ElasticNet, Lasso pada horizon jauh        │
 │           • Evaluasi berbobot Overfitting-Penalized Selection Score                    │
 │                                                                                        │
 │ [Stage 4] Best Model Selection & Overfitting Gatekeeper (Pilar 3)                      │
 │           • Evaluasi komparatif selection_score kandidat vs model produksi aktif       │
 │           • Penalti celah generalisasi (train-test gap) & penalti ganda jika R2 < 0    │
 │           • Promosi otomatis bobot terbaik ke AWQM_NOWCAST/NOWCAST_MODEL/              │
 │                                                                                        │
 │ [Stage 5] Post-Processing Bias Correction (Champion vs Challenger Tournament)          │
 │           • Auto-Backup model operasional aktif ke CORRECTION_MODEL_vYYYYMMDD          │
 │           • Pelatihan model koreksi Direct Approach (y) & Error Approach (e)           │
 │           • Turnamen 4-Arah: Direct vs Error vs Defending Champion vs Raw Fallback     │
 │           • Fitur kondisi awal T0 (var_now, delta_now, forecast_delta)                 │
 │           • Deploy otomatis model pemenang ke AWQM_NOWCAST/CORRECTION_MODEL/           │
 │                                                                                        │
 │ [Stage 6] Operational 24h Nowcasting Inference with Hybrid Bias Correction             │
 │           • Ingestion data sensor realtime, auto-imputasi data kosong                  │
 │           • Inferensi ensemble model produksi + HybridBiasCorrector                    │
 │           • Adaptive Shrinkage Weighting (alpha) & Physical Domain Clamping            │
 │           • Output: CIS_Pekalongan/Output/WaterQuality_Nowcast/NOWCAST_*_latest.csv    │
 └────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 🔬 3 Pilar Ilmiah Pemodelan Hourly Nowcasting (Resolusi 1–24 Jam)

Berdasarkan audit empiris menyeluruh pada model operasional awal (`NOWCAST_MODEL`), ditemukan bahwa **8 dari 18 variabel mengalami overfitting berat** (*generalization gap* $> 0.50$) akibat penggunaan meta-learner Stacking MLP 3-layer tanpa penalti overfit (misal: `AWQ2 pH` memiliki $R^2_{train} = 0.847$ namun $R^2_{test} = -0.165$ dengan $R^2$ negatif selama 19 jam beruntun; `AWQ2 EC`, `AWQ2 Salinitas`, dan `AWQ1 EC` juga mengalami test $R^2$ negatif).

Untuk mengatasi kegagalan generalisasi tersebut, AWQM SYSTEM menerapkan **3 Pilar Ilmiah Khusus Skala Jam-Jaman**:

1. **Pilar 1: 24h Diurnal Differencing & Solar Diurnal Flux**
   - Mengatasi non-stasioneritas diurnal dengan merekayasa fitur diferensiasi 24-jam langsung:
     $$\Delta_{24h} = y_{t-1} - y_{t-25}$$
     Fitur ini menghilangkan efek siklus harian berulang dan mengisolasi deviasi anomali kualitas air murni.
   - Mengombinasikan fluks radiasi surya terhadap elevasi siklik matahari:
     $$\text{Solar\_Diurnal\_Flux} = \text{Radiation} \times \sin(\text{hour})$$
     secara presisi membedakan fase fotosintesis intensif di siang hari dan respirasi tanpa cahaya di malam hari.

2. **Pilar 2: Hourly Adaptive Model Complexity & Stacking Pruning**
   - Menyesuaikan kapasitas representasi model terhadap horizon jam ($t+1 \dots t+24$):
     - **Short Horizon ($t \le 4$ jam)**: Pool penuh model non-linier (`LGBM`, `CatBoost`, `XGBoost`, `RandomForest`, `GradientBoosting`, `Voting`, `Stacking`). Hubungan inersia jangka pendek masih kuat.
     - **Mid Horizon ($5 \le t \le 12$ jam)**: Model ensemble pohon dengan regularisasi diperketat + regresi linier terregularisasi (`Ridge`, `BayesianRidge`, `ElasticNet`). **Stacking Regressor dilarang keras ($t \ge 5$)**.
     - **Long Horizon ($13 \le t \le 24$ jam)**: Didominasi model linier terregularisasi robust (`Ridge`, `BayesianRidge`, `ElasticNet`, `Lasso`) dan ensemble pohon berbobot kecil. **Stacking Regressor dilarang keras**.

3. **Pilar 3: Overfitting-Penalized Selection Score**
   - Mengeliminasi promosi model yang hanya "menghafal data latih" menggunakan formulasi skor seleksi:
     $$\text{Selection Score} = R^2_{test} - \lambda(t) \cdot \max(0, R^2_{train} - R^2_{test})$$
   - Bobot penalti disesuaikan dengan horizon:
     $$\lambda(t) = \begin{cases} 0.15, & t \le 4 \quad (\text{Short}) \\ 0.35, & 5 \le t \le 12 \quad (\text{Mid}) \\ 0.60, & 13 \le t \le 24 \quad (\text{Long}) \end{cases}$$
   - **Double Penalty Guardrail**: Jika $R^2_{test} < 0$, skor dikenai penalti ganda ($2 \times |R^2_{test}|$) sehingga model yang rusak otomatis tersingkir dan tidak dapat dipromosikan ke produksi.

---

## 📂 Struktur Direktori Repositori

```text
AWQM_SYSTEM/
├── master_orchestrator.py      <-- Master Production Controller (CLI 6 Tahap)
├── orchestrator.py             <-- Shortcut entry point ke master_orchestrator
├── DOKUMENTASI_KOMPREHENSIF_AWQM_NOWCAST_SYSTEM.docx <-- Dokumentasi komprehensif (Word)
├── DOKUMENTASI_KOMPREHENSIF_AWQM_NOWCAST_SYSTEM.pdf  <-- Dokumentasi komprehensif (PDF)
├── README.md                   <-- Panduan pengenalan & ringkasan operasional
├── .gitignore                  <-- Aturan ignore produksi (mencegah git bloat)
│
├── AWQM_NOWCAST/               <-- Subsistem Produksi Inferensi Operasional
│   ├── CORRECTION_MODEL/       <-- [AKTIF] Model Koreksi Bias Terpilih (864 .pkl)
│   │   ├── AWQ1/, AWQ2/, SRGI/
│   │   ├── comparison_direct_vs_error_approach.csv
│   │   └── version_metadata.json
│   ├── CORRECTION_MODEL_ARCHIVE/ <-- Arsip riwayat versi model lampau
│   ├── NOWCAST_MODEL/          <-- Bobot Ensemble ML Utama (480 .pkl)
│   ├── bias_correction.py      <-- HybridBiasCorrector Engine
│   ├── nowcast.py              <-- Pipeline inferensi 24 jam
│   ├── data_preprocessing.py   <-- Rekayasa fitur realtime
│   └── main.py                 <-- Entry point operasional nowcast
│
├── AWQM_POSTPROCESSING/        <-- Subsistem Riset & Turnamen Koreksi Bias
│   ├── MODEL_CORRECTION/       <-- Direct Approach models
│   ├── MODEL_CORRECTION_ERROR_APPROACH/ <-- Error Approach models
│   ├── compare_correction_approaches.py <-- Turnamen Champion vs Challenger
│   └── version_manager.py      <-- Modul backup & versioning model
│
├── AWQM_MODEL_TRAINING_AUTOMATIC/ <-- Subsistem QC & Pelatihan Model ML Utama
│   ├── _0_DATA_RETRIEVAL/      <-- Scraping data observasi ZCRA
│   ├── _1_DATA_QC/             <-- 6-Stage Quality Control pipeline
│   ├── _2_DATA_PREPROCESS/     <-- Preprocessing & feature generation
│   └── _3_MODEL_TRAIN/         <-- Multi-algorithm training & grid search
│
├── AWQM_MODEL_SELECTION/       <-- Subsistem Seleksi & Promosi Bobot Model
│   ├── main.py
│   └── run_model_selection.sh  <-- Wrapper kompatibilitas mundur
│
├── SIMULASI/                   <-- Kerangka Simulasi Operasional Historis
│   ├── run_operational_simulation.py <-- Evaluasi komparasi 24 jam (4 kejadian)
│   ├── simulation_metrics_summary.csv
│   └── simulation_summary_report.md
│
└── logs/                       <-- Penyimpanan log terpusat terotasi
```

---

## 🚀 Quickstart & Panduan Eksekusi

Gunakan `orchestrator.py` untuk menjalankan seluruh alur kerja sistem.

### 1. Audit Kesehatan & Diagnostik Sistem (Health Check)
Memvalidasi kesiapan seluruh model produksi, dataset, dan modul operasional tanpa menjalankan kalkulasi:
```bash
python3 orchestrator.py --check-health
```

### 2. Pipeline Operasional Harian Terpadu (Daily Run: Stage 1 -> 2 -> 6)
Menjalankan alur operasional harian otomatis: Ingestion/QC -> Feature Preprocessing -> Nowcasting 24 Jam:
```bash
# Menjalankan alur harian standar
python3 orchestrator.py --daily-run

# Menjalankan alur harian dengan pengambilan data kelautan Copernicus Marine
python3 orchestrator.py --daily-run --with-marine

# Mengambil data kelautan Copernicus Marine saja
python3 orchestrator.py --marine-only --start-date 2026-09-01 --end-date 2026-10-04
```

### 3. Operasional Harian: Nowcast Real-Time 24 Jam (Stage 6)
Dijalankan rutin tiap jam oleh cron:
```bash
# Mode online (mengambil data sensor ZCRA terbaru)
python3 orchestrator.py --stage 6

# Mode offline/lokal (menggunakan observasi lokal yang ada)
python3 orchestrator.py --stage 6 --skip-retrieval
```

### 4. Retraining Berkala (Model Training & Turnamen Koreksi Bias)
Dijalankan setiap semester atau ketika data observasi baru telah terakumulasi:
```bash
# Menjalankan Stage 2 (Preprocessing), Stage 3 (Training), Stage 4 (Seleksi), dan Stage 5 (Koreksi Bias)
python3 orchestrator.py --stage 2,3,4,5
```
*Catatan:* Sistem secara otomatis mencadangkan `CORRECTION_MODEL/` yang sedang aktif sebelum model baru di-deploy. Jika model baru mengalami degradasi, sistem otomatis mempertahankan model *Champion* sebelumnya.

### 5. Pencadangan Manual Model Aktif
```bash
python3 orchestrator.py --backup-models
```

### 6. Menjalankan Simulasi Operasional Historis (4 Kejadian Lampau)
```bash
python3 orchestrator.py --simulate
```

### 7. Filter Spesifik Stasiun atau Variabel
```bash
# Training hanya untuk stasiun AWQ1
python3 orchestrator.py --stage 2,3 --station AWQ1

# Training hanya untuk variabel Dissolved Oxygen (DO)
python3 orchestrator.py --stage 2,3 --station AWQ1 --variable "DO (mg/L)"
```

### 8. Pelatihan Latar Belakang (*Background Training*) & Pemulihan Pos Pemeriksaan (*Resume*)
Gunakan skrip `resume_training.sh` untuk melatih model 24-jam di latar belakang tanpa khawatir terputus terminal:
```bash
# Jalankan di latar belakang (detached nohup)
./resume_training.sh --bg

# Periksa status proses latar belakang
./resume_training.sh --status

# Pantau log pelatihan live (tail -f)
./resume_training.sh --tail

# Hentikan proses latar belakang secara aman
./resume_training.sh --stop
```

---

## 🧪 Validasi Kinerja: Hasil Simulasi Operasional

Evaluasi simulasi operasional pada 4 kejadian kritis (7 hari lalu, 4 hari lalu, 90 jam lalu, 200 jam lalu) membuktikan keunggulan arsitektur baru:

| Parameter Evaluasi | Model Tanpa Koreksi (Raw) | Model Dengan Koreksi (Hybrid) | Peningkatan Akurasi |
| :--- | :--- | :--- | :--- |
| **Rata-rata MAE Sistem** | $0.852$ | **$0.791$** | **+7.17% MAE Improvement** |
| **BOD5 (mg/L)** | $3.58$ | **$3.30$** | **+7.8% MAE Improvement** |
| **COD (mg/L)** | $10.32$ | **$9.61$** | **+6.9% MAE Improvement** |
| **DO (mg/L)** | $0.82$ | **$0.76$** | **+7.3% MAE Improvement** |
| **Salinitas AWQ2** | Terdegradasi (-73.6%) | Stabil ($0.00$ delta) | **Proteksi Gating 100% Aktif** |

---

## ⏰ Konfigurasi Crontab Otomatis

Untuk pengoperasian tanpa pengawasan (*unattended production*), pasang konfigurasi berikut di `crontab -e`:

```cron
# 1. Pipeline Nowcasting Operasional Realtime 24 Jam (Setiap Jam pada menit ke-5)
5 * * * * "$PYTHON_BIN" "$CIS_ROOT/AWQM_SYSTEM/orchestrator.py" --stage 6 >> "$CIS_ROOT/AWQM_SYSTEM/logs/cron_nowcast.log" 2>&1

# 2. Health Check & Audit Integritas Sistem Mingguan (Setiap Minggu Jam 06:00)
0 6 * * 0 "$PYTHON_BIN" "$CIS_ROOT/AWQM_SYSTEM/orchestrator.py" --check-health >> "$CIS_ROOT/AWQM_SYSTEM/logs/cron_health.log" 2>&1

# 3. Retraining Model Semesteran (Setiap 1 Juni & 1 Desember Jam 00:00)
0 0 1 6,12 * "$PYTHON_BIN" "$CIS_ROOT/AWQM_SYSTEM/orchestrator.py" --stage 1,2,3,4,5 >> "$CIS_ROOT/AWQM_SYSTEM/logs/cron_training.log" 2>&1
```

---

## 📖 Dokumentasi Lengkap

Untuk rincian metodologi ilmiah, protokol 6-Stage QC, 3 Pilar *Hourly Nowcasting*, evaluasi empiris 27 variabel × 24 *lead time* (648 horizon), EWS taktis 9 skenario, dan panduan eksekusi operasional, silakan baca berkas dokumentasi resmi terpadu berikut:
* **[DOKUMENTASI_KOMPREHENSIF_AWQM_NOWCAST_SYSTEM.docx](DOKUMENTASI_KOMPREHENSIF_AWQM_NOWCAST_SYSTEM.docx)** — Laporan Dokumentasi Komprehensif Format Microsoft Word (`.docx`) dengan grafik standar jurnal.
* **[DOKUMENTASI_KOMPREHENSIF_AWQM_NOWCAST_SYSTEM.pdf](DOKUMENTASI_KOMPREHENSIF_AWQM_NOWCAST_SYSTEM.pdf)** — Laporan Dokumentasi Komprehensif Format PDF (`.pdf`) siap cetak & distribusi.

---
*Dikembangkan oleh Tim Riset AWQM Pekalongan (Kolaborasi IPB University & Prosper Global Indonesia).*
