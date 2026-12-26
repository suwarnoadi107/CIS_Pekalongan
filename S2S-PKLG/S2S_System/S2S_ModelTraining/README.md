# S2S Model Training Architecture

Direktori ini menaungi seluruh arsitektur pelatihan model kecerdasan buatan (*Deep Learning* & *Machine Learning*) untuk ke-8 subsistem meteorologi pada sistem prediksi sub-musiman **S2S Pekalongan**.

---

## 🏛️ Arsitektur Subsistem & Variabel

Setiap subsistem dirancang dengan pipeline modular 2-tahap (Dual-Engine: DL Spatial Downscaling + ML Local Bias Correction):

| Subsistem | Variabel Meteorologi | Unit | Model DL (Resolusi Tinggi 1 km) | Model ML (Kalibrasi Stasiun/Kovariat) | Seleksi Model Otomatis |
| :--- | :--- | :--- | :--- | :--- | :---: |
| [`S2S_Precip`](./S2S_Precip/) | Curah Hujan (`tp`) | mm/hari | Deep ResNet / UNet Downscaler | CatBoost Regressor & Classifier | ✅ Ya |
| [`S2S_Tavg`](./S2S_Tavg/) | Suhu Rata-rata (`t2m`) | °C | Deep Downscaling Neural Network | CatBoost Bias Corrector | ✅ Ya |
| [`S2S_Tmin`](./S2S_Tmin/) | Suhu Minimum (`mn2t`) | °C | Deep Downscaling Neural Network | CatBoost Bias Corrector | ✅ Ya |
| [`S2S_Tmax`](./S2S_Tmax/) | Suhu Maksimum (`mx2t`) | °C | Deep Downscaling Neural Network | CatBoost Bias Corrector | ✅ Ya |
| [`S2S_D2M`](./S2S_D2M/) | Suhu Titik Embun (`d2m`) | °C | Deep Downscaling Neural Network | CatBoost Bias Corrector | ✅ Ya |
| [`S2S_RH`](./S2S_RH/) | Kelembapan Relatif (`rh`) | % | August-Roche-Magnus Physics Derivation | CatBoost Physical Calibrator | ℹ️ Dikecualikan* |
| [`S2S_SSRD`](./S2S_SSRD/) | Radiasi Surya Permukaan (`ssrd`) | W/m² | Deep Downscaling Neural Network | CatBoost Bias Corrector | ✅ Ya |
| [`S2S_Wind`](./S2S_Wind/) | Kecepatan Angin Permukaan (`wind`) | m/s | Deep Downscaling Neural Network | CatBoost Bias Corrector | ✅ Ya |

*\*Catatan S2S_RH: Sesuai rancangan fisika atmosfer, RH diturunkan secara langsung dari Tavg dan D2M menggunakan persamaan termodinamika August-Roche-Magnus, kemudian dikalibrasi oleh model CatBoost lokal. Oleh karena itu, seleksi model DL dikecualikan pada subsistem RH.*

---

## 📂 Struktur Internal Direktori Subsistem

Setiap direktori subsistem (misal `S2S_Precip/`) memiliki hierarki terstandarisasi:

```text
S2S_<Var>/
├── S2S_DL_Training/             # Pipeline pelatihan Deep Learning Downscaler
│   ├── config.py                # Konfigurasi hyperparameter, band input, dan path
│   ├── dataset.py               # DataLoader PyTorch streaming Zarr/NetCDF
│   ├── models.py                # Arsitektur jaringan saraf tiruan
│   ├── train.py                 # Loop pelatihan per step lead time
│   └── main.py                  # Entry point pelatihan lead time
├── Met_ML_Training/             # Pipeline pelatihan Machine Learning Kalibrasi Lokal
│   ├── _1_Correction_ML_Model/  # Skrip training CatBoost/LightGBM
│   └── _3_<Var>_HRES_PKLG/      # Ground truth HRES dan fitur lokal
├── S2S_Best_Model_Selection/    # Evaluasi kuantitatif (RMSE, MAE, KGE, CRPS)
│   └── main.py                  # Memilih checkpoint terbaik untuk runtime operasional
├── S2S_Ops -> ../../S2S_Operational/Predict/<Var> # Symlink runtime operasional
└── README.md                    # Dokumentasi spesifik variabel
```

---

## 🚀 Eksekusi Orkestrasi Pelatihan Terpusat

Pelatihan seluruh subsistem diatur secara otomatis dan berurutan (*sequential*) menggunakan orkestrator utama di root direktori:

```bash
# Menjalankan pipeline pelatihan master (otomatis menangani checkpointing dan locking)
python ../train_pipeline_master_s2s.py

# Memeriksa status pelatihan model yang sedang berjalan
python ../check_training_status.py
```

### Mekanisme Checkpointing & Resilience:
- File `training_cycle_lock.json` di root mengunci giliran pelatihan variabel agar tidak terjadi perebutan sumber daya CPU/GPU.
- Model DL menyimpan checkpoint per lead-time step (`step_01` s.d. `step_34` atau `step_46`) dan secara otomatis melanjutkan (*auto-resume*) dari lead time terakhir jika terjadi interupsi.

---

## 🔄 Integrasi ke Fase Operasional

Setelah proses pelatihan dan seleksi model terbaik (`S2S_Best_Model_Selection`) selesai:
1. Bobot model terbaik (*best weights*) ditautkan ke direktori `S2S_Operational/Predict/<Var>/Model/`.
2. Pipeline operasional harian memanggil bobot model ini untuk memproduksi prakiraan ensemble 1 km berformat **Master Zarr** (`<var>_operational.zarr`) dengan statistik ensemble (Opsi B: Mean, Std, Min, Max, Median) serta probabilitas BMKG untuk Curah Hujan.
