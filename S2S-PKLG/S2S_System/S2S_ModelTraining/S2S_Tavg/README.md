# S2S System: Climate Forecasting, Downscaling & Machine Learning Platform

An integrated, end-to-end meteorological and climate intelligence platform focusing on **Subseasonal-to-Seasonal (S2S)** climate downscaling, deep learning model training, automated weather station (AWS/PWS) observation crawling, Quality Control (QC), and operational forecast product generation for **Pekalongan Regency, Central Java, Indonesia**.

> [!TIP]
> **Production Deployment**: Untuk panduan lengkap deployment di server produksi, konfigurasi Cron Job, spesifikasi hardware, dan SOP pemeliharaan, baca [**DEPLOYMENT.md**](DEPLOYMENT.md).

---

## 🏛️ System Architecture Overview

The system is organized into modular subsystems covering the entire lifecycle from data collection to deep learning training and real-time operational forecasting:

```
                                  ┌─────────────────────────────────────────┐
                                  │       External Meteorological Data      │
                                  │  (ECMWF CDS API / Weather Underground)  │
                                  └────────────────────┬────────────────────┘
                                                       │
         ┌─────────────────────────────────────────────┼─────────────────────────────────────────────┐
         ▼                                             ▼                                             ▼
┌───────────────────────────────┐             ┌───────────────────────────────┐             ┌───────────────────────────────┐
│        Met_ML_Training        │             │        S2S_DL_Training        │             │            S2S_Ops            │
│  AWS/PWS & Gridded Retrieval  │             │   SRDRN PyTorch DL Training   │             │   Operational Daily Pipeline  │
├───────────────────────────────┤             ├───────────────────────────────┤             ├───────────────────────────────┤
│ • Wundermap API Discovery     │             │ • 16-Block Deep Residual Net  │             │ • Automated GRIB Pulling      │
│ • Batch Sequential Crawler    │    ───►     │ • Spatial & Channel Attention │    ───►     │ • Deep Learning Downscaling   │
│ • 6-Stage Sensor QC Pipeline  │             │ • Topographic DEM Fusion      │             │ • Probability Products (HRES) │
│ • State Checkpoint (JSON)     │             │ • Multi-Metric Evaluation     │             │ • Station Point Extraction    │
│ • Daily Metric Aggregation    │             │   (RMSE, MAE, SSIM, Corr)     │             │ • Cartopy Map Visualizations  │
└───────────────────────────────┘             └───────────────────────────────┘             └───────────────────────────────┘
```

---

## 📁 Repository Structure

```
S2S_System/
├── Met_ML_Training/                   # Meteorological ML Data Retrieval & Processing
│   ├── _0_Data_Retrieval/             # Data ingestion & reanalysis pipeline
│   │   ├── _0_AWS/                    # Automatic / Personal Weather Station (AWS/PWS) pipeline
│   │   │   ├── _AWS_IDENTIFIER/       # Station discovery & geolocation filtering
│   │   │   │   ├── wundermap_api.py   # Wundermap API scanner & auto-queue trigger
│   │   │   │   └── active_weather_stations.csv # Target stations metadata
│   │   │   └── _AWS_RETRIEVAL/        # Automated retrieval, QC, & aggregation
│   │   │       ├── batch_aws_orchestrator.py # Master batch dispatcher & checkpoint manager
│   │   │       ├── aws_retrieval.py   # Daily Wunderground table crawler (7 target vars)
│   │   │       ├── aws_qc.py          # 6-stage meteorological Quality Control engine
│   │   │       ├── aws_processing.py  # Unit conversion, cleaning, & daily aggregator
│   │   │       └── run_aws_pipeline.py# Single-station pipeline runner (CLI)
│   │   ├── _1_Reanalysis/             # Reanalysis & satellite gridded data subsystems
│   │   │   ├── _CHIRPS/               # CHIRPS daily satellite rainfall processing engine
│   │   │   │   ├── chirps_retrieval.py# CHIRPS downloader, spatial clipper, & NetCDF converter
│   │   │   │   ├── chirps_site_extraction.py # Site extraction & 3-day rolling precip
│   │   │   │   └── config.py          # CHIRPS endpoints, paths, & Java extent
│   │   │   ├── _MSWEP/                # MSWEP V2.80 Google Drive daily precipitation engine
│   │   │   │   ├── mswep_retrieval.py # MSWEP Google Drive cataloger, clipper, & NetCDF merger
│   │   │   │   ├── mswep_site_extraction.py # Site extraction & 3-day rolling precip
│   │   │   │   └── config.py          # MSWEP Google Drive folder IDs & bounding box
│   │   │   ├── _MSWX/                 # MSWX V1.00 Google Drive Relative Humidity engine
│   │   │   │   ├── mswx_retrieval.py  # MSWX Google Drive cataloger, clipper, & NetCDF merger
│   │   │   │   ├── mswx_site_extraction.py # Site extraction for Relative Humidity (%)
│   │   │   │   └── config.py          # MSWX Google Drive folder IDs & bounding box
│   │   │   ├── reanalysis_merger.py   # Master merger of CHIRPS, MSWEP, MSWX, & Topo
│   │   │   └── raw_ml_data_merger.py  # Final merger of AWS Ground-Truth with Reanalysis
│   │   ├── _2_GCM_S2S/                # GCM S2S historical/training retrieval & preprocessing
│   │   │   ├── batch_gcms2s_orchestrator.py # Multi-date batch runner with JSON checkpointing
│   │   │   ├── run_pulling.py         # Single-date pulling & preprocessing workflow CLI
│   │   │   ├── gcms2s_data_pulling.py # CDS API download client (JMA, KMA, ECMWF)
│   │   │   ├── gcms2s_preprocessing.py # GRIB-to-NetCDF slicing & ensemble merging
│   │   │   ├── netcdf_to_zarr_converter.py # Cloud-Native Zarr converter & auto-purge NC
│   │   │   ├── gcms2s_grib_deletion.py # Temporary GRIB/intermediate file cleanup
│   │   │   └── config.py              # Dynamic GCM retrieval settings & credentials
│   │   ├── _3_Topo/                   # Topographic metrics & daily solar hillshade engine
│   │   │   ├── topo_extraction.py     # DEM extraction, coastline distance, & master dataset merger
│   │   │   └── config.py              # Topographic paths & dynamic date range settings
│   │   ├── _4_PKLG/                   # Pekalongan continuous dataset harmonization & update
│   │   │   ├── pekal_data_updater.py  # Concat pekal_rh_raw.csv with update_obs_reanal_topo_raw.csv
│   │   │   └── config.py              # Pekalongan dataset paths & 24-column schema
│   │   ├── housekeeping.py            # Automated 3-month raw data retention lifecycle manager
│   │   ├── master_retrieval_orchestrator.py # Bi-annual 9-stage master pipeline controller
│   │   └── config.py                  # Dynamic root path & date resolution (pekalongan_1km.nc)
│   ├── _2_Tavg_Correction_ML_Model/   # Stage 8: Mean Temperature (Tavg) ML Bias Correction
│   │   ├── main.py                    # Pipeline entry point (--tune, --compare, --skip-selection)
│   │   ├── model_config.py            # Predictor definitions, 5 base regressors pool & MLP Stacking
│   │   ├── base_model_selection.py    # 5-fold CV backward elimination algorithm
│   │   ├── best_model_training.py     # Final best model training & diagnostic plotting
│   │   ├── model_comparator.py        # Version benchmarking & promotion to best_model_tavg/
│   │   ├── apply_best_tavg_model.py   # Batch inference utility on pekal_tavg_raw & pklg_tavg_corrected
│   │   ├── best_model_tavg/           # Best production model weights & evaluation artifacts
│   │   │   ├── Ensemble_Tavg_Correction_Model.pkl # Trained Stacking MLP Regressor
│   │   │   └── TAVG_Correction_evaluation_plot.png # Multi-panel evaluation plot
│   │   └── tavg_model_comparison_report.csv # Historical model version benchmark report
│   │
│   ├── _3_Tavg_HRES_PKLG/             # High-Resolution Pekalongan Temperature & Imputation Subsystem
│   │   ├── _0_Create_Imputation/      # Stage 6: 2,500 Pekalongan grid extraction engine
│   │   │   ├── pklg_topo_reanalysis_extractor.py # DEM Topo, Hillshade, CHIRPS, MSWEP, MSWX extractor
│   │   │   └── _PKLG_LONLAT.csv       # 2,500 target grid coordinates (0.01° ~1km resolution)
│   │   ├── _1_Error_Interpolation/    # Stage 9.1: IDW Orde 3 spatial error interpolation
│   │   │   ├── idw_error_interpolator.py # 2D IDW Orde 3 residual error interpolator
│   │   │   └── error_interpolated.parquet # Interpolated 2.065M grid error archive
│   │   ├── _2_HRES_Data/              # Stage 9.2: HRES mean temperature data blending & analysis engine
│   │   │   ├── hres_data_blender.py   # High-resolution blending calculator
│   │   │   ├── hres_analysis.py       # Comparative time-series & scatter plot analyzer (10 random points)
│   │   │   ├── blend.parquet          # Local copy of final blended mean temperature dataset
│   │   │   └── analysis/              # Time-series, scatter plots, CSV metrics, and report vs pekalongan_1km.nc
│   │   └── main.py                    # Standalone runner for HRES Error Interpolation, Blending, & Analysis
│   │
│   ├── _DATASET_V0/                   # Baseline Version 0 historical datasets
│   │   ├── _DATASET_DL_V0/            # Baseline DL reference datasets (pekalongan_interpolasi.parquet, pekalongan_1km.nc, GCM S2S/)
│   │   ├── _DATASET_ML_PRECIP_V0/     # Baseline ML precipitation training datasets
│   │   └── _DATASET_ML_TAVG_V0/       # Baseline ML average temperature datasets
│   ├── _DATASET_NEW/                  # Dynamic newly retrieved & processed datasets (Pure Parquet & Zarr)
│   │   ├── _DATA_AWS/                 # AWS crawling & daily QC datasets (RAW/, DAILY/)
│   │   ├── _DATA_GCM_S2S/             # S2S GCM historical retrievals (RAW/, PROCESSED/*.zarr)
│   │   ├── _DATA_CHIRPS/              # Processed Java CHIRPS daily NetCDFs
│   │   ├── _DATA_MSWEP/               # Processed Java MSWEP V2.80 daily NetCDFs
│   │   ├── _DATA_MSWX/                # Processed Java MSWX V1.00 daily RelHum NetCDFs
│   │   ├── _DATA_TOPO/                # Topography / DEM datasets (_DATA_TOPO.parquet)
│   │   ├── _ML_DATA/                  # ML training archives (reanalysis_topo_raw, update_obs_reanal_topo_raw, pekal_rh_raw, pekal_tavg_raw, pekal_tavg_result_raw)
│   │   └── _PKLG_DATA/                # High-res Pekalongan grid features (pklg_input_rh, pklg_rh_corrected, pklg_tavg_corrected, pklg_ch_corrected, blend.parquet, pekalongan_1km.nc)
│   └── _None/                         # Auxiliary empty placeholder directory
│
├── S2S_DL_Training/                   # Deep Learning Model Training Subsystem
│   ├── srdrn.py                       # Super-Resolution Deep Residual Network (SRDRN) in PyTorch
│   │                                  # (SpatialAttention, SEBlock, GaussianNoise, ResidualBlocks)
│   ├── data_preprocessing.py          # Predictor stacking, normalization, Parquet & Zarr data loader
│   ├── data_preprocessing_modul.py    # Spline regridding, temporal date encoding, Dataset class
│   ├── evaluation.py                  # Model validation & checkpoint scoring
│   ├── metrics_evaluation.py          # RMSE, MAE, Correlation, SSIM computation
│   ├── config.py                      # Dynamic training hyperparameters & model paths
│   └── main.py                        # Training execution entry point
│
├── S2S_Ops/                           # Operational Real-Time Forecasting Pipeline
│   ├── GCM_S2S_Pulling/               # Automated ECMWF CDS API downloader & GRIB-to-NetCDF
│   │   ├── gcms2s_data_pulling.py     # ECMWF, KMA, JMA download client
│   │   ├── gcms2s_preprocessing.py    # Domain subsetting & ensemble merging
│   │   └── gcms2s_grib_deletion.py    # Temporary GRIB/idx file cleanup
│   ├── GCM_S2S_Downscale/             # Operational SRDRN inference engine
│   │   ├── downscale.py               # DownscaleGCMS2S predictor loader
│   │   └── run_downscale.py           # 34-day lead time inference orchestrator
│   ├── GCM_S2S_Product/               # Forecast product & probability generator
│   │   ├── run_s2s_product.py         # Ensemble Mean/STD & rainfall threshold probabilities
│   │   └── aws_pekal.csv              # Local observation station coordinates
│   ├── visualize.py                   # Cartopy geospatial map plotting
│   ├── housekeeping.py                # Automated log rotation, disk space check, & cache cleanup
│   └── main.py                        # Operational pipeline runner with pre-checks & housekeeping
│
├── S2S_Best_Model_Selection/          # Model architecture benchmarking & comparison
├── cache_cleaner.py                   # Zero-risk pre-execution memory & transient cache reclaimer (< 0.05s)
├── pipeline.drawio                    # Architecture workflow diagram
├── requirements.txt                   # Complete unified system dependencies
├── requirements.in                    # Root requirement specifications
├── .env.example                       # Environment secrets template
├── .env                               # Environment secrets (git-ignored)
├── .cdsapirc                          # Project-level ECMWF CDS API credentials (git-ignored)
└── .gitignore                         # Version control exclusions
```

---

## ⚙️ Installation & Environment Setup

### 1. Prerequisites
- Linux / macOS / WSL2 (Ubuntu 20.04+)
- Python 3.10+
- NVIDIA GPU with CUDA support (recommended for Deep Learning training and fast inference)

### 2. Virtual Environment Setup

```bash
# Clone the repository
git clone https://github.com/suwarnoadi107/s2s_ops.git S2S_System
cd S2S_System

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Upgrade pip and install all unified dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Environment Variables & Credentials Setup

Copy the template `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Edit `.env` with your API keys:
```ini
# ECMWF CDS API Credentials for GCM S2S Retrieval
CDS_API_KEY=your_cds_api_key_here
CDS_API_EMAIL=your_email@example.com
CDS_API_URL=https://ecds.ecmwf.int/api

# Weather Underground API Credentials for AWS/PWS
WUNDERGROUND_API_KEY=your_wunderground_api_key_here
WUNDERGROUND_BASE_URL=https://api.weather.com
```

Alternatively, you can also place `.cdsapirc` directly in the project root directory (`./.cdsapirc`):
```ini
url: https://ecds.ecmwf.int/api
key: YOUR_CDS_API_KEY
```
*(The system automatically synchronizes `CDSAPI_RC` to point to `./.cdsapirc` and exports `CDSAPI_URL` & `CDSAPI_KEY` from `.env`)*.

---

## 🚀 Subsystem Usage & Execution Guides

### 1. Meteorological ML Data Retrieval (`Met_ML_Training`)

> [!NOTE]
> **Production Schedule**: The pipeline is executed **bi-annually (Every January & July)** to ingest new observation records and GCM forecast benchmarks, retrain bias correction ML models, blend high-resolution precipitation grids (`pekalongan_1km.nc`), and train deep learning super-resolution downscaling models (SRDRN). Meanwhile, `S2S_Ops` runs independently as an operational subsystem on a **daily** schedule.

#### 🌟 Master Production Orchestrator (`master_orchestrator.py`)
The top-level orchestrator coordinates the complete **10-stage end-to-end production pipeline**:
1. **Stage 1**: `_0_AWS/_AWS_IDENTIFIER` (Scans Wundermap API & updates `active_weather_stations.csv`)
2. **Stage 2**: `_2_GCM_S2S` (Verifies 24 Cloud-Native **Zarr (`.zarr`)** GCM stores)
3. **Stage 3**: `_0_AWS/_AWS_RETRIEVAL` (Crawls historical observations & applies 6-stage QC in `_DATA_AWS/DAILY/`)
4. **Stage 4**: `_3_Topo` (Calculates DEM metrics, coastline distances, daily hillshades, & concats into `_DATA_TOPO.parquet`)
5. **Stage 5**: `_1_Reanalysis` (Retrieves MSWX Tavg reanalysis from Google Drive & consolidates into `update_obs_reanal_topo_raw.parquet`)
6. **Stage 6**: `_3_Tavg_HRES_PKLG/_0_Create_Imputation` & `_4_PKLG` (Extracts 2,500 Pekalongan high-resolution grid points, updates `pekal_tavg_raw.parquet`)
7. **Stage 7**: `_2_Tavg_Correction_ML_Model` (Trains & evaluates Stacking MLP Mean Temperature [Tavg] Bias Correction ML models evaluated against observation ground truth `temp_avg_c`, leverages 5 diverse base learners [RF, GB, LightGBM, CatBoost, Bagging] and an MLP meta-regressor, compares versions, auto-promotes to `best_model_tavg/`, and exports `pekal_tavg_result_raw.parquet` & `pklg_tavg_corrected.parquet` with residual error `error_tavg_c`)
8. **Stage 8**: `_3_Tavg_HRES_PKLG` (Performs 10-scheme spatial error interpolation benchmark [LOOCV Detrended], computes High-Resolution temperature blending, exports to `_DATASET_NEW/_PKLG_DATA/blend.parquet` with features identical to `pekalongan_1km.nc`, runs comparative analysis vs baseline, backs up previous NetCDF to `backup/{version_date}_pekalongan_1km.nc`, and converts `blend.parquet` into new `pekalongan_1km.nc`)
9. **Stage 9**: `S2S_DL_Training` (High-Performance PyTorch SRDRN Deep Super-Resolution Training: vectorized 26x faster member slicing, Zero-Leakage `GroupShuffleSplit` by calendar date, Mixed Precision AMP training, Terrain DEM fusion, asymmetric loss, and automated multi-metric evaluation across continuous RMSE/MAE/CC/R2/KGE and categorical accuracy)
10. **Stage 10**: `housekeeping.py` (Automated data retention manager: purges raw and intermediate files older than > 3 months / 90 days across all raw storage directories)

```bash
# Run Complete 11-Stage Pipeline
python master_orchestrator.py

# Run System Health & Environment Diagnostic Suite
python master_orchestrator.py --check-health
```

*Optional Flags:*
- `--start-date 2026-07-25 --end-date 2026-08-06`: Custom historical date range override.
- `--stage 1,2,3,4,5,6,7,8,9,10,11`: Run specific stage(s) (default: `all`).
- `--skip-discovery`: Skip Stage 1 live Wundermap scan and reuse existing active stations catalog.
- `--dl-gcms ECMWF JMA KMA`: Select specific GCM models for Deep Learning training.
- `--dl-start-step 1 --dl-end-step 34`: Select lead-time step window for Deep Learning training.
- `--chirps-workers 4`: Number of concurrent workers for CHIRPS download.
- `--max-aws-stations 5`: Limit number of AWS stations to crawl during simulation/testing.
- `--auto-cleanup`: Automatically purge raw/intermediate files older than retention threshold (> 3 months / 90 days).
- `--cleanup-retention-days 90`: Set custom retention window threshold in days (default: 90).

---

#### Modular Stage Execution

##### A. Stage 1: Discover & Update Active Weather Stations
```bash
python Met_ML_Training/_0_Data_Retrieval/_0_AWS/_AWS_IDENTIFIER/wundermap_api.py
```

##### B. Stage 2: Batch GCM S2S Retrieval & NetCDF/Zarr Merging
```bash
python Met_ML_Training/_0_Data_Retrieval/_2_GCM_S2S/batch_gcms2s_orchestrator.py
```

##### C. Stage 3: Batch AWS Data Retrieval & 6-Stage QC
```bash
python Met_ML_Training/_0_Data_Retrieval/_0_AWS/_AWS_RETRIEVAL/batch_aws_orchestrator.py
```

##### D. Stage 4: Topographic Extraction & Master Dataset Concat
```bash
python Met_ML_Training/_0_Data_Retrieval/_3_Topo/topo_extraction.py
```

##### E. Satellite Precipitation Reanalysis (CHIRPS)
Downloads daily global CHIRPS GeoTIFFs, crops them to the Central Java bounding box, converts them to CF-compliant NetCDFs in `_DATASET_NEW/_DATA_CHIRPS/`, and purges raw files:
```bash
python Met_ML_Training/_0_Data_Retrieval/_1_Reanalysis/_CHIRPS/chirps_retrieval.py
```

##### F. Satellite Precipitation Reanalysis (MSWEP via Google Drive)
Indexes official GloH2O Google Drive folders (`NRT` & `Past` daily catalogs), concurrently downloads target `YYYYDOY.nc` files for the configured time window, crops to Central Java, and saves monthly consolidated NetCDFs in `_DATASET_NEW/_DATA_MSWEP/`:
```bash
python Met_ML_Training/_0_Data_Retrieval/_1_Reanalysis/_MSWEP/mswep_retrieval.py
```

##### G. Relative Humidity Reanalysis (MSWX via Google Drive)
Indexes official GloH2O Google Drive folders (`NRT` & `Past` daily RelHum catalogs), concurrently downloads target `YYYYJJJ.nc` files, crops to Central Java, and saves monthly consolidated NetCDFs in `_DATASET_NEW/_DATA_MSWX/`:
```bash
python Met_ML_Training/_0_Data_Retrieval/_1_Reanalysis/_MSWX/mswx_retrieval.py
```

##### H. Site-Level Extraction & Master Feature Merger (`reanalysis_topo_raw.parquet`)
Extracts point values for CHIRPS (mm), MSWEP (mm), and MSWX (%) with **3-day rolling accumulated precipitation** at each weather station site from `active_weather_stations.csv`, and merges them with `_DATA_TOPO.parquet` into `_DATASET_NEW/_ML_DATA/reanalysis_topo_raw.parquet`:
```bash
# Run individual site extraction
python Met_ML_Training/_0_Data_Retrieval/_1_Reanalysis/_CHIRPS/chirps_site_extraction.py
python Met_ML_Training/_0_Data_Retrieval/_1_Reanalysis/_MSWEP/mswep_site_extraction.py
python Met_ML_Training/_0_Data_Retrieval/_1_Reanalysis/_MSWX/mswx_site_extraction.py

# Run master merger across all datasets & Topography
python Met_ML_Training/_0_Data_Retrieval/_1_Reanalysis/reanalysis_merger.py
```

##### I. Master Machine Learning Dataset Consolidation (`update_obs_reanal_topo_raw.parquet`)
Merges ground-truth AWS station observations from `_DATASET_NEW/_DATA_AWS/DAILY/*.csv` with `reanalysis_topo_raw.parquet` into the final dataset for ML training:
```bash
python Met_ML_Training/_0_Data_Retrieval/_1_Reanalysis/raw_ml_data_merger.py
```

##### J. Pekalongan High-Resolution Grid Feature Extraction
Extracts SRTM DEM topographic metrics, 13:00 WIB daily solar hillshade, and MSWX Tavg for all 2,500 grid points in `_PKLG_LONLAT.csv`:
```bash
python Met_ML_Training/_3_Tavg_HRES_PKLG/_0_Create_Imputation/pklg_topo_reanalysis_extractor.py
```

##### K. Pekalongan Master Dataset Updater Engine (`pekal_tavg_raw.parquet`)
Concatenates `pekal_tavg_raw.parquet` with `update_obs_reanal_topo_raw.parquet` so that `pekal_tavg_raw.parquet` is continuously updated and ready for ML retraining:
```bash
python Met_ML_Training/_0_Data_Retrieval/_4_PKLG/pekal_data_updater.py
```

##### L. Stage 7: Mean Temperature (Tavg) ML Bias Correction Pipeline
The **Daily Mean Temperature ($T_{\text{avg}}$) Bias Correction Subsystem** (`_2_Tavg_Correction_ML_Model`) eliminates systematic warm/cold biases in raw reanalysis data (MSWX $T_{\text{avg}}$) by fusing multi-source environmental predictors with an ensemble Stacking Regressor:

1. **Physical & Topographic Predictors (8 features):**
   - **Reanalysis Drivers:** MSWX Daily Mean Temperature (`mswx_tavg`), MSWX Dew Point Temperature (`mswx_tdew`), Corrected Relative Humidity (`mswx_rh_corrected`).
   - **Terrain & Topography:** SRTM 30m Elevation (`DEM`), Surface Slope (`Slope`), Aspect (`Aspect`), 13:00 WIB Solar Hillshade (`Hillshade_13`), Distance to Coastline (`dist_to_coast_km`).
2. **Architecture:**
   - **5 Base Estimators:** Random Forest, Gradient Boosting, LightGBM, CatBoost, and Bagging Regressor.
   - **Meta-Learner:** Multi-Layer Perceptron (`MLPRegressor` with 2 hidden layers `(64, 32)`, ReLU activation, and Adam optimizer).
   - **Cross-Validation:** 5-Fold K-Fold Cross Validation with backward elimination model pruning.
3. **Empirical Benchmark Results:**

| Metrik Evaluasi | Baseline MSWX Mentah | Stacking ML Ensemble (Tavg) | Peningkatan Relatif |
|---|---|---|---|
| **Mean Absolute Error (MAE)** | 0.9447 °C | **0.5275 °C** | **-44.16%** (Galat absolut turun drastis) |
| **Root Mean Squared Error (RMSE)** | 1.2099 °C | **0.6973 °C** | **-42.37%** (Sensitivitas outlier berkurang) |
| **Koefisien Determinasi ($R^2$)** | 0.8936 | **0.9647** | **+7.96%** (Variansi terjelaskan 96.5%) |
| **Korelasi Pearson ($r$)** | 0.9522 | **0.9822** | **+3.15%** (Kesesuaian pola linear sangat tinggi) |
| **Mean Bias Error (MBE)** | -0.2641 °C | **+0.0134 °C** | Bias sistematik mendekati nol (*unbiased*) |

*Diagnostic Plot:* `Met_ML_Training/_2_Tavg_Correction_ML_Model/best_model_tavg/TAVG_Correction_evaluation_plot.png`

```bash
# 1. Train, Cross-Validate, and Auto-Promote Best Tavg Model
python Met_ML_Training/_2_Tavg_Correction_ML_Model/main.py --compare

# 2. Apply Best Tavg Model for Batch Inference on Pekalongan Dataset
python Met_ML_Training/_2_Tavg_Correction_ML_Model/apply_best_tavg_model.py \
  --input Met_ML_Training/_DATASET_NEW/_ML_DATA/pekal_tavg_raw.parquet \
  --output Met_ML_Training/_DATASET_NEW/_ML_DATA/pekal_tavg_result_raw.parquet \
  --target-col mswx_tavg_corrected
```

##### M. Stage 8: Temperature HRES Spatial Error Interpolation Benchmark, Blending, & NetCDF Generation (`pekalongan_1km.nc`)
Evaluates 10 spatial error interpolation schemes via daily LOOCV elevation-detrended benchmark, applies the winning scheme across all 2,500 Pekalongan grid points, then computes blended temperature, outputting to `_DATASET_NEW/_PKLG_DATA/blend.parquet` with feature columns matching `pekalongan_1km.nc`. Runs automated comparative analysis in `_2_HRES_Data/analysis/`, backs up the previous NetCDF version to `backup/{version_date}_pekalongan_1km.nc`, and converts `blend.parquet` to the newly updated NetCDF4 dataset `_DATASET_NEW/_PKLG_DATA/pekalongan_1km.nc`:
```bash
python Met_ML_Training/_3_Tavg_HRES_PKLG/main.py
```

##### N. Stage 10: Automated Data Retention Housekeeping (> 3 Months / 90 Days Lifecycle)
Automatically prunes raw/intermediate files in `_DATA_GCM_S2S/RAW`, `_DATA_MSWEP`, `_DATA_MSWX`, `_DATA_AWS/RAW`, and `_DATA_AWS/DAILY` whose age exceeds 3 months (90 days):
```bash
# Preview files that will be deleted without modifying the filesystem (Simulation)
python Met_ML_Training/_0_Data_Retrieval/housekeeping.py --dry-run

# Run active pruning (> 90 days / 3 months)
python Met_ML_Training/_0_Data_Retrieval/housekeeping.py --retention-days 90

# Or execute automatically at the end of the Master Orchestrator run
python Met_ML_Training/_0_Data_Retrieval/master_retrieval_orchestrator.py --auto-cleanup --cleanup-retention-days 90
```

---














### 2. Deep Learning Model Training (`S2S_DL_Training`)

Trains the Super-Resolution Deep Residual Network (SRDRN) to downscale coarse Global Climate Model (GCM) forecasts (5×5 grid, ~1.5°) into high-resolution gridded fields (60×60 grid, ~1 km) over Pekalongan across all 34 S2S lead-time steps:

```bash
# Train complete model suite across all GCMs and lead times (Step 1 to 34)
python S2S_DL_Training/main.py

# Or invoke programmatically for specific models and step windows:
python -c "from main import main; main(gcm_list=['KMA'], step_range=(27, 27), epochs=500, patience=20)"
```

#### 🔬 Key Architectural & Scientific Highlights:
- **ResNet Backbone with Skip Connections:** 16 Deep Residual Blocks with 2D convolutions, Batch Normalization, and PReLU activations (*Ledig et al., 2017; Stengel et al., 2020*).
- **Dual-Attention Mechanism:**
  - *Spatial Attention Module:* $1\times 1$ convolutions with Tanh and Sigmoid gating to prioritize coastal boundaries and steep orographic transition zones.
  - *Channel Attention (Squeeze-and-Excitation / SEBlock):* Adaptive channel recalibration via global average pooling and dense gating (*Hu et al., 2018*).
- **Terrain DEM Fusion:** Incorporates high-resolution SRTM 30m Digital Elevation Model features directly into the latent representation to condition the network on local orographic lifting (*Vandal et al., 2017; Sha et al., 2020*).
- **Multi-Variate Physical Conditioning:** Ingests 7 physical channels—(1) GCM Precipitation, (2) Perturbed Member Indicator, (3) Sine Julian Day, (4) Cosine Julian Day, (5) 2m Temperature (T2M), (6) 2m Dewpoint Temperature (D2M), and (7) Surface Solar Radiation Downwards (SRDS)—leveraging large-scale thermodynamic circulation signals (*Maraun & Widmann, 2018*).
- **Zero-Leakage `GroupShuffleSplit` by Date:** All ensemble members and control forecasts sharing the same valid forecast date are strictly isolated into either Train (80%) or Validation (20%), preventing temporal autocorrelation and member-tiling leakage (*Roberts et al., 2017*).
- **Asymmetric Multi-Quantile Loss:** Compound objective combining Pinball Loss ($\tau \in \{0.5, 0.7, 0.8, 0.9, 0.99\}$), Mean Absolute Error (MAE), and Structural Similarity Index Measure (SSIM) to aggressively penalize extreme precipitation underforecasting (*Koenker & Bassett, 1978; Wang et al., 2004*).
- **Standardized Multi-Tier Verification:** Evaluated via continuous hydrological criteria (Kling-Gupta Efficiency / KGE, Pearson CC, RMSE, MAE), WMO Contingency metrics (POD, FAR, CSI, ETS), and multiscale spatial neighborhood verification (Fractions Skill Score / FSS, *Roberts & Lean, 2008*).

---

### 3. Operational Real-Time Forecasting (`S2S_Ops`)

Executes the automated daily operational pipeline (Speedtest Check ➔ CDS API Pulling ➔ Deep Learning Downscaling ➔ Ensemble Probability Products ➔ Station Point CSV Extraction):
```bash
python S2S_Ops/main.py
```

To render spatial visualization maps with Cartopy coastline overlays:
```bash
python S2S_Ops/visualize.py
```

#### D. Run Operational Housekeeping & Cache Cleanup
Performs automated log rotation, cleans orphaned index/temp files, monitors disk space, and purges GPU/RAM caches:
```bash
python S2S_Ops/housekeeping.py --retention-days 30 --min-disk-free 15.0
```

---


## 🛡️ Quality Control (QC) & Data Integrity Standards

The AWS data processing engine enforces a 6-stage meteorological validation protocol before daily aggregation:

| QC Stage | Description | Action Taken |
|---|---|---|
| **1. Physical Range Check** | Validates limits (Air Temp: $[-10^\circ\text{C}, 50^\circ\text{C}]$, RH: $[0\%, 100\%]$, Rain: $[0, 300\text{ mm/hr}]$) | Replaces invalid sensor values with `NaN` |
| **2. Logical Consistency** | Ensures $T_{\text{dew}} \le T_{\text{air}}$ and non-negative rainfall ($Precip \ge 0$) | Clamps $T_{\text{dew}} = T_{\text{air}}$ if $T_{\text{dew}} > T_{\text{air}}$ |
| **3. Spike Check** | Filters abrupt hourly delta jumps ($|\Delta T| > 10^\circ\text{C}/\text{hr}$, $|\Delta RH| > 45\%/\text{hr}$) | Flags spike as `NaN` |
| **4. Flatline / Freeze Check** | Identifies persistent stuck non-zero sensor readings ($\ge 6\text{ hrs}$) | Flags stuck values as `NaN` |
| **5. Hampel Outlier Filter** | Identifies statistical anomalies using rolling median ($3 \times 1.4826 \times \text{MAD}$) | Flags outliers as `NaN` |
| **6. Short-Gap Imputation** | Time-aware linear interpolation for short missing gaps ($\le 3\text{ hrs}$) | Imputes short missing records |
| **Completeness Threshold** | Requires at least **80% valid hourly data** ($\ge 19$ of 24 hours) per day | Drops incomplete daily summary to `NaN` |

---

## 📊 Storage Retention & Version Control Policy

### 1. Data Storage Architecture
- **RAW Observations**: Saved per station under `_DATA_AWS/RAW/<station_id>/<YYYY-MM-DD>.csv` containing the 7 target columns: `['Hour', 'Temp (°F)', 'Dew Point Temp (°F)', 'RH (%)', 'Precip Rate (in)', 'Precip Acc (in)', 'Date']`.
- **DAILY Datasets**: Cleaned metric datasets saved under `_DATA_AWS/DAILY/<station_id>.csv`.
- **Operational Cache Cleanup**: Temporary `.grib` and `.idx` files are automatically deleted after NetCDF conversion, with a rolling 10-day retention policy for processed operational forecast grids.

### 2. Git & Version Control Tracking Standards
To keep the repository clean and efficient, `.gitignore` excludes heavy transient and generated outputs while preserving all essential input baselines:
- **Tracked in Git**:
  - All source code, configs, test scripts, and documentation (`README.md`, `requirements.txt`, `.env.example`).
  - Baseline reference datasets (`Met_ML_Training/_DATASET_V0/` containing DEM GeoTIFF, Coastline Shapefiles, and ground truth NetCDFs).
  - Target station metadata (`active_weather_stations.csv`, `link.txt`, `aws_pekal.csv`).
  - Directory structures via `.gitkeep`.
- **Excluded from Git (`.gitignore`)**:
  - API secrets & environment variables (`.env`, `.env.*`, `.cdsapirc`).
  - Daily transient operational forecast runs (`S2S_Ops/RAW/`, `S2S_Ops/PROCESSED/`, `S2S_Ops/HRES/`, `S2S_Ops/PROB-HRES/`, `S2S_Ops/VIZ/`).
  - Raw crawled hourly chunks (`Met_ML_Training/_DATASET_NEW/_DATA_AWS/RAW/`, `_DATA_GCM_S2S/RAW/`).
  - Ephemeral model checkpoints, weights, and training runs (`checkpoints/`, `runs/`, `saved_models/`, `*.ckpt`).
  - Model evaluation figures, plots, and test exports (`eval_results/`, `figures/`, `plots/`, `results/`, `output/`).
  - System logs, index caches, and progress trackers (`*.log`, `*.idx`, `*.tmp`, `*.temp`, `gcms2s_progress.json`, `station_progress.json`).

---

## 📜 License & Citation

Developed for climate monitoring and operational subseasonal forecasting in Pekalongan Regency, Central Java. All rights reserved.

