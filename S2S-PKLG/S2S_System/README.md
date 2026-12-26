# S2S-PKLG: Unified Sub-Seasonal to Seasonal Climate Modeling System

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![CF Convention](https://img.shields.io/badge/NetCDF-CF--1.8%20Compliant-008080.svg)](https://cfconventions.org/)
[![License](https://img.shields.io/badge/License-BMKG%20%2F%20Research-green.svg)]()

A comprehensive, operational-grade **Sub-seasonal to Seasonal (S2S) Climate Downscaling, Bias Correction, and Multi-Parameter Forecasting System** designed specifically for **Pekalongan Regency, Central Java, Indonesia** at a ultra-high **1 km × 1 km spatial resolution (50 × 50 grid cells)**.

> [!TIP]
> **Production Deployment SOP**: Untuk panduan lengkap deployment di server produksi, konfigurasi Cron Job, spesifikasi hardware, dan SOP pemeliharaan, baca [**DEPLOYMENT.md**](DEPLOYMENT.md).

---

## 📑 Table of Contents
1. [System Architecture Overview](#-system-architecture-overview)
2. [Subsystems & Scientific Methodologies](#-subsystems--scientific-methodologies)
   - [S2S_Precip (Precipitation)](#1-s2s_precip-precipitation)
   - [S2S_Tavg, S2S_Tmin, S2S_Tmax (Thermal Variables)](#2-s2s_tavg-s2s_tmin-s2s_tmax-thermal-variables)
   - [S2S_RH & S2S_D2M (Moisture & Thermodynamics)](#3-s2s_rh--s2s_d2m-moisture--thermodynamics)
   - [S2S_Wind (Magnitude Scaling & Vector Field)](#4-s2s_wind-native-magnitude-scaling-vector-downscaling)
   - [S2S_SSRD (Solar Radiation)](#5-s2s_ssrd-solar-radiation)
3. [Thermodynamic & Physical Sanity Bounds](#-thermodynamic--physical-sanity-bounds)
4. [Directory Structure](#-directory-structure)
5. [Installation & Environment Setup](#-installation--environment-setup)
6. [Operational Usage & CLI Guide](#-operational-usage--cli-guide)
   - [System Health Diagnostic](#1-system-health-diagnostic)
   - [Unified Multi-Parameter NetCDF Export](#2-unified-multi-parameter-netcdf-export)
   - [End-to-End Cross-System Training](#3-end-to-end-cross-system-training)
   - [Automated Deep Learning Training Pipelines](#4-automated-deep-learning-training-pipelines)
   - [Operational Real-Time Forecasting Cycle](#5-operational-real-time-forecasting-cycle)
7. [Cloud-Native Zarr Storage & Rationalized Products](#-cloud-native-zarr-storage--rationalized-products)
8. [Master Output Data Specifications](#-master-output-data-specifications)
9. [Authors & Institutional Context](#-authors--institutional-context)

---

## 🌍 System Architecture Overview

The **S2S-PKLG** platform integrates coarse global ensemble prediction systems (ECMWF, KMA, JMA) from the WWRP/WCRP S2S Project, combining them with multi-source satellite reanalyses (ERA5, MSWX, CHIRPS-V3, MSWEP), SRTM 30m Digital Elevation Models (DEM), and ground-truth Automatic Weather Stations (AWS BMKG & Wundermap PWS) across Central Java.

```mermaid
flowchart TD
    subgraph INGESTION["1. Multi-Source Ingestion"]
        GCM["GCM S2S Ensembles<br/>(KMA, JMA, ECMWF 1-34 Days)"]
        SAT["Satellite & Reanalysis<br/>(ERA5, MSWX, CHIRPS-V3, MSWEP)"]
        DEM["High-Res Topography<br/>(SRTM 30m DEM, Relief, Distance to Coast)"]
        AWS["Station Observations<br/>(BMKG AWS & Wundermap PWS)"]
    end

    subgraph STAGE1["2. Machine Learning Bias Correction (1km)"]
        ML_TRAIN["Stacked Ensemble Learning<br/>(LGBM + XGBoost + CatBoost + Ridge)"]
        MAG_SCALE["Vector Magnitude Scaling<br/>(Unit Direction Preservation)"]
        IDW_RES["2D Residual Blending<br/>(IDW Orde 3 Inverse Distance Weighting)"]
    end

    subgraph STAGE2["3. Deep Learning Super-Resolution (SRDRN)"]
        SRDRN["Super-Resolution Deep Residual Network<br/>(16 ResBlocks + Spatial Attention + DEM Channel)"]
        TEMP_ENC["Temporal Encoding<br/>(Sin/Cos Day-of-Year Harmonics)"]
    end

    subgraph POST["4. Post-Processing & Master Export"]
        BOUNDS["Thermodynamic Consistency Engine<br/>(Tmin ≤ Tavg ≤ Tmax, Td ≤ Tavg, WS ≥ 0)"]
        NC_OUT["Master CF-1.8 NetCDF4<br/>(pekalongan_climate_1km.nc - 10 Parameters)"]
    end

    INGESTION --> STAGE1
    STAGE1 --> STAGE2
    STAGE2 --> POST
```

---

## 🔬 Subsystems & Scientific Methodologies

### 1. `S2S_Precip` (Precipitation)
- **Predictors**: CHIRPS-V3, MSWEP, ERA5 Total Precipitation, multi-day running sums (`MSWEP_sum3`, `CHIRPSV3_sum3`), topographic elevation, relief, and distance to coastline.
- **Predictand**: Ground truth daily accumulated precipitation ($mm/\text{day}$).
- **Blending**: Two-stage hybrid blending combining Stacking Regressor predictions with 2D Inverse Distance Weighting (IDW Orde 3) residual field.
- **DL Downscaling**: SRDRN with pixel-shuffle and spatial attention conditioned on coarse GCM `tp` and auxiliary solar radiation `srds`.

### 2. `S2S_Tavg`, `S2S_Tmin`, `S2S_Tmax` (Thermal Variables)
- **Predictors**: Coarse 2m temperature (`t2m`), MSWX, elevation lapse rate ($\Gamma \approx 6.5^\circ\text{C}/\text{km}$), topographic hillshade, relief at 10km, distance to coast, and annual cycle harmonics ($\sin\theta, \cos\theta$).
- **Multi-Level Temperature Consistency**:
  - `S2S_Tavg`: Mean daily temperature downscaling with MAE+SSIM loss function.
  - `S2S_Tmin` & `S2S_Tmax`: Extreme daily bounds modeled with residual elevation adjustments and tropical categorical threshold metrics ($[18, 20, 22, 24, 26]^\circ\text{C}$ for Tmin; $[28, 30, 32, 34, 36, 38]^\circ\text{C}$ for Tmax).

### 3. `S2S_RH` & `S2S_D2M` (Moisture & Thermodynamics)
- **Relative Humidity (`rh_corr`)**: Downscaled and constrained within $[0, 100]\%$.
- **Thermodynamic Dew Point (`d2m_corr`)**: Derived directly via the **August-Roche-Magnus** thermodynamic formulation:
  $$\gamma(T, RH) = \frac{b \cdot T_{\text{avg}}}{c + T_{\text{avg}}} + \ln\left(\frac{RH}{100}\right)$$
  $$T_d = \frac{c \cdot \gamma(T, RH)}{b - \gamma(T, RH)}$$
  *Constants (WMO / Sonntag 1990)*: $b = 17.625$, $c = 243.04^\circ\text{C}$.
  *Constraint*: $T_d \le T_{\text{avg}}$ (dew point depression $\ge 0$).

### 4. `S2S_Wind` (Native Magnitude Scaling & Vector Downscaling)
Traditional vector averaging ($u$ and $v$ predicted separately) causes severe scalar attenuation due to cancellation in complex coastal breeze systems. **S2S_Wind** utilizes **Native 3-Stage Magnitude Scaling**:
1. **Scalar Wind Speed ML Model**: Predicts true scalar magnitude $WS_{\text{corr}} \ge 0$ directly trained on AWS cup/ultrasonic anemometers:
   $$WS_{\text{ml}} = f_{\text{Stacking}}(u_{\text{ERA5}}, v_{\text{ERA5}}, WS_{\text{ERA5}}, \text{elev}, \text{relief}, \text{dist\_coast})$$
2. **Directional Unit Vector Preservation**: Coarse vector components yield orientation without magnitude bias:
   $$\hat{e}_u = \frac{u}{\sqrt{u^2 + v^2} + \epsilon}, \quad \hat{e}_v = \frac{v}{\sqrt{u^2 + v^2} + \epsilon}$$
3. **High-Resolution Vector & Direction Reconstruction**:
   $$u_{10,\text{corr}} = WS_{\text{corr}} \cdot \hat{e}_u, \quad v_{10,\text{corr}} = WS_{\text{corr}} \cdot \hat{e}_v$$
   $$WD_{\text{corr}} = \left(\text{atan2}(-u_{10,\text{corr}}, -v_{10,\text{corr}}) \cdot \frac{180}{\pi} + 360\right) \pmod{360}$$

### 5. `S2S_SSRD` (Solar Radiation)
- Predicts daily surface solar downward radiation ($W/m^2$) constrained to strictly non-negative values ($SSRD \ge 0$).

---

## ⚖️ Thermodynamic & Physical Sanity Bounds

The master export orchestrator (`export_unified_climate_nc.py`) rigorously validates and enforces physical relationships across all parameters before saving:

| Parameter | Variable | Physical Law / Governing Constraint | Valid Range |
| :--- | :--- | :--- | :--- |
| **Precipitation** | `prec_corr` | Mass conservation (non-negative accumulation) | $\ge 0.0\text{ mm/day}$ |
| **Relative Humidity** | `rh_corr` | Thermodynamic saturation limit | $0.0\% \le RH \le 100.0\%$ |
| **Minimum Temperature** | `tmin_corr` | $T_{\text{min}} \le T_{\text{avg}} \le T_{\text{max}}$ | $10.0^\circ\text{C} - 32.0^\circ\text{C}$ |
| **Mean Temperature** | `tavg_corr` | $\min(T_{\text{min}}, T_{\text{avg}}) \le T_{\text{avg}} \le \max(T_{\text{max}}, T_{\text{avg}})$ | $15.0^\circ\text{C} - 38.0^\circ\text{C}$ |
| **Maximum Temperature** | `tmax_corr` | $T_{\text{max}} \ge T_{\text{avg}}$ | $24.0^\circ\text{C} - 45.0^\circ\text{C}$ |
| **Dew Point Temperature**| `d2m_corr` | Dew point depression $T_{\text{avg}} - T_d \ge 0$ | $T_d \le T_{\text{avg}}$ |
| **10m Wind Speed** | `ws_corr` | Scalar velocity magnitude | $0.0 \le WS \le 35.0\text{ m/s}$ |
| **Wind Direction** | `wd_corr` | Meteorological azimuth (from north, clockwise) | $0.0^\circ \le WD < 360.0^\circ$ |
| **Solar Radiation** | `srds_corr` | Downwelling radiative flux | $\ge 0.0\text{ W/m}^2$ |

---

## 📂 Directory Structure (3-Pillar Enterprise Architecture)

```
S2S_System/
├── S2S_DataTraining/           # PILLAR 1: Centralized Single Source of Truth Datasets
│   ├── GCM_S2S/                # 24 Processed Zarr Stores (ECMWF, KMA, JMA) & RAW GCM
│   ├── Ground_Truth/           # Master 13-Variable 1km NetCDF & corrected feature parquets
│   ├── Topography/             # SRTM 30m DEM, Coastline shapefiles, Topo parquet
│   ├── Observations/           # AWS BMKG station observations & metadata
│   ├── Reanalysis/             # ERA5, MSWX, CHIRPS, MSWEP regional reanalyses
│   ├── ML_Tabular/             # Tabular training features for bias correction
│   └── Dataset_V0/             # Preserved historical baseline dataset & archive
│
├── S2S_ModelTraining/          # PILLAR 2: Model Training & Super-Resolution Downscaling
│   ├── S2S_Precip/             # Precipitation subsystem (SRDRN DL + CatBoost/LGBM ML)
│   ├── S2S_Tavg/               # Mean Air Temperature subsystem
│   ├── S2S_Tmin/               # Minimum Air Temperature subsystem
│   ├── S2S_Tmax/               # Maximum Air Temperature subsystem
│   ├── S2S_Wind/               # Wind Speed & Vector Fields subsystem (Magnitude Scaling)
│   ├── S2S_D2M/                # Thermodynamic Dew Point Temperature subsystem
│   ├── S2S_RH/                 # Relative Humidity dedicated subsystem
│   ├── S2S_SSRD/               # Surface Solar Radiation Downwards subsystem
│   └── train_sequential_s2s_master.py # Master sequential training supervisor (816 models)
│
├── S2S_Operational/            # PILLAR 3: Real-Time Operational Production Engine
│   ├── Pulling/                # Automated ECMWF CDS API pulling & preprocessing
│   ├── Predict/                # Real-time multi-variable downscaling, Physical Governor, & products
│   ├── Output/                 # Isolated single Master Zarr per variable (<var>_operational.zarr)
│   ├── zarr_storage.py         # Cloud-Native Zarr storage engine (Option B ensemble stats)
│   ├── main_operational.py    # Central operational orchestrator CLI
│   └── config_operational.py   # Central operational orchestrator configuration
│
├── crosscheck_system_health.py # 5-Pillar System Health & Spatio-Temporal Audit Tool
├── export_unified_climate_nc.py# Master CF-1.8 NetCDF4 consolidating exporter
├── run_unified_s2s.py          # Unified CLI cross-system runner & orchestrator
├── pekalongan_climate_1km.nc   # Master consolidated NetCDF dataset (symlinked)
├── requirements.txt            # Unified Python dependency specification
├── .gitignore                  # Git ignore rules for cache, binary and raw datasets
└── .gitattributes              # Git LFS binary tracking & line endings specification
```

---

## 💻 Installation & Environment Setup

### 1. Clone Repository & Setup Git LFS
```bash
git clone https://github.com/adward0609/S2S-PKLG.git
cd S2S-PKLG/S2S_System
git lfs install
git lfs pull
```

### 2. Create Conda Environment
```bash
conda create -n climate_pekal python=3.13 -y
conda activate climate_pekal
```

### 3. Install Required Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Operational Usage & CLI Guide

### 1. System Health Diagnostic
Check CUDA availability, disk storage, NetCDF ground-truth files, ML models, and trained neural network weights across all 8 sub-modules:
```bash
python run_unified_s2s.py --mode health
```

### 2. Unified Multi-Parameter NetCDF Export
Consolidate all meteorological variables into the CF-compliant `pekalongan_climate_1km.nc`:
```bash
python export_unified_climate_nc.py
# Or via orchestrator:
python run_unified_s2s.py --mode export-nc
```

### 3. End-to-End Cross-System Training
Run the complete pipeline sequentially across all sub-systems with automatic memory clearing and smart pass-through:
```bash
python run_unified_s2s.py --mode train \
  --start-date 2025-09-01 \
  --end-date 2025-09-30 \
  --skip-discovery \
  --skip-selection \
  --dl-epochs 100 \
  --dl-start-step 1 \
  --dl-end-step 34
```

### 4. Automated Deep Learning Training Pipelines
Each subsystem includes an isolated, memory-safe, multi-process training manager that auto-skips finished steps and retries upon failure:

```bash
# S2S_Wind (Wind Speed & Direction)
python S2S_Wind/S2S_DL_Training/train_pipeline_wind.py --gcms KMA JMA ECMWF

# S2S_Tmin (Minimum Temperature)
python S2S_Tmin/S2S_DL_Training/train_pipeline_tmin.py --gcms KMA JMA ECMWF

# S2S_Tmax (Maximum Temperature)
python S2S_Tmax/S2S_DL_Training/train_pipeline_tmax.py --gcms KMA JMA ECMWF

# S2S_Tavg (Mean Temperature)
python S2S_Tavg/S2S_DL_Training/train_pipeline_tavg.py --gcms KMA JMA ECMWF
```

### 5. Master 8-Subsystem Sequential Training Runner
Execute the complete retraining cycle across all 8 subsystems in strict sequential order:
```bash
# Run full 8-subsystem retraining cycle under active cycle lock:
python train_pipeline_master_s2s.py

# Check current cycle lock status, retrieval window, and completed subsystems:
python train_pipeline_master_s2s.py --status

# Force reset and initialize a new cycle lock:
python train_pipeline_master_s2s.py --force-new-cycle
```

### 6. Full End-to-End Simulation & Audit Suite
Run the 6-stage verification engine to audit the entire system lifecycle in seconds without waiting for hours of training:
```bash
python simulate_pipeline_e2e.py
```

### 7. Real-Time Operational Production Cycle
Execute the central operational pipeline across all 8 variables to perform daily pulling, deep learning downscaling, physical governor consistency audit, and master Zarr incremental appending:
```bash
# Execute operational forecasting across all 8 subsystems:
python S2S_Operational/main_operational.py --vars all --date 2026-08-23

# Execute specific target variables:
python S2S_Operational/main_operational.py --vars precip tavg rh

# Audit atmospheric physical consistency directly against Master Zarr stores:
python S2S_Operational/Predict/physical_governor.py --date 20260823
```

---

## 🔄 Adaptive Retraining Timeline & Cycle Lock Engine

To eliminate data gaps caused by server maintenance, hardware restarts, or delayed downstream execution, **S2S-PKLG** implements an **Adaptive Timeline Policy** managed by [`training_timeline_policy.py`](file:///mnt/c/Users/adwar/Downloads/S2S-PKLG/S2S_System/training_timeline_policy.py) and [`training_cycle_lock.json`](file:///mnt/c/Users/adwar/Downloads/S2S-PKLG/S2S_System/training_cycle_lock.json).

```mermaid
flowchart TD
    A["1. Detect Last Data Date in Disk<br/>(e.g., 2025-09-30)"] --> B["2. Compute Retrieval Window<br/>Start: Last Date + 1 Day (2025-10-01)<br/>Cutoff: Last Day of Prev Month (2026-08-31)"]
    B --> C["3. Lock Training Cycle<br/>(training_cycle_lock.json)"]
    C --> D["4. Sequential Retraining Loop<br/>Precip → Tavg → Tmin → Tmax → D2M → RH → SSRD → Wind"]
    D -->|Server Reboots / Interrupts| E{"Cycle Status == IN_PROGRESS?"}
    E -->|Yes| F["Resume with Identical Cutoff Date<br/>(Zero Temporal Drift Across Subsystems)"]
    F --> D
    D -->|All 8 Done| G["Mark Cycle COMPLETED<br/>Export Master CF-1.8 NetCDF"]
```

### Key Guarantees:
1. **Adaptive Timeline Ingestion**:
   - **Start Date**: Automatically anchored to `latest_existing_data + 1 day` (e.g., `2025-10-01`).
   - **Cutoff Date**: Dynamically set to the final day of the previous calendar month (e.g., `2026-08-31` when executed in September 2026).
2. **Server-Maintenance Resilience (Zero Temporal Drift)**:
   - When a cycle is initiated, its parameters are persistently locked into [`training_cycle_lock.json`](file:///mnt/c/Users/adwar/Downloads/S2S-PKLG/S2S_System/training_cycle_lock.json).
   - If the server experiences planned maintenance or unexpected restarts mid-cycle, or if downstream subsystems (`S2S_Wind`) execute months after upstream subsystems (`S2S_Precip`), the system **never drifts**. All 8 subsystems are mathematically guaranteed to train on the **exact same temporal snapshot**.

---

## 💾 Cloud-Native Zarr Storage & Rationalized Products

The **S2S-PKLG** platform utilizes **Cloud-Native Zarr (`.zarr`)** across both training ingestion and operational production:

1. **Coarse GCM Training Ingestion**:
   - 24 `.zarr` stores (8 variables $\times$ 3 GCMs $\times$ Control/Perturbed ensembles) maintained across subsystems.
   - Intermediate NetCDF files and raw GRIB/GRIB2 files are automatically destroyed immediately following Zarr chunking and feature extraction.
   - Multi-source cache purging ensures zero transient file accumulation.

2. **Operational Forecasting Production (Master Zarr Store Tunggal)**:
   - Setiap variabel meteorologi memiliki **1 file Master Zarr Store tunggal** di `S2S_Operational/Output/<Var>/<var>_operational.zarr` (menggantikan format NetCDF lama).
   - Setiap eksekusi harian operasional melakukan append inkremental atau pembaruan idempoten di sepanjang dimensi waktu `time` tanpa membuat file baru terfragmentasi.
   - **Rasionalisasi Opsi B (Ensemble Statistics)**:
     - **Variabel Kontinu (`Tavg`, `Tmin`, `Tmax`, `D2M`, `RH`, `SSRD`, `Wind`)**: Menyimpan 5 statistik ensemble utama (`mean`, `std`, `min`, `max`, `median`) sehingga ukuran data ringkas dan pembacaan sangat cepat.
     - **Variabel Curah Hujan (`Precip`)**: Menyimpan statistik ensemble (`mean`, `std`, `min`, `max`, `median`) ditambah probabilitas ambang batas kategori BMKG (`prob_0_1`, `prob_1_2.5`, `prob_2.5_10`, `prob_10_20`, `prob_20_50`, `prob_50_100`, `prob_100`).

---

## 🎯 Evaluation Thresholds & Meteorological Categorical Verification

Model skill and downscaling fidelity across all 8 subsystems are evaluated against physical ground-truth bounds using continuous (RMSE, MAE, Pearson CC, SSIM) and categorical contingency metrics (CSI, ETS, POD, FAR):

| Subsystem | Target Variable | Unit | Standardized Evaluation Thresholds | Categorical Focus / Extreme Event Detection |
| :--- | :--- | :--- | :--- | :--- |
| **S2S_Precip** | `prec_corr` | $\text{mm/day}$ | `[1.0, 2.5, 10.0, 20.0, 50.0, 100.0]` | Light, Moderate, Heavy, Very Heavy, Extreme Rain |
| **S2S_Tavg** | `tavg_corr` | $^\circ\text{C}$ | `[22.0, 24.0, 26.0, 28.0, 30.0, 32.0]` | Mean Temperature Distribution & Thermal Shifts |
| **S2S_Tmin** | `tmin_corr` | $^\circ\text{C}$ | `[18.0, 20.0, 22.0, 24.0, 26.0]` | Tropical Night Bounds & Nocturnal Cooling |
| **S2S_Tmax** | `tmax_corr` | $^\circ\text{C}$ | `[28.0, 30.0, 32.0, 34.0, 36.0, 38.0]` | Daytime Extreme Heatwaves & Solar Maxima |
| **S2S_D2M** | `d2m_corr` | $^\circ\text{C}$ | `[22.0, 24.0, 26.0, 28.0, 30.0, 32.0]` | Atmospheric Moisture & Condensation Level |
| **S2S_RH** | `rh_corr` | $\%$ | `[40, 50, 60, 70, 75, 80, 85, 90, 95]` | Dry Spells, Discomfort Index, Saturated Fog |
| **S2S_SSRD** | `srds_corr` | $\text{W/m}^2$ | `[50, 100, 150, 200, 250, 300]` | Insolation Classes, Solar Energy Potential |
| **S2S_Wind** | `ws_corr` | $\text{m/s}$ | `[0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]` | Calm, Light Breeze, Moderate, Strong Breeze / Gale |

### Verification Metrics Formulations:
- **Probability of Detection (POD)**: $\text{POD} = \frac{TP}{TP + FN}$ (Hit Rate)
- **False Alarm Ratio (FAR)**: $\text{FAR} = \frac{FP}{TP + FP}$
- **Critical Success Index (CSI)**: $\text{CSI} = \frac{TP}{TP + FP + FN}$ (Threat Score)
- **Equitable Threat Score (ETS)**: $\text{ETS} = \frac{TP - TP_{\text{random}}}{TP + FP + FN - TP_{\text{random}}}$, where $TP_{\text{random}} = \frac{(TP + FN)(TP + FP)}{\text{Total}}$

---

## 📊 Master Output Data Specifications

The master file [`pekalongan_climate_1km.nc`](file:///mnt/c/Users/adwar/Downloads/S2S-PKLG/S2S_System/pekalongan_climate_1km.nc) is formatted according to Climate and Forecast (CF-1.8) conventions:

- **Dimensions**:
  - `Date`: Daily temporal coordinate
  - `lon`: 50 longitude coordinates ($109.41^\circ\text{E}$ to $109.90^\circ\text{E}$, step $0.01^\circ \approx 1\text{ km}$)
  - `lat`: 50 latitude coordinates ($-7.27^\circ\text{S}$ to $-6.78^\circ\text{S}$, step $0.01^\circ \approx 1\text{ km}$)
- **Variables Included**:
  1. `prec_corr`: Daily accumulated precipitation ($mm/\text{day}$)
  2. `rh_corr`: Relative humidity ($\%$)
  3. `tavg_corr`: Mean 2m air temperature ($^\circ\text{C}$)
  4. `tmin_corr`: Minimum 2m air temperature ($^\circ\text{C}$)
  5. `tmax_corr`: Maximum 2m air temperature ($^\circ\text{C}$)
  6. `ws_corr`: 10m wind speed magnitude ($m/s$)
  7. `u10_corr`: 10m zonal (eastward) wind component ($m/s$)
  8. `v10_corr`: 10m meridional (northward) wind component ($m/s$)
  9. `wd_corr`: 10m meteorological wind direction ($^\circ$)
  10. `d2m_corr`: 2m dew point temperature ($^\circ\text{C}$)

---

## 🏛️ Authors & Institutional Context

Developed for high-resolution hydrometeorological forecasting and disaster mitigation in Pekalongan Regency, Central Java.
- **Institution**: Agency for Meteorology, Climatology, and Geophysics (BMKG) & Universitas Diponegoro.
- **Project**: S2S Pekalongan (S2S-PKLG) Climate Downscaling Initiative.
- **Contact**: `suwarnoadi` / `adward0609`.

