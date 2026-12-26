# Automated Water Quality Monitoring (AWQM) Nowcasting System

An automated Python pipeline designed to scrape, prepare, preprocess, impute, and generate **24-hour lead time forecasts (nowcasting)** for water quality parameters and weather observations using ensemble machine learning models.

---

## 📌 Table of Contents
- [System Architecture](#-system-architecture)
- [Key Features](#-key-features)
- [Repository Structure](#-repository-structure)
- [Monitored Stations & Parameters](#-monitored-stations--parameters)
- [Prerequisites & Installation](#-prerequisites--installation)
- [Configuration](#-configuration)
- [Usage Guide](#-usage-guide)
- [Error Handling & Diagnostics](#-error-handling--diagnostics)
- [Module Overview](#-module-overview)

---

## 🏗 System Architecture

The pipeline automates end-to-end data ingestion, cleaning, feature engineering, missing value imputation, and ensemble ML prediction:

```mermaid
flowchart TD
    A[ZCRA Web Portal] -->|Scrape CSV Data| B[obs_raw_1 / Raw CSVs]
    B -->|Schema Mapping & Interpolation| C[obs_raw_2 / Cleaned CSVs]
    C -->|Forecast-Based Imputation| D[obs_raw_3 / Imputed CSVs]
    D -->|Feature Engineering Lags & Rolling Means| E[Data Preprocessing]
    E -->|Predictor Features| F[Ensemble ML Models LT 1-24]
    F -->|Export CSV Predictions| G[forecast_output]
    
    subgraph Error Safety Net
        H[error_handler.py] -->|Generates| I[error_page.html UI]
        H -->|Launches| J[HTTP Web Server :8080]
    end
```

---

## ✨ Key Features

1. **Automated Data Retrieval (`awqs_retrieval.py`)**:
   - Session-authenticated CSRF scraping from the ZCRA portal (`https://zcra.cwssibu.org`).
   - Standardizes raw data responses into contiguous hourly time-series DataFrames up to current hour cutoffs (`max_cutoff`).
   - Automatic deletion of outdated raw CSV files (`cleanup_old_files`).

2. **Data Cleaning & Preparation (`data_preparation.py`)**:
   - Standardizes column names across Automatic Weather Stations (AWS) and Automatic Water Quality (AWQ) sensors.
   - Replaces missing indicator values (`-9999`) with `NaN` and applies datetime-indexed linear interpolation.
   - Restricts active data frames to recent 25-hour observation windows for efficient model ingestion.

3. **Forecast-Based Imputation (`data_matching.py`)**:
   - Fills missing observation records in raw AWQ data by matching timestamps with prior model forecast outputs (`AWQ_Imputation`).

4. **Advanced Feature Engineering (`data_preprocessing.py`)**:
   - Merges AWS weather data with AWQ water quality records based on matching timestamps.
   - Encodes cyclical hourly timestamps using sine and cosine trigonometric transforms ($\sin(2\pi \cdot \text{hour} / 24)$, $\cos(2\pi \cdot \text{hour} / 24)$).
   - Computes 1 to 24-hour time lag features (`_lag1` through `_lag24`).
   - Generates 6-hour and 24-hour rolling averages and rolling maximums for weather parameters.

5. **24-Hour Ensemble ML Forecasting (`nowcast.py`)**:
   - Loads pre-trained ensemble model pipelines across 24 lead-time steps (`LT-1` to `LT-24`).
   - Adapts model predictions using `NumpyPredictorWrapper` for array compatibility.
   - Supports ensemble algorithms: Random Forest, Gradient Boosting, XGBoost, LightGBM, CatBoost, AdaBoost, Bagging, and Linear Regression.
   - Generates nowcast output files in `forecast_output/{station}/{variable}/Output_YYYYMMDD_HHMM.csv`.

6. **Hybrid Bias Correction Engine (`bias_correction.py`)**:
   - Integrates 864 tournament-selected bias correction models across stations and lead times.
   - Automatically supports 7-feature initial-condition injection ($T_0$: `var_now`, `delta_now`, `forecast_delta`) and 4-feature legacy models.
   - Applies Adaptive Shrinkage Weighting ($\alpha$) based on historical validation MAE improvement.
   - Strictly enforces physical domain boundary clamping (e.g., $DO \ge 0$, $0 \le pH \le 14$, $10 \le \text{Temp} \le 45^\circ\text{C}$).

7. **Glassmorphic HTML Error Reporting (`error_handler.py`)**:
   - Traps unhandled exceptions across the entire execution flow.
   - Generates an interactive, dark-mode HTML diagnostic page (`error_page.html`).
   - Spawns a background HTTP server at `http://localhost:8080` to display error details, stack traces, and downloadable JSON logs.

8. **Comprehensive Codebase Docstrings**:
   - 100% Google-style docstrings across all modules, classes, methods, and functions.
   - Includes detailed type hints, arguments (`Args`), return values (`Returns`), exceptions (`Raises`), and class attributes (`Attributes`).


---

## 📁 Repository Structure

```
AWQM_NOWCAST/
├── __init__.py               # Package initialization & docstrings
├── config.py                 # System paths, station lists, and parameter definitions
├── awqs_retrieval.py         # Automated data scraper & CSV standardizer
├── awqs_retrieval_v0.py      # Legacy retrieval script
├── data_preparation.py       # Data cleaning, interpolation, and hourly alignment
├── data_preprocessing.py      # Feature engineering (lags, cyclical hours, rolling stats)
├── data_matching.py           # Missing data imputation using past predictions
├── nowcast.py                # Ensemble model loading and 24-hour prediction engine
├── bias_correction.py       # HybridBiasCorrector post-processing engine
├── error_handler.py          # Exception handler, error page generator & web server
├── main.py                   # Main pipeline execution orchestrator
├── requirements.txt          # Python package dependencies
├── .env                      # Environment credential configuration
├── .gitignore                # Git ignore rule definitions
├── pipeline.drawio           # Pipeline flowchart diagram
├── obs_raw_1/                # Initial scraped raw CSV files
├── obs_raw_2/                # Standardized and interpolated CSV files
├── obs_raw_3/                # Imputed CSV files
├── NOWCAST_MODEL/            # Pre-trained ML ensemble model binaries (480 .pkl)
├── CORRECTION_MODEL/         # Deployed tournament-winning bias correction models (864 .pkl)
└── forecast_output/          # Exported nowcast prediction CSV files
```

---

## 📡 Monitored Stations & Parameters

### Monitoring Stations
- **AWS Stations**:
  - `AWS1`: AWS ZCRA-1 - Kelurahan Krapyak, Pekalongan
  - `AWS2`: AWS ZCRA-2 - B. Desa Jeruksari, Pekalongan
  - `AWS3`: AWS ZCRA-3 - B. Desa Jolotigo, Pekalongan
  - `AWS4`: AWS ZCRA-4 - B. Desa Simego, Pekalongan
- **AWQ Stations**:
  - `AWQ1`: AWQ ZCRA-1 - Kualitas Air Jeruksari Utara, Pekalongan
  - `AWQ2`: AWQ ZCRA-2 - Kualitas Air Jeruksari Selatan, Pekalongan
  - `AWQ3`: AWQ ZCRA-3 - Kualitas Air Degayu, Pekalongan

### Target Water Quality Parameters
- **Tidal Height**: `Pasang Surut (cm)`
- **Water Temperature**: `Suhu Air (C)`
- **pH Level**: `pH`
- **Dissolved Oxygen**: `DO (mg/L)`
- **Biological Oxygen Demand**: `BOD5 (mg/L)`
- **Chemical Oxygen Demand**: `COD (mg/L)`
- **Salinity**: `Salinitas (ppt)`
- **Total Dissolved Solids**: `TDS (ppm)`
- **Electrical Conductivity**: `EC (µS/cm)`

---

## ⚙️ Prerequisites & Installation

### Prerequisites
- **Python 3.10+**
- Linux / WSL / Windows environment

### Installation Steps

1. Clone the repository and navigate to the project directory:
   ```bash
   git clone <repository_url>
   cd AWQM_NOWCAST
   ```

2. Create and activate a Python virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🔧 Configuration

Create or update the `.env` file in the root project directory with your ZCRA authentication credentials:

```env
ZCRA_URL=https://zcra.cwssibu.org/data
ZCRA_EMAIL=your.email@example.com
```

Key runtime variables can be customized in `config.py`:
- `temporary_time_nowcast`: Clean-up interval window for old temporary files (default: 6 hours).
- Station lists & variable definitions (`awq1_variables`, `awq2_variables`, `weather_cols`).

---

## 🚀 Usage Guide

### Running the Full Automated Pipeline

To run the complete data retrieval, cleaning, feature engineering, and 24-hour prediction process:

```bash
python main.py
```

### Running Individual Pipeline Modules

You can also import and execute specific modules in custom scripts:

```python
from data_preparation import DataPreparation
from data_preprocessing import DataPreprocessing
from nowcast import DoNowcast

# 1. Clean raw observations
prep = DataPreparation()
prep.prepare_all_data()

# 2. Preprocess features for a station
preproc = DataPreprocessing(awq_station='AWQ1', aws_station='AWS2')
raw = preproc.load_data(variable='DO (mg/L)')
data, features = preproc.preprocess(awqs=raw)

# 3. Execute 24-hour nowcast prediction
engine = DoNowcast(awqs=data, awq_station='AWQ1', aws_station='AWS2', variable='DO (mg/L)')
engine.nowcast_24_hours()
```

---

## 🚨 Error Handling & Diagnostics

If an unexpected exception occurs during any stage of pipeline execution, `error_handler.py` automatically:

1. Formats a full traceback log.
2. Generates an interactive dark-mode HTML file (`error_page.html`).
3. Launches a background web server at **`http://localhost:8080`**.

### Error Page Features:
- **Diagnostic Cards**: Shows pipeline stage, target station, parameter, and timestamp.
- **Copyable Traceback**: One-click clipboard copy for quick debugging.
- **JSON Diagnostics Export**: Download raw error logs formatted as JSON.

---

## 📖 Module Overview

| Module | Description |
| :--- | :--- |
| [`__init__.py`](file:///mnt/c/Users/adwar/Downloads/AWQM_NOWCAST/__init__.py) | Package initialization file providing module overview and system architecture docstrings. |
| [`config.py`](file:///mnt/c/Users/adwar/Downloads/AWQM_NOWCAST/config.py) | Central configuration for folder paths, station names, target variables, and weather predictors. |
| [`awqs_retrieval.py`](file:///mnt/c/Users/adwar/Downloads/AWQM_NOWCAST/awqs_retrieval.py) | Scrapes observation CSVs from ZCRA with CSRF authentication, standardizes schemas, and trims timestamp cutoffs. |
| [`awqs_retrieval_v0.py`](file:///mnt/c/Users/adwar/Downloads/AWQM_NOWCAST/awqs_retrieval_v0.py) | Legacy v0 retrieval module fetching raw observation data files directly to disk. |
| [`data_preparation.py`](file:///mnt/c/Users/adwar/Downloads/AWQM_NOWCAST/data_preparation.py) | Standardizes sensor schemas, cleans `-9999` indicators, interpolates missing values, and extracts 25h windows. |
| [`data_matching.py`](file:///mnt/c/Users/adwar/Downloads/AWQM_NOWCAST/data_matching.py) | Imputes missing raw observation data using historical model forecast prediction outputs. |
| [`data_preprocessing.py`](file:///mnt/c/Users/adwar/Downloads/AWQM_NOWCAST/data_preprocessing.py) | Merges AWS/AWQ data, constructs sine/cosine hour encodings, lag features (1-24h), and rolling statistics. |
| [`nowcast.py`](file:///mnt/c/Users/adwar/Downloads/AWQM_NOWCAST/nowcast.py) | Loads pickled ensemble ML models and executes 24-hour lead time forecasts (`LT-1` to `LT-24`). |
| [`bias_correction.py`](file:///mnt/c/Users/adwar/Downloads/AWQM_NOWCAST/bias_correction.py) | Executes Hybrid Bias Correction using tournament-winning models with initial-condition injection ($T_0$) & physical clamping. |
| [`error_handler.py`](file:///mnt/c/Users/adwar/Downloads/AWQM_NOWCAST/error_handler.py) | Traps pipeline errors, generates styled HTML diagnostic reports, and launches background HTTP web server. |
| [`main.py`](file:///mnt/c/Users/adwar/Downloads/AWQM_NOWCAST/main.py) | Orchestrates the end-to-end operational pipeline for ingestion, preprocessing, imputation, and forecasting. |

