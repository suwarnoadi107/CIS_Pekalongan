# Wunderground Forecast Retriever (`IPEKAL5`, `IPEKAL6`, `IPEKAL7`, `IPEKAL8`)

This directory contains a Python system to retrieve the **Daily Forecast** and **All Hourly Forecast** data for stations `IPEKAL5`, `IPEKAL6`, `IPEKAL7`, and `IPEKAL8` from Weather Underground and export them to CSV format.

## Stations Covered

| Station ID | Location Name | Coordinates (Lat, Lon) | Elevation | Daily Forecast URL | Hourly Forecast URL |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`IPEKAL5`** | Krapyak, ID | `-6.869, 109.691` | 1 m | [Forecast](https://www.wunderground.com/forecast/id/banyumas/IPEKAL5) | [Hourly](https://www.wunderground.com/hourly/id/banyumas/IPEKAL5) |
| **`IPEKAL6`** | Jeruksari, ID | `-6.874, 109.658` | 0 m | [Forecast](https://www.wunderground.com/forecast/id/banyumas/IPEKAL6) | [Hourly](https://www.wunderground.com/hourly/id/banyumas/IPEKAL6) |
| **`IPEKAL7`** | Jolotigo, ID | `-7.077, 109.743` | 236 m | [Forecast](https://www.wunderground.com/forecast/id/banyumas/IPEKAL7) | [Hourly](https://www.wunderground.com/hourly/id/banyumas/IPEKAL7) |
| **`IPEKAL8`** | Simego, ID | `-7.181, 109.707` | 476 m | [Forecast](https://www.wunderground.com/forecast/id/banyumas/IPEKAL8) | [Hourly](https://www.wunderground.com/hourly/id/banyumas/IPEKAL8) |

## Generated CSV Files

### 1. Per-Station CSV Files
- **Daily Forecast (11 days per station):**
  - `daily_forecast_ipekal5.csv`
  - `daily_forecast_ipekal6.csv`
  - `daily_forecast_ipekal7.csv`
  - `daily_forecast_ipekal8.csv`
- **Daily Daypart (Day/Night) Forecast (21 half-days per station):**
  - `daily_daypart_forecast_ipekal5.csv`
  - `daily_daypart_forecast_ipekal6.csv`
  - `daily_daypart_forecast_ipekal7.csv`
  - `daily_daypart_forecast_ipekal8.csv`
- **All Hourly Forecast (240 hours / 10 days per station):**
  - `hourly_forecast_ipekal5.csv`
  - `hourly_forecast_ipekal6.csv`
  - `hourly_forecast_ipekal7.csv`
  - `hourly_forecast_ipekal8.csv`

### 2. Combined All-Station CSV Files
- `daily_forecast_all_stations.csv` (44 rows total across `IPEKAL5`–`IPEKAL8`)
- `daily_daypart_forecast_all_stations.csv` (84 rows total across `IPEKAL5`–`IPEKAL8`)
- `hourly_forecast_all_stations.csv` (960 rows total across `IPEKAL5`–`IPEKAL8`)

## Usage

Run for all 4 stations (`IPEKAL5`, `IPEKAL6`, `IPEKAL7`, `IPEKAL8`) with default settings (Metric units `°C`, `mm`, `km/h`, `hPa`, 10-day forecast):

```bash
python3 fetch_wunderground_forecast.py
```

### Options

```bash
# Retrieve specific stations only
python3 fetch_wunderground_forecast.py --stations IPEKAL5 IPEKAL8

# Retrieve up to 15 days (360 hours per station) of forecast data
python3 fetch_wunderground_forecast.py --period 15day

# Retrieve in Imperial units (°F, in, mph, inHg)
python3 fetch_wunderground_forecast.py --units e

# Specify a custom output directory
python3 fetch_wunderground_forecast.py --output-dir ./output
```
