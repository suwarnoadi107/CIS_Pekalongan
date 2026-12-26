"""
AWQM NOWCAST Package.

This package provides an automated pipeline for Automated Water Quality Monitoring (AWQM)
and Automatic Weather Station (AWS) data retrieval, data cleaning, feature preprocessing,
missing value imputation, and 24-hour ensemble machine learning forecasting (nowcasting).

Modules:
    - awqs_retrieval: Handles web scraping, CSRF token management, raw CSV downloads, and timestamp cutoff standardization.
    - awqs_retrieval_v0: Legacy retrieval module without CSV DataFrame standardization routines.
    - config: Central configuration defining system directories, target stations, variables, and weather predictors.
    - data_preparation: Cleans raw CSV observation data, interpolates missing values, and extracts recent 25-hour windows.
    - data_matching: Imputes missing observation data using historical model forecast outputs.
    - data_preprocessing: Merges AWS weather and AWQ water quality datasets, constructs cyclical time features and lag/rolling statistics.
    - error_handler: Captures execution exceptions, generates styled HTML diagnostic reports, and serves error pages over HTTP.
    - main: Coordinates the end-to-end operational pipeline for data ingestion, preprocessing, imputation, and forecasting.
    - nowcast: Executes machine learning ensemble model inference to produce 24-hour lead time forecasts.
"""

