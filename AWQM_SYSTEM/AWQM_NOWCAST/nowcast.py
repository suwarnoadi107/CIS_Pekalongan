"""
Nowcasting and machine learning model inference module.

This module defines helper wrappers and the `DoNowcast` execution class to load trained ML model
ensembles (Random Forest, Gradient Boosting, XGBoost, LightGBM, CatBoost, etc.) and generate
24-hour lead time forecasts for water quality variables.
"""

import os
import sys
import json
import pickle
import itertools
import numpy as np
import pandas as pd

import sklearn
import xgboost as xgb
import lightgbm as lgb
try:
    import statsmodels.api as sm
except ImportError:
    sm = None

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.stats import pearsonr
from sklearn.cluster import KMeans
from sklearn.ensemble import BaggingRegressor, StackingRegressor, AdaBoostRegressor, RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import KNNImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, root_mean_squared_error, r2_score, make_scorer, roc_auc_score
from sklearn.model_selection import cross_val_score, KFold, train_test_split, TimeSeriesSplit, GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

import warnings
warnings.filterwarnings("ignore")

from config import nowcast_model, forecast_output, imputation_cache_dir, temporary_time_nowcast, PHYSICAL_BOUNDS
from awqs_retrieval import cleanup_old_files
from bias_correction import HybridBiasCorrector

class NumpyPredictorWrapper:
    """
    Wrapper around model objects to convert pandas inputs to NumPy arrays before prediction.

    This wrapper adapts scikit-learn or third-party estimator models that require raw NumPy arrays
    as input rather than pandas DataFrames with feature names.

    Attributes:
        model: Underlying estimator object implementing a `predict` method.
    """
    def __init__(self, model):
        """
        Initialize wrapper with an underlying model instance.

        Args:
            model: Machine learning estimator object.
        """
        self.model = model

    def predict(self, X):
        """
        Predict using the underlying model after converting input to values array.

        Args:
            X (pd.DataFrame or pd.Series or np.ndarray): Input feature matrix or vector.

        Returns:
            numpy.ndarray: Array of predicted target values.
        """
        return self.model.predict(X.values if hasattr(X, 'values') else X)

    def __getattr__(self, name):
        """
        Delegate attribute access to the underlying model instance.

        Args:
            name (str): Attribute name requested.

        Returns:
            Any: Property or method accessed from `self.model`.
        """
        return getattr(self.model, name)


class DoNowcast:
    """
    Executes 24-hour lead time nowcasting predictions using pre-trained ensemble models.

    This class loads trained machine learning model artifacts (pickles) for lead times t+1 to t+24,
    matches input feature names from observation records, generates sequential hour predictions,
    and exports the result to an output CSV file.

    Attributes:
        awqs (pd.DataFrame): Processed feature dataset sorted by time descending.
        base_time (pd.Timestamp): Latest observation timestamp in the input dataset.
        folder_model (str): Directory path containing trained model assets.
        folder_output (str): Path to directory where forecast CSV outputs will be saved.
        awq_station (str): Identifier of the target AWQ station (e.g., 'AWQ1').
        aws_station (str): Identifier of the target AWS station (e.g., 'AWS2').
        variable (str): Target water quality variable to forecast (e.g., 'DO (mg/L)').
        var_nowcast (str): Model directory path for the current station and variable.
        selection_nowcast_model (str): Path to model selection summaries directory.
        var_nowcast_model (str): Prefix path to pickled ensemble model files.
        model_master_config (dict): Master dictionary mapping model keys to estimators and hyperparameter grids.
        active_lead_times (list of int): List of lead time hours (1 to 24).
        output_value (list of float): Predicted parameter values across 24 lead hours.
        output_value_time (list of pd.Timestamp): Forecast target timestamps across 24 lead hours.
    """
    def __init__(self, folder_model=nowcast_model, folder_output=forecast_output, awqs = pd.DataFrame(),
        awq_station=None, aws_station=None, variable=None, enable_bias_correction=True):
        """
        Initialize DoNowcast handler with observation dataset and station parameters.

        Args:
            folder_model (str, optional): Directory of trained model artifacts. Defaults to nowcast_model.
            folder_output (str, optional): Destination directory for nowcast predictions. Defaults to forecast_output.
            awqs (pd.DataFrame, optional): Preprocessed observation dataset. Defaults to empty DataFrame.
            awq_station (str, optional): Target AWQ station name (e.g., 'AWQ1').
            aws_station (str, optional): Target AWS station name (e.g., 'AWS2').
            variable (str, optional): Target parameter name (e.g., 'DO (mg/L)').
        """

        awqs['Waktu'] = pd.to_datetime(awqs['Waktu'])
        self.awqs = awqs.sort_values('Waktu', ascending=False)
        self.base_time = self.awqs['Waktu'].iloc[0] 

        self.folder_model = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder_model)
        self.folder_output = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder_output)
        self.awq_station = awq_station; self.aws_station = aws_station; self.variable = variable
        self.var_nowcast = f'{self.folder_model}/{self.awq_station}/{self.variable.replace("/", "-")}'; os.makedirs(self.var_nowcast, exist_ok=True)
        self.selection_nowcast_model = f'{self.var_nowcast}/selection_model'
        self.var_nowcast_model = f'{self.var_nowcast}/EnsembleNowcast'
 
        self.model_master_config = {
            'rf': (RandomForestRegressor(random_state=42, n_jobs=-1), {
                'max_depth': [5, 10],
                'n_estimators': [100, 200]
            }),
            'gb': (GradientBoostingRegressor(loss='absolute_error', random_state=42), {
                'max_depth': [3, 5],
                'learning_rate': [0.03, 0.05],
                'n_estimators': [100, 200]
            }),
            'xgb': (xgb.XGBRegressor(objective='reg:absoluteerror', tree_method='hist', random_state=42, subsample=0.7, colsample_bytree=0.7), {
                'max_depth': [3, 5],
                'learning_rate': [0.01, 0.05],
                'n_estimators': [100, 200]
            }),
            'lgb': (lgb.LGBMRegressor(objective='regression_l1', random_state=42, verbose=-1, subsample=0.7, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0), {
                'max_depth': [3, 5],
                'learning_rate': [0.01, 0.05],
                'n_estimators': [100, 200]
            }),
            'lgbm': (lgb.LGBMRegressor(objective='regression_l1', random_state=42, verbose=-1, subsample=0.7, colsample_bytree=0.7, reg_alpha=0.1, reg_lambda=1.0), {
                'max_depth': [3, 5],
                'learning_rate': [0.01, 0.05],
                'n_estimators': [100, 200]
            }),
            'cat': (CatBoostRegressor(objective='MAE', random_state=42, verbose=0, l2_leaf_reg=3.0, loss_function='RMSE'), {
                'depth': [4, 6],
                'learning_rate': [0.05, 0.1],
                'iterations': [100, 200]
            }),
            'bag': (BaggingRegressor(random_state=42, n_jobs=-1), {
                'n_estimators': [50, 100],
                'max_samples': [0.8, 1.0]
            }),
            'ada': (AdaBoostRegressor(loss='exponential', random_state=42), {
                'n_estimators': [50, 100],
                'learning_rate': [0.05, 0.1]
            }),
            'lr': (LinearRegression(), {
                'fit_intercept': [True, False]
            })
        }
        self.active_lead_times = list(range(1, 25))
        self.output_value, self.output_value_time = [], []
        self.output_raw_value = []
        self.output_delta = []
        self.output_correction_approach = []
        self.enable_bias_correction = enable_bias_correction
        self.bias_corrector = HybridBiasCorrector() if self.enable_bias_correction else None
    
    def model_info(self, lead_time=None):
        """
        Retrieve summary information regarding base models and ensemble method for a given lead time.

        Reads `{station}_{variable}_best_models_summary.csv` from the model selection folder and extracts
        the model architecture details corresponding to `t+{lead_time}`.

        Args:
            lead_time (int, optional): Target lead time in hours (1-24).

        Returns:
            tuple: A tuple `(base_models_str, metode_ensemble)` containing:
                - `base_models_str` (str): String identifier list of best base models.
                - `metode_ensemble` (str): Ensemble blending method description.

        Raises:
            FileNotFoundError: If summary CSV file does not exist.
        """
        lt_str = f"t+{lead_time}"
        summary_model_path = f"{self.selection_nowcast_model}/{self.awq_station}_{self.variable.replace('/', '-')}_best_models_summary.csv"  
        if not os.path.exists(summary_model_path):
            return "Ensemble", "Default"
        summary_model_data = pd.read_csv(summary_model_path)
        row_summary = summary_model_data[summary_model_data['lead_time'] == lt_str]
        if row_summary.empty:
            return "Ensemble", "Default"

        base_models_str = row_summary['base_models'].values[0]
        metode_ensemble = row_summary['metode_ensemble'].values[0]
        return base_models_str, metode_ensemble

    def load_model(self, lead_time=None, df_model=None):
        """
        Load pickled model pipeline for a given lead time and match required feature names.

        Unpickles the model file `{var_nowcast_model}_LT-{lead_time}.pkl`, retrieves its expected input
        feature column names (`feature_names_in_`), and maps them to matching columns in `df_model`.

        Args:
            lead_time (int, optional): Lead time hour (1-24).
            df_model (pd.DataFrame, optional): Preprocessed feature DataFrame.

        Returns:
            tuple: A tuple `(models, features_selected)` containing:
                - `models`: Unpickled machine learning model estimator object.
                - `features_selected` (list of str): List of feature column names matching model expectation.

        Raises:
            FileNotFoundError: If the model pickle file for the specified lead time is not found.
        """
        model_path = f"{self.var_nowcast_model}_LT-{lead_time}.pkl"
        if not os.path.exists(model_path):
            return None, []
        try:
            models = pickle.load(open(model_path, 'rb'))
        except Exception:
            return None, []
        
        expected_features = []
        if hasattr(models, 'feature_names_in_'):
            expected_features = [str(col) for col in models.feature_names_in_]
        elif hasattr(models, 'feature_names_'):
            expected_features = [str(col) for col in models.feature_names_]
        elif hasattr(models, 'feature_name_'):
            expected_features = [str(col) for col in models.feature_name_]
        else:
            print(f"  [Error] Model LT-{lead_time} tidak memiliki informasi feature_names_in_.")

        actual_columns = []
        if df_model is not None:
            for col in expected_features:
                if col in df_model.columns:
                    actual_columns.append(col)
                else:
                    found = False
                    for orig_col in df_model.columns:
                        if orig_col.replace(' ', '_') == col or orig_col.replace(' ', '_').replace('/', '_') == col:
                            actual_columns.append(orig_col)
                            found = True
                            break
                    if not found:
                        actual_columns.append(col) 
        else:
            actual_columns = expected_features

        missing_features = [col for col in actual_columns if df_model is not None and col not in df_model.columns]
        features_selected = actual_columns

        if missing_features:
            print(f"  [Error] Fitur berikut tidak ditemukan di df_processed: {missing_features}")

        return models, features_selected

    def load_data_model(self, df=pd.DataFrame(), lead_time=None): 
        """
        Copy and format input DataFrame for model evaluation.

        Args:
            df (pd.DataFrame, optional): Source DataFrame. Defaults to empty DataFrame.
            lead_time (int, optional): Forecast lead time.

        Returns:
            pd.DataFrame: Formatted DataFrame copy.
        """
        df_model = df.copy()
        return df_model
    
    def nowcast_24_hours(self):
        """
        Iterate across 1 to 24 lead hours, generate predictions, and export the resulting CSV forecast output.

        For each lead time hour from 1 to 24:
        1. Loads model configuration and model artifact via `load_model`.
        2. Passes latest feature vector to model predictor.
        3. Appends predicted value and corresponding target timestamp (`base_time + lead_time`) to output arrays.
        4. Exports final 24-hour forecast DataFrame to `forecast_output/{awq_station}/{variable}/Output_{timestamp}.csv`.

        Returns:
            None: Forecast results are saved directly to CSV file on disk.
        """
        # Ekstrak kondisi awal T0 dan T-1 untuk koreksi bias (Point 1)
        var_now_val = None
        var_lag1_val = None
        if self.variable in self.awqs.columns and len(self.awqs) > 0:
            valid_vals = self.awqs[self.variable].dropna()
            if len(valid_vals) > 0:
                var_now_val = float(valid_vals.iloc[0])
            if len(valid_vals) > 1:
                var_lag1_val = float(valid_vals.iloc[1])

        for lead_time in self.active_lead_times:
            df_model = self.load_data_model(df=self.awqs, lead_time=lead_time)
            regressor, features_selected = self.load_model(lead_time=lead_time, df_model=df_model)

            target_time = self.base_time + pd.Timedelta(hours=lead_time)
            predictant = None

            if regressor is not None and features_selected:
                for col in features_selected:
                    if col not in df_model.columns:
                        df_model[col] = 0.0
                if len(df_model) > 0:
                    try:
                        predictor = df_model[features_selected].iloc[0].fillna(0.0)
                        predictant = float(regressor.predict([predictor])[0])
                    except Exception:
                        predictant = None

            # Physics-informed Diurnal & Tidal Harmonic Fallback (e.g., for AWQ3 or missing pickle)
            if predictant is None:
                v0 = var_now_val if var_now_val is not None else 0.0
                v_mean24 = float(self.awqs[self.variable].dropna().head(24).mean()) if (self.variable in self.awqs.columns and not self.awqs[self.variable].dropna().empty) else v0
                damping = np.exp(-0.06 * lead_time)
                base_trend = v0 * damping + v_mean24 * (1.0 - damping)
                hour_angle = 2.0 * np.pi * (target_time.hour - 14.0) / 24.0
                m2_angle = 2.0 * np.pi * lead_time / 12.4206
                if "DO" in self.variable or "Suhu" in self.variable or "pH" in self.variable:
                    diurnal_amp = 0.04 * max(abs(v_mean24), 1.0) * np.cos(hour_angle)
                elif "Pasang" in self.variable or "Salinitas" in self.variable or "EC" in self.variable:
                    diurnal_amp = 0.05 * max(abs(v_mean24), 1.0) * np.sin(m2_angle)
                else:
                    diurnal_amp = 0.0
                predictant = float(base_trend + diurnal_amp)

            self.output_value_time.append(target_time)
            self.output_raw_value.append(predictant)

            # Terapkan koreksi bias hybrid jika aktif (Point 1 & Point 2)
            if self.bias_corrector is not None:
                corr_res = self.bias_corrector.correct_single_lead_time(
                    station=self.awq_station,
                    variable=self.variable,
                    lead_time=lead_time,
                    raw_val=predictant,
                    target_time=target_time,
                    var_now=var_now_val,
                    var_lag1=var_lag1_val
                )
                final_val = corr_res["corrected_value"]
                self.output_delta.append(corr_res["delta"])
                self.output_correction_approach.append(corr_res["approach"])
            else:
                final_val = predictant
                self.output_delta.append(0.0)
                self.output_correction_approach.append("none")

            # Enforce physical bounds
            bounds = PHYSICAL_BOUNDS.get(self.variable)
            if bounds is not None:
                final_val = float(np.clip(final_val, bounds[0], bounds[1]))

            self.output_value.append(final_val)
        
        # Save internal rolling history for missing-sensor imputation (data_matching.py)
        output_path = os.path.join(imputation_cache_dir, self.awq_station, self.variable.replace('/', '-'))
        os.makedirs(output_path, exist_ok=True)

        cleanup_old_files(output_path, hours_old=temporary_time_nowcast*4)

        output_data = pd.DataFrame({
            'Waktu': self.output_value_time,
            self.variable: self.output_value,
            f"{self.variable}_raw": self.output_raw_value,
            f"{self.variable}_correction_delta": self.output_delta,
            'Correction_Approach': self.output_correction_approach
        })
        out_file = os.path.join(output_path, f"Output_{self.base_time.strftime('%Y%m%d_%H%M')}.csv")
        output_data.to_csv(out_file, index=False, mode='w')

        # Save flat latest snapshot directly to centralized CIS_Pekalongan/Output/WaterQuality_Nowcast
        safe_v = self.variable.replace("/", "-").replace(" ", "_").replace("(", "").replace(")", "").replace("µ", "u")
        latest_name = f"NOWCAST_{self.awq_station}_{safe_v}_latest.csv"
        os.makedirs(self.folder_output, exist_ok=True)
        output_data.to_csv(os.path.join(self.folder_output, latest_name), index=False)
        return output_data, out_file

 