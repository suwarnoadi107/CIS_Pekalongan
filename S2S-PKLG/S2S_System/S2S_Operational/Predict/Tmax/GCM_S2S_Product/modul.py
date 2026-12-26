"""Shared library dependencies for the S2S Product generation module.

This module imports foundational data analysis, numerical computing, spatial mapping,
and file I/O packages used by the product generation pipeline.
"""

#pip install netCDF4 h5netcdf pyarrow numpy scipy scikit-learn rasterio cartopy seaborn shapely imageio ipywidgets polars pytorch-msssim xarray xlsxwriter
#conda install conda-forge::pandas

import time
from datetime import datetime, timedelta

import os
import gc
import glob
import random
import shutil
import pyarrow
import numpy as np
import polars as pl
from pathlib import Path

from scipy.signal import convolve2d
from scipy.ndimage import zoom
from scipy.stats import gamma
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader, Dataset
from pytorch_msssim import ssim

import rasterio
import xarray as xr
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import seaborn as sns
from rasterio.mask import mask
from shapely.geometry import box

import io
import imageio
import itertools
from ipywidgets import widgets, HBox

