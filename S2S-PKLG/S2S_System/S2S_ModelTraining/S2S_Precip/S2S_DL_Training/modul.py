#pip install netCDF4 h5netcdf pyarrow numpy scipy scikit-learn rasterio cartopy seaborn shapely imageio ipywidgets polars pytorch-msssim xarray xlsxwriter
#conda install conda-forge::pandas

import time
from datetime import datetime

import gc
import os
import glob
import random
import pyarrow
import numpy as np
import polars as pl

from scipy.signal import convolve2d
from scipy.ndimage import zoom
from scipy.stats import gamma
from sklearn.model_selection import train_test_split, GroupShuffleSplit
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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from rasterio.mask import mask
from shapely.geometry import box

import io
import imageio
import itertools
from ipywidgets import widgets, HBox

def reset_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

# Use GPU if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device); print(torch.cuda.get_device_name(0)) if device == 'cuda' else None