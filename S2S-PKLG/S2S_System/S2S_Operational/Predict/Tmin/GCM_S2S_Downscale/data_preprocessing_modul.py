"""Helper functions and PyTorch Dataset class for GCM data preprocessing.

This module provides routines for array regridding/zooming, sliding-window sequence creation,
mean and standard deviation calculation, data augmentation (flips and rotations), and
the PyTorch `SRDRNDataset` class used during model inference and training.
"""

from .modul import *

# Regrid Array
def regrid_array(array_reference, row_index=2, col_index=3, row_target=50, col_target=50, order_inter=1):
    """Regrid an N-dimensional array to a target spatial resolution using spline interpolation.

    Parameters:
        array_reference (np.ndarray): Input data array containing spatial dimensions.
        row_index (int, optional): Axis index corresponding to latitude/rows. Defaults to 2.
        col_index (int, optional): Axis index corresponding to longitude/columns. Defaults to 3.
        row_target (int, optional): Target latitude size/resolution. Defaults to 50.
        col_target (int, optional): Target longitude size/resolution. Defaults to 50.
        order_inter (int, optional): Interpolation order (1=bilinear, 3=bicubic). Defaults to 1.

    Returns:
        np.ndarray: Regridded array clipped to non-negative values.
    """
    scale_lat = row_target / array_reference.shape[row_index]
    scale_lon = col_target / array_reference.shape[col_index]

    array_regrid = zoom(
        array_reference,
        zoom=(1, 1, scale_lat, scale_lon),  # time, channel, lat, lon
        order=order_inter   # 1=bilinear, 3=bicubic
    )

    array_regrid = np.clip(array_regrid, 0, None)

    return array_regrid

# Make Sequence
def make_sequence_array(array_reference, sequence_length=10, stride=1):
    """Create temporal sequences from multi-dimensional time series arrays using a sliding window.

    Parameters:
        array_reference (np.ndarray): Array of shape (time_steps, channels, rows, cols).
        sequence_length (int, optional): Number of consecutive time steps per sequence. Defaults to 10.
        stride (int, optional): Step size between consecutive sequences. Defaults to 1.

    Returns:
        np.ndarray: Array of shape (num_sequences, sequence_length, channels, rows, cols).
    """
    time_steps = array_reference.shape[0]; channels = array_reference.shape[1]
    rows = array_reference.shape[2]; cols = array_reference.shape[3]

    # The number of sequences
    num_sequences = (time_steps - sequence_length) // stride + 1

    # Initialize the new shape (num_sequences, sequence_length, channels, rows, cols)
    array_target = np.zeros((num_sequences, sequence_length, channels, rows, cols), dtype=array_reference.dtype)

    # Make the sequences using a sliding window
    for i in range(num_sequences):
        start_index = i * stride
        array_target[i, :, :, :, :] = array_reference[start_index : start_index + sequence_length, :, :, :]

    return array_target

# Calculate mean and standard deviation
def compute_mean_std(x, multi_var):
    """Calculate mean and standard deviation of an input array while ignoring NaNs.

    Parameters:
        x (np.ndarray): Input feature array.
        multi_var (bool): If True, computes metrics only over the first channel (channel index 0).

    Returns:
        tuple: (mu, std)
            - mu (float): Mean of the specified array slice.
            - std (float): Standard deviation of the specified array slice.
    """
    if multi_var == True:
      x_flat = x[:, 0, :, :].reshape(-1)
    else:
      x_flat = x.reshape(-1)
    # Use np.nanmean and np.nanstd to ignore NaNs during calculation
    mu = np.nanmean(x_flat)
    std = np.nanstd(x_flat)
    return mu, std

# Data Augmentation
def augment_pair(x, y, dem=None):
    """Apply random spatial augmentations (horizontal flip, vertical flip, and 90-degree rotations).

    Parameters:
        x (torch.Tensor): Input predictor tensor of shape (C, H, W).
        y (torch.Tensor): Target predictant tensor of shape (C, H, W).
        dem (torch.Tensor, optional): Digital Elevation Model tensor of shape (..., H, W).

    Returns:
        tuple: (x, y, dem) Augmented tensors matching their original dimensions.
    """
    # x: predictor (Cx, Hx, Wx)
    # y: predictant (Cy, Hy, Wy)

    # Horizontal flip
    if random.random() < 0.5:
        x = torch.flip(x, dims=[-1])
        if dem is not None and dem.ndim >= 2:
          dem = torch.flip(dem, dims=[-1])
        y = torch.flip(y, dims=[-1])

    # Vertical flip
    if random.random() < 0.5:
        x = torch.flip(x, dims=[-2])
        if dem is not None and dem.ndim >= 2:
          dem = torch.flip(dem, dims=[-2])
        y = torch.flip(y, dims=[-2])

    # Rotation (0, 90, 180, 270)
    k = random.randint(0, 3)
    if k > 0:
        x = torch.rot90(x, k, dims=[-2, -1])
        if dem is not None and dem.ndim >= 2:
          dem = torch.rot90(dem, k, dims=[-2, -1])
        y = torch.rot90(y, k, dims=[-2, -1])

    return x, y, dem

# Load Dataset Model
class SRDRNDataset(Dataset):
    """PyTorch Dataset wrapper for SRDRN model input/target spatial data pairs.

    Attributes:
        X (torch.Tensor): Input features.
        y (torch.Tensor): Target high-resolution outputs.
        dem_data (torch.Tensor): Topographic elevation feature tensor.
        augment_ratio (float): Probability threshold for applying augmentation.
        training (bool): Flag indicating training vs evaluation mode.
        use_terrain (bool): Flag specifying whether terrain DEM features are enabled.
        extreme_mask (torch.Tensor or None): Boolean mask identifying extreme rainfall events.
    """
    def __init__(
        self,
        X,
        y,
        dem_data,
        extreme_idx=None,      # index LOKAL
        augment_ratio=0.5,
        training=True,
        is_terrain=False
    ):
        """Initialize the SRDRNDataset.

        Parameters:
            X (torch.Tensor or np.ndarray): Input predictors tensor/array.
            y (torch.Tensor or np.ndarray): Target outputs tensor/array.
            dem_data (torch.Tensor or np.ndarray): DEM dataset tensor/array.
            extreme_idx (list or np.ndarray, optional): Indices of extreme rainfall samples.
            augment_ratio (float, optional): Augmentation probability. Defaults to 0.5.
            training (bool, optional): Whether in training mode. Defaults to True.
            is_terrain (bool, optional): Whether terrain DEM features are used. Defaults to False.
        """
        self.X = X
        self.y = y
        self.dem_data = dem_data
        self.augment_ratio = augment_ratio
        self.training = training
        self.use_terrain = is_terrain

        # Build extreme mask (local index)
        if training and extreme_idx is not None:
            extreme_mask = torch.zeros(len(X), dtype=torch.bool)
            extreme_mask[extreme_idx] = True
            self.extreme_mask = extreme_mask
        else:
            self.extreme_mask = None

    def __len__(self):
        """Return total sample count in dataset."""
        return len(self.X)

    def __getitem__(self, idx):
        """Fetch indexed sample pair (predictor, predictant, DEM).

        Parameters:
            idx (int): Sample index.

        Returns:
            tuple: (x, y, dem) Tensors for predictor, target, and DEM.
        """
        x = self.X[idx]
        y = self.y[idx]

        # If terrain is not used, return an empty tensor instead of None
        if self.use_terrain == True:
          dem = self.dem_data[idx]
        else:
          dem = torch.empty(0) # Return an empty tensor if not using terrain data

        if self.training and self.extreme_mask is not None:
            if self.extreme_mask[idx]:
                if torch.rand(1).item() < self.augment_ratio:
                    x, y, dem = augment_pair(x, y, dem)

        return x, y, dem