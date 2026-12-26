from modul import *
from config import *

# Regrid Array
def regrid_array(array_reference, row_index=2, col_index=3, row_target=50, col_target=50, order_inter=1):
  scale_lat = row_target / array_reference.shape[row_index]
  scale_lon = col_target / array_reference.shape[col_index]

  array_regrid = zoom(
      array_reference,
      zoom=(1, 1, scale_lat, scale_lon),  # time, channel, lat, lon
      order=order_inter   # 1=bilinear, 3=bicubic
  )

  array_regrid = np.clip(array_regrid, 0, None)

  return array_regrid

# Array Visualization
def visualize_comp_array(array_real, array_regrid, date_index=0, step_index=0):
  original_slice = array_real[date_index, step_index, :, :]
  regridded_slice = array_regrid[date_index, step_index, :, :]

  # Create a figure with two subplots
  fig, axes = plt.subplots(1, 2, figsize=(12, 6))

  # Plot the original array slice
  im1 = axes[0].imshow(original_slice, origin='lower', cmap='viridis')
  axes[0].set_title('Original Precip (10x20)')
  axes[0].set_xlabel('Longitude Index')
  axes[0].set_ylabel('Latitude Index')
  fig.colorbar(im1, ax=axes[0], orientation='vertical', label='Precipitation')

  # Plot the regridded array slice
  im2 = axes[1].imshow(regridded_slice, origin='lower', cmap='viridis')
  axes[1].set_title('Regridded Precip (50x50)')
  axes[1].set_xlabel('Longitude Index')
  axes[1].set_ylabel('Latitude Index')
  fig.colorbar(im2, ax=axes[1], orientation='vertical', label='Precipitation')

  plt.tight_layout()
  plt.show()

# Make Sequence
def make_sequence_array(array_reference, sequence_length=10, stride=1):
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
        return len(self.X)

    def __getitem__(self, idx):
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

def update_normalization_registry(meanstd_path, gcm, step, var_name, mu_x, std_x, mu_y, std_y, aux_records=None):
    """Update or append normalization parameters to normalization_registry.parquet."""
    from pathlib import Path
    import polars as pl

    reg_path = Path(meanstd_path) / "normalization_registry.parquet"
    gcm_str = str(gcm).upper()
    step_int = int(step)

    records = [
        {'gcm': gcm_str, 'step': step_int, 'variable': f'{var_name}X', 'role': 'predictor', 'mean': float(mu_x), 'std': float(std_x)},
        {'gcm': gcm_str, 'step': step_int, 'variable': 'X', 'role': 'predictor', 'mean': float(mu_x), 'std': float(std_x)},
        {'gcm': gcm_str, 'step': step_int, 'variable': f'{var_name}Y', 'role': 'target', 'mean': float(mu_y), 'std': float(std_y)},
        {'gcm': gcm_str, 'step': step_int, 'variable': 'Y', 'role': 'target', 'mean': float(mu_y), 'std': float(std_y)},
    ]
    if aux_records:
        for r in aux_records:
            records.append({
                'gcm': gcm_str, 'step': step_int,
                'variable': str(r['Variable']), 'role': 'auxiliary',
                'mean': float(r['Mean']), 'std': float(r['STD'])
            })

    new_df = pl.DataFrame(records)
    if reg_path.exists():
        try:
            curr_df = pl.read_parquet(reg_path)
            vars_to_replace = [r['variable'] for r in records]
            filtered_df = curr_df.filter(
                ~((pl.col('gcm') == gcm_str) &
                  (pl.col('step') == step_int) &
                  (pl.col('variable').is_in(vars_to_replace)))
            )
            comb_df = pl.concat([filtered_df, new_df]).sort(['gcm', 'step', 'role', 'variable'])
            comb_df.write_parquet(reg_path)
            return
        except Exception:
            pass
    new_df.write_parquet(reg_path)
