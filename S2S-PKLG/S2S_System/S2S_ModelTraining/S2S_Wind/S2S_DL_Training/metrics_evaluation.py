from modul import *
from config import *

def calculate_rmse(predictions, ground_truth):
    """Calculates the Root Mean Squared Error (RMSE)."""
    return np.sqrt(np.mean((predictions - ground_truth)**2))

def calculate_mae(predictions, ground_truth):
    """Calculates the Mean Absolute Error (MAE)."""
    return np.mean(np.abs(predictions - ground_truth))

def calculate_cc(predictions, ground_truth):
    """Calculates the Pearson Correlation Coefficient (CC) safely."""
    # Flatten arrays to compute correlation coefficient
    predictions_flat = np.asarray(predictions).flatten()
    ground_truth_flat = np.asarray(ground_truth).flatten()

    # Remove NaNs if any, as corrcoef cannot handle them
    valid_indices = ~np.isnan(predictions_flat) & ~np.isnan(ground_truth_flat)
    predictions_flat = predictions_flat[valid_indices]
    ground_truth_flat = ground_truth_flat[valid_indices]

    if len(predictions_flat) < 2:  # corrcoef requires at least 2 observations
        return np.nan

    std_pred = np.std(predictions_flat)
    std_gt = np.std(ground_truth_flat)

    # Safe guard for zero variance fields (e.g. all zero precipitation on dry days)
    if std_pred == 0.0 or std_gt == 0.0:
        return 0.0

    try:
        val = np.corrcoef(predictions_flat, ground_truth_flat)[0, 1]
        return float(val) if not np.isnan(val) else 0.0
    except Exception:
        return 0.0

def calculate_contingency_table(predictions_binary, ground_truth_binary):
    """Calculates True Positives (TP), False Positives (FP), False Negatives (FN), and True Negatives (TN)."""
    TP = np.sum((predictions_binary == 1) & (ground_truth_binary == 1))
    FP = np.sum((predictions_binary == 1) & (ground_truth_binary == 0))
    FN = np.sum((predictions_binary == 0) & (ground_truth_binary == 1))
    TN = np.sum((predictions_binary == 0) & (ground_truth_binary == 0))
    return TP, FP, FN, TN

def calculate_accuracy(TP, FP, FN, TN):
    """Calculates Accuracy."""
    total = TP + TN + FP + FN
    if total == 0: return np.nan
    return (TP + TN) / total

def calculate_pod(TP, FP, FN, TN):
    """Calculates Probability of Detection (POD)."""
    if (TP + FN) == 0: return np.nan
    return TP / (TP + FN)

def calculate_far(TP, FP, FN, TN):
    """Calculates False Alarm Ratio (FAR)."""
    if (TP + FP) == 0: return np.nan
    return FP / (TP + FP)

def calculate_csi(TP, FP, FN, TN):
    """Calculates Critical Success Index (CSI)."""
    if (TP + FN + FP) == 0: return np.nan
    return TP / (TP + FN + FP)

def calculate_ets(TP, FP, FN, TN):
    """Calculates Equitable Threat Score (ETS)."""
    total = TP + TN + FP + FN
    if total == 0: return np.nan
    TP_random = ((TP + FN) * (TP + FP)) / total
    denominator = (TP + FN + FP - TP_random)
    if denominator == 0: return np.nan
    return (TP - TP_random) / denominator

def calculate_ots(TP, FP, FN, TN):
    """Calculates Total Samples (OTS) for now. Note: OTS is not a standard metric; this is a placeholder."""
    return TP + FP + FN + TN

def calculate_fraction_field(binary_field, window_size):
    """Calculates the fraction of '1's within a sliding window (e.g., 3x3) over a binary field."""
    kernel = np.ones((window_size, window_size))
    # 'valid' mode means output is shaped such that values outside the boundary are not used.
    # This results in an output smaller than input for non-trivial window sizes.
    # To keep same size, one would need to pad the input and use 'same' mode.
    # For FSS, typically padding is done implicitly or results in reduced domain for comparison.
    # Let's use 'same' mode with zero padding to maintain output shape.
    fraction_field = convolve2d(binary_field, kernel, mode='same', boundary='fill', fillvalue=0) / (window_size**2)
    return fraction_field

def calculate_fss(predictions_binary, ground_truth_binary, window_size):
    """Calculates the Fraction Skill Score (FSS)."""

    # Calculate fraction fields
    fra_pred = calculate_fraction_field(predictions_binary, window_size)
    fra_gt = calculate_fraction_field(ground_truth_binary, window_size)

    # Ensure both fraction fields are of the same size for MSE calculation
    # If the convolution with 'same' boundary is used, they should be the same size as input.
    # If 'valid' was used, they would be smaller. For now, assuming 'same' mode output.

    # Calculate MSE between fraction fields
    mse_fraction = np.mean((fra_pred - fra_gt)**2)

    # Calculate reference MSE
    # The reference MSE is the mean squared value of the ground truth fraction field
    # when it's compared against a field of all zeros (worst case prediction).
    # Or, as per some definitions, sum of squared ground truth fraction field divided by number of elements.
    # Let's follow the definition given: sum of squared values of ground_truth_binary fraction field, divided by num elements
    mse_ref = np.sum(fra_gt**2) / np.prod(fra_gt.shape)

    # Avoid division by zero
    if mse_ref == 0:
        # If the reference MSE is zero, it means there are no events in the ground truth fraction field.
        # If mse_fraction is also 0, then perfect score (1.0). Otherwise, undefined or 0.0.
        return 1.0 if mse_fraction == 0 else np.nan

    return 1 - (mse_fraction / mse_ref)

def calculate_fss_vectorized(predictions_binary, ground_truth_binary, window_size=3):
    """Calculates Fraction Skill Score (FSS) vectorized across all samples in seconds."""
    from scipy.ndimage import uniform_filter
    pred_3d = np.squeeze(predictions_binary).astype(np.float32)
    gt_3d = np.squeeze(ground_truth_binary).astype(np.float32)

    if pred_3d.ndim == 2:
        pred_3d = pred_3d[np.newaxis, ...]
        gt_3d = gt_3d[np.newaxis, ...]

    fra_pred = uniform_filter(pred_3d, size=(1, window_size, window_size), mode='constant', cval=0.0)
    fra_gt = uniform_filter(gt_3d, size=(1, window_size, window_size), mode='constant', cval=0.0)

    mse_fraction = np.mean((fra_pred - fra_gt)**2, axis=(1, 2))
    mse_ref = np.mean(fra_gt**2, axis=(1, 2))

    valid = mse_ref > 0
    fss = np.full(pred_3d.shape[0], np.nan)
    fss[valid] = 1.0 - (mse_fraction[valid] / mse_ref[valid])
    fss[~valid & (mse_fraction == 0)] = 1.0

    return float(np.nanmean(fss))


def calculate_r2(predictions, ground_truth):
    """Calculates the R2 score."""
    # Flatten arrays to compute R2 score
    predictions_flat = predictions.flatten()
    ground_truth_flat = ground_truth.flatten()

    # Remove NaNs if any, as r2_score cannot handle them
    valid_indices = ~np.isnan(predictions_flat) & ~np.isnan(ground_truth_flat)
    predictions_flat = predictions_flat[valid_indices]
    ground_truth_flat = ground_truth_flat[valid_indices]

    if len(predictions_flat) < 2:
        return np.nan # Not enough data to calculate R2

    return r2_score(ground_truth_flat, predictions_flat)

def calculate_kge(predictions, ground_truth):
    """Calculates the Kling-Gupta Efficiency (KGE)."""

    # Flatten arrays for calculations
    predictions_flat = predictions.flatten()
    ground_truth_flat = ground_truth.flatten()

    # Remove NaNs if any, as statistics cannot handle them
    valid_indices = ~np.isnan(predictions_flat) & ~np.isnan(ground_truth_flat)
    predictions_flat = predictions_flat[valid_indices]
    ground_truth_flat = ground_truth_flat[valid_indices]

    if len(predictions_flat) < 2:
        return np.nan # Not enough data to calculate KGE

    # Calculate standard deviations and means
    std_pred = np.std(predictions_flat)
    std_obs = np.std(ground_truth_flat)
    mean_pred = np.mean(predictions_flat)
    mean_obs = np.mean(ground_truth_flat)

    # Avoid division by zero for ratio terms and correlation
    if std_obs == 0.0 or mean_obs == 0.0 or std_pred == 0.0:
        return np.nan

    # Calculate Pearson correlation coefficient (r)
    r = np.corrcoef(predictions_flat, ground_truth_flat)[0, 1]
    if np.isnan(r):
        return np.nan

    # Calculate alpha (ratio of standard deviations)
    alpha = std_pred / std_obs

    # Calculate beta (ratio of means)
    beta = mean_pred / mean_obs

    # KGE formula
    kge_score = 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)

    return kge_score


