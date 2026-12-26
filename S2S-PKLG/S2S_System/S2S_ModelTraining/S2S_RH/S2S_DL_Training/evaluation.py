from modul import *
from config import *
from data_preprocessing_modul import *
from data_preprocessing import *
from srdrn import *
from metrics_evaluation import *

class ResultVisualization():
  def __init__(self, MODEL, VAL_LOADER, PRECIP_NORM_FILE,
              XARRAY_INPUT, XARRAY_TARGET,
              BASE_VIZ_PATH, BASE_MODEL_PATH, GCM_MODEL, STEP,
              Z_SCORE_NORM, USE_TERRAIN, DEVICE):
    self.model = MODEL
    self.val_loader = VAL_LOADER
    self.precipnorm = PRECIP_NORM_FILE

    self.co = XARRAY_INPUT
    self.ta = XARRAY_TARGET

    self.base_viz_path = BASE_VIZ_PATH
    self.base_model_path = BASE_MODEL_PATH
    self.gcm_model_name = GCM_MODEL
    self.step_range = STEP

    self.z_score = Z_SCORE_NORM
    self.is_terrain = USE_TERRAIN
    self.device = DEVICE


  def PredictData(self):
    all_predictions_np = []
    all_ground_truth_np = []

    # Denormalize predictions and ground truth (prioritizing normalization_registry.parquet)
    reg_file = Path(self.precipnorm).parent / 'normalization_registry.parquet'
    loaded_from_reg = False
    if reg_file.exists():
        try:
            reg_df = pl.read_parquet(reg_file)
            sub_df = reg_df.filter(
                (pl.col('gcm') == self.gcm_model_name.upper()) &
                (pl.col('step') == int(self.step_range))
            )
            x_m = sub_df.filter(pl.col('role') == 'predictor')
            y_m = sub_df.filter(pl.col('role') == 'target')
            if len(x_m) > 0 and len(y_m) > 0:
                mu_X_val = float(x_m['mean'][0])
                std_X_val = float(x_m['std'][0])
                mu_y_val = float(y_m['mean'][0])
                std_y_val = float(y_m['std'][0])
                loaded_from_reg = True
        except Exception:
            loaded_from_reg = False

    if not loaded_from_reg:
        meanstd_df = pl.read_csv(self.precipnorm)
        variables = meanstd_df['Variable'].to_list()
        x_var, y_var = (variables[0], variables[1]) if len(meanstd_df) >= 2 else (variables[0], variables[0])
        mu_X_val = float(meanstd_df.filter(pl.col('Variable') == x_var)['Mean'][0])
        mu_y_val = float(meanstd_df.filter(pl.col('Variable') == y_var)['Mean'][0])
        std_X_val = float(meanstd_df.filter(pl.col('Variable') == x_var)['STD'][0])
        std_y_val = float(meanstd_df.filter(pl.col('Variable') == y_var)['STD'][0])

    t_mu_X = torch.tensor(mu_X_val, device=self.device)
    t_mu_y = torch.tensor(mu_y_val, device=self.device)
    t_std_X = torch.tensor(std_X_val, device=self.device)
    t_std_y = torch.tensor(std_y_val, device=self.device)

    with torch.no_grad():
      for lr_img, hr_img, dem_img in self.val_loader:
        lr_img = lr_img.to(self.device, non_blocking=True)
        hr_img = hr_img.to(self.device, non_blocking=True)
        dem_img = dem_img.to(self.device, non_blocking=True)

        # Make predictions
        sr_img = self.model(lr_img, dem_img) if self.is_terrain == True else self.model(lr_img)

        denormalized_sr_img = sr_img * t_std_y + t_mu_y if self.z_score == True else sr_img
        denormalized_hr_img = hr_img * t_std_y + t_mu_y if self.z_score == True else hr_img
        denormalized_lr_img = lr_img.clone()
        if self.z_score == True:
          denormalized_lr_img[:, 0:1, :, :] = lr_img[:, 0:1, :, :] * t_std_X + t_mu_X

        all_predictions_np.append(denormalized_sr_img.cpu().detach().numpy())
        all_ground_truth_np.append(denormalized_hr_img.cpu().detach().numpy())

    self.denormalized_sr_img_np = denormalized_sr_img.cpu().detach().numpy()
    self.denormalized_hr_img_np = denormalized_hr_img.cpu().detach().numpy()
    self.denormalized_lr_img_np = denormalized_lr_img.cpu().detach().numpy()

    self.consolidated_predictions = np.concatenate(all_predictions_np, axis=0)
    self.consolidated_ground_truth = np.concatenate(all_ground_truth_np, axis=0)

    print("Predictions and ground truth denormalized and converted to NumPy arrays.")
    print(f"Shape of consolidated_predictions: {self.consolidated_predictions.shape}")
    print(f"Shape of consolidated_ground_truth: {self.consolidated_ground_truth.shape}")

    return self.denormalized_lr_img_np, self.denormalized_hr_img_np, self.denormalized_sr_img_np, self.consolidated_predictions, self.consolidated_ground_truth

  def VisualizeResult(self, num_samples=7):
    min_lon_pe = self.co['lon'].min().item()
    max_lon_pe = self.co['lon'].max().item()
    min_lat_pe = self.co['lat'].min().item()
    max_lat_pe = self.co['lat'].max().item()

    min_lon_ta = self.ta['lon'].min().item()
    max_lon_ta = self.ta['lon'].max().item()
    min_lat_ta = self.ta['lat'].min().item()
    max_lat_ta = self.ta['lat'].max().item()

    # Calculate extent for imshow
    extent_x = [min_lon_pe, max_lon_pe, min_lat_pe, max_lat_pe]
    extent = [min_lon_ta, max_lon_ta, min_lat_ta, max_lat_ta]

    cviz_name = os.path.join(self.base_viz_path, f"viz_srdrn_{self.gcm_model_name}_{self.step_range}.png")

    # Visualize a few samples
    num_samples_to_plot = num_samples if self.denormalized_lr_img_np.shape[0] >= num_samples else self.denormalized_lr_img_np.shape[0]

    plt.figure(figsize=(20, 5 * num_samples_to_plot))

    for i in range(num_samples_to_plot):
        # Extract one sample (removing the channel dimension for plotting)
        input_image = self.denormalized_lr_img_np[i, 0, :, :]
        predicted_image = self.denormalized_sr_img_np[i, 0, :, :]
        ground_truth_image = self.denormalized_hr_img_np[i, 0, :, :]

        member = int(self.denormalized_lr_img_np[i, 1, 0, 0]) if self.denormalized_lr_img_np.shape[1] > 1 else 0

        # Plot Input with Cartopy
        ax1 = plt.subplot(num_samples_to_plot, 3, 3 * i + 1, projection=ccrs.PlateCarree())
        ax1.imshow(input_image, cmap='jet', origin='lower', extent=extent_x, transform=ccrs.PlateCarree())
        ax1.coastlines()
        ax1.add_feature(cfeature.LAND, edgecolor='black', facecolor='lightgray')
        ax1.set_title(f'Member {member} Input (LR)')
        ax1.set_xlabel('Longitude')
        ax1.set_ylabel('Latitude')

        # Plot Prediction with Cartopy
        ax2 = plt.subplot(num_samples_to_plot, 3, 3 * i + 2, projection=ccrs.PlateCarree())
        im = ax2.imshow(predicted_image, cmap='jet', origin='lower', extent=extent, transform=ccrs.PlateCarree())
        ax2.coastlines()
        ax2.add_feature(cfeature.LAND, edgecolor='black', facecolor='lightgray')
        ax2.set_title(f'Member {member} Predicted (SR)')
        ax2.set_xlabel('Longitude')
        ax2.set_ylabel('Latitude')
        plt.colorbar(im, ax=ax2, orientation='vertical', label='Relative Humidity (%)')

        # Plot Ground Truth with Cartopy
        ax3 = plt.subplot(num_samples_to_plot, 3, 3 * i + 3, projection=ccrs.PlateCarree())
        im3 = ax3.imshow(ground_truth_image, cmap='jet', origin='lower', extent=extent, transform=ccrs.PlateCarree())
        ax3.coastlines()
        ax3.add_feature(cfeature.LAND, edgecolor='black', facecolor='lightgray')
        ax3.set_title('Ground Truth (HR)')
        ax3.set_xlabel('Longitude')
        ax3.set_ylabel('Latitude')
        plt.colorbar(im3, ax=ax3, orientation='vertical', label='Relative Humidity (%)')


    plt.tight_layout()
    plt.savefig(f'{cviz_name}', dpi=300)
    plt.close('all')

  # 2. Calculate Metrics
  ####################################################
  def CalculateMetrics(self):
    overall_rmse = calculate_rmse(self.consolidated_predictions, self.consolidated_ground_truth)
    overall_mae = calculate_mae(self.consolidated_predictions, self.consolidated_ground_truth)
    overall_cc = calculate_cc(self.consolidated_predictions, self.consolidated_ground_truth)
    overall_r2 = calculate_r2(self.consolidated_predictions, self.consolidated_ground_truth)
    overall_kge = calculate_kge(self.consolidated_predictions, self.consolidated_ground_truth)
    
    print(f"Overall RMSE: {overall_rmse:.4f}")
    print(f"Overall MAE: {overall_mae:.4f}")
    print(f"Overall CC: {overall_cc:.4f}")
    print(f"Overall R2 Score: {overall_r2:.4f}")
    print(f"Overall KGE: {overall_kge:.4f}")

    thresholds = [40, 50, 60, 70, 75, 80, 85, 90, 95]
    metrics_by_threshold = {}

    for threshold in thresholds:
        print(f"\n--- Categorical Metrics (Threshold: {threshold} %) ---")

        # Convert to binary fields using the current threshold
        predictions_binary = (self.consolidated_predictions > threshold).astype(int)
        ground_truth_binary = (self.consolidated_ground_truth > threshold).astype(int)

        # Flatten for overall contingency table calculation
        predictions_binary_flat = predictions_binary.flatten()
        ground_truth_binary_flat = ground_truth_binary.flatten()

        TP, FP, FN, TN = calculate_contingency_table(predictions_binary_flat, ground_truth_binary_flat)

        accuracy = calculate_accuracy(TP, FP, FN, TN)
        pod = calculate_pod(TP, FP, FN, TN)
        far = calculate_far(TP, FP, FN, TN)
        csi = calculate_csi(TP, FP, FN, TN)
        ets = calculate_ets(TP, FP, FN, TN)
        ots = calculate_ots(TP, FP, FN, TN)

        metrics_by_threshold[threshold] = {
            'Accuracy': accuracy,
            'POD': pod,
            'FAR': far,
            'CSI': csi,
            'ETS': ets,
            'OTS': ots
        }

        print(f"Overall Accuracy: {accuracy:.4f}")
        print(f"Overall POD: {pod:.4f}")
        print(f"Overall FAR: {far:.4f}")
        print(f"Overall CSI: {csi:.4f}")
        print(f"Overall ETS: {ets:.4f}")
        print(f"Overall OTS: {ots:.0f}")

    fss_by_threshold = {}
    thresholds = [40, 50, 60, 70, 75, 80, 85, 90, 95]
    window_size_fss = 3 # For 3km neighborhood (assuming 1km pixel, 3x3 is 3km)

    for threshold in thresholds:
        print(f"\n--- FSS Calculation (Threshold: {threshold} %) ---")

        # Convert to binary fields using the current threshold
        predictions_binary = (self.consolidated_predictions > threshold).astype(int)
        ground_truth_binary = (self.consolidated_ground_truth > threshold).astype(int)

        average_fss = calculate_fss_vectorized(predictions_binary, ground_truth_binary, window_size_fss)
        fss_by_threshold[threshold] = average_fss

        print(f"Average FSS (Window {window_size_fss}x{window_size_fss}) for threshold {threshold}: {average_fss:.4f}")

    print("\n--- All FSS Scores by Threshold ---")
    print(fss_by_threshold)

    # Save to File
    # --- 1. Continuous Metrics ---
    continuous_metrics_df = pl.DataFrame({
        'Metric': ['RMSE', 'MAE', 'CC', 'R2', 'KGE'],
        'Value': [overall_rmse, overall_mae, overall_cc, overall_r2, overall_kge]
    })

    # --- 3. Threshold-Dependent Categorical Metrics and FSS ---
    # Prepare data for threshold-dependent metrics
    data_for_df = []
    for threshold in thresholds:
        row = {'Threshold (%)': threshold}
        # Add categorical metrics
        if threshold in metrics_by_threshold:
            for metric_name, value in metrics_by_threshold[threshold].items():
                row[metric_name] = value
        # Add FSS score
        if threshold in fss_by_threshold:
            row[f'FSS (Window {window_size_fss}x{window_size_fss})'] = fss_by_threshold[threshold]
        data_for_df.append(row)

    threshold_dependent_metrics_df = pl.DataFrame(data_for_df)

    # --- 3b. Automated Ensemble Mean Metrics on Out-of-Sample Val Dates ---
    ens_metrics_df = None
    try:
        from pathlib import Path
        loader_file = Path(self.base_model_path).parent / "DataLoader" / f"Loader_{self.gcm_model_name}_{self.step_range}.pt"
        if loader_file.exists():
            pkg = torch.load(loader_file, map_location="cpu", weights_only=False)
            s_dates = pkg.get("sample_dates")
            v_idx = pkg.get("val_idx")
            if s_dates is not None and v_idx is not None:
                v_idx_np = v_idx.numpy() if hasattr(v_idx, 'numpy') else np.array(v_idx)
                val_dates = s_dates[v_idx_np]
                u_dates = np.unique(val_dates)
                ens_p = np.array([np.mean(self.consolidated_predictions[val_dates == d], axis=0) for d in u_dates])
                ens_g = np.array([self.consolidated_ground_truth[val_dates == d][0] for d in u_dates])
                ep_f, eg_f = ens_p.flatten(), ens_g.flatten()
                m_mask = ~np.isnan(ep_f) & ~np.isnan(eg_f)
                ep_f, eg_f = ep_f[m_mask], eg_f[m_mask]
                from scipy.stats import pearsonr
                e_cc, _ = pearsonr(ep_f, eg_f)
                e_rmse = np.sqrt(np.mean((ep_f - eg_f)**2))
                e_mae = np.mean(np.abs(ep_f - eg_f))
                e_r2 = 1.0 - (np.sum((eg_f - ep_f)**2) / (np.sum((eg_f - np.mean(eg_f))**2) + 1e-8))
                e_kge = calculate_kge(ep_f, eg_f)
                print(f"\n--- [ENSEMBLE MEAN OUT-OF-SAMPLE] {len(u_dates)} Valid Dates ---")
                print(f"Ensemble CC:   {e_cc:.4f}")
                print(f"Ensemble RMSE: {e_rmse:.4f}")
                print(f"Ensemble MAE:  {e_mae:.4f}")
                print(f"Ensemble R2:   {e_r2:.4f}")
                print(f"Ensemble KGE:  {e_kge:.4f}")
                ens_metrics_df = pl.DataFrame({
                    'Metric': ['Ensemble_CC', 'Ensemble_RMSE', 'Ensemble_MAE', 'Ensemble_R2', 'Ensemble_KGE'],
                    'Value': [float(e_cc), float(e_rmse), float(e_mae), float(e_r2), float(e_kge)]
                })
    except Exception as ex_ens:
        print(f"[*] Note: Ensemble mean calculation skipped: {ex_ens}")

    # --- 4. Save to Excel via Polars ---
    output_path = f'{self.base_model_path}/metrics_{self.gcm_model_name}_{self.step_range}.xlsx'

    try:
        import xlsxwriter
        with xlsxwriter.Workbook(output_path) as wb:
            continuous_metrics_df.write_excel(workbook=wb, worksheet='Continuous Metrics')
            threshold_dependent_metrics_df.write_excel(workbook=wb, worksheet='Threshold-Dependent Metrics')
            if ens_metrics_df is not None:
                ens_metrics_df.write_excel(workbook=wb, worksheet='Ensemble Metrics')
    except Exception:
        continuous_metrics_df.write_csv(f'{self.base_model_path}/metrics_continuous_{self.gcm_model_name}_{self.step_range}.csv')
        threshold_dependent_metrics_df.write_csv(f'{self.base_model_path}/metrics_threshold_{self.gcm_model_name}_{self.step_range}.csv')
        if ens_metrics_df is not None:
            ens_metrics_df.write_csv(f'{self.base_model_path}/metrics_ensemble_{self.gcm_model_name}_{self.step_range}.csv')

    print(f"Evaluation results saved to {output_path}")


  def PlotLineR2(self):
    predictions_flat = self.consolidated_predictions.flatten()
    ground_truth_flat = self.consolidated_ground_truth.flatten()

    # Filter out NaN values if any, to ensure proper plotting and trendline calculation
    valid_indices = ~np.isnan(predictions_flat) & ~np.isnan(ground_truth_flat)
    predictions_flat = predictions_flat[valid_indices]
    ground_truth_flat = ground_truth_flat[valid_indices]

    plot_name = os.path.join(self.base_viz_path, f"corr2_srdrn_{self.gcm_model_name}_{self.step_range}.png")

    # Create the scatter plot with subsampled points for responsive rendering
    plt.figure(figsize=(8, 6))
    if len(predictions_flat) > 50000:
      idx_sub = np.random.choice(len(predictions_flat), size=50000, replace=False)
      plt.scatter(ground_truth_flat[idx_sub], predictions_flat[idx_sub], alpha=0.3, s=10, rasterized=True)
    else:
      plt.scatter(ground_truth_flat, predictions_flat, alpha=0.5, s=10, rasterized=True)

    # Calculate the trendline (linear regression) on full data
    if len(predictions_flat) > 1 and len(ground_truth_flat) > 1:
      slope, intercept = np.polyfit(ground_truth_flat, predictions_flat, 1)
      # Create the trendline
      trendline_x = np.array([min(ground_truth_flat), max(ground_truth_flat)])
      trendline_y = slope * trendline_x + intercept
      plt.plot(trendline_x, trendline_y, color='red', linestyle='--', label=f'Trendline (y = {slope:.2f}x + {intercept:.2f})')

    plt.title('Scatter Plot: Consolidated Ground Truth vs. Predictions')
    plt.xlabel('Ground Truth')
    plt.ylabel('Predictions')
    plt.grid(True)
    plt.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig(plot_name, dpi=300)
    plt.close('all')
