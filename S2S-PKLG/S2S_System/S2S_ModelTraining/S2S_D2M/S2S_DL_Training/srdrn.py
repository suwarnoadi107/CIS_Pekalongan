from modul import *
from config import *
from data_preprocessing_modul import *
from data_preprocessing import *

# 1. Spatial Attention
class SpatialAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.conv2 = nn.Conv2d(in_channels, 1, kernel_size=1)

    def forward(self, x):
        """
        x : (B, C, H, W)
        """

        # Attention score
        score = torch.tanh(self.conv1(x))
        score = self.conv2(score)          # (B, 1, H, W)

        # Normalize spatially
        #attn = torch.softmax(score.view(score.size(0), -1), dim=1 ).view_as(score)
        attn = torch.sigmoid(score)

        # Apply attention
        out = x * attn

        return out

# 2. Gaussian Noise
class GaussianNoise(nn.Module):
    def __init__(self, std=0.1, step_range=1):
        super().__init__()
        self.step_range = step_range
        self.std = max(0.005, std * (0.97 ** (self.step_range - 1)))

    def forward(self, x):
        if self.training:
            noise = torch.randn_like(x) * self.std
            return x + noise
        return x

# 3. SEBlock
class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.PReLU(),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

# 4. SRDRN Residual Block
class SRDRNResidualBlock(nn.Module):
    def __init__(self, channels=64, use_attention=ATTENTION_MECHANISM):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1   = nn.BatchNorm2d(channels)
        self.prelu = nn.PReLU()
        self.DropOut = nn.Dropout(p=0.3)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2   = nn.BatchNorm2d(channels)
        self.SpatialAttention = SpatialAttention(channels)
        self.use_attention = use_attention
        self.SEBlock = SEBlock(channels)

    def forward(self, x):
        residual = x
        x = self.DropOut(self.prelu(self.bn1(self.conv1(x))))
        #x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        if self.use_attention == True:
          x = self.SEBlock(x)
          x = self.SpatialAttention(x)
        x = x + residual
        return x

# 5. Upsample Block
class UpsampleBlock(nn.Module):
    def __init__(self, in_channels, scale):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.prelu = nn.PReLU()
        self.DropOut = nn.Dropout(p=0.3)
        self.scale = scale

    def forward(self, x):
        x = self.DropOut(self.prelu(self.conv(x)))
        #x = F.relu(self.conv(x))
        x = F.interpolate(x, scale_factor=self.scale, mode='bilinear', align_corners=False)
        return x

# 6. SRDRN
class SRDRN(nn.Module):
    def __init__(self,
                 in_channels=1,
                 out_channels=1,
                 step_range=1,
                 num_res_blocks=16,
                 upscale_factors=(2, 2, 3),
                 pixel_shuffle_mode=True,  # Tambahkan ini
                 use_terrain=True):        # Tambahkan ini
        super().__init__()

        self.use_terrain = use_terrain
        self.spatial_dropout = nn.Dropout(p=0.25)
        self.noise = GaussianNoise(std=0.1, step_range=step_range) 

        # 1. Feature extraction
        self.conv_input = nn.Conv2d(in_channels, 64, 3, padding=1)
        self.prelu = nn.PReLU()

        # 2. Residual blocks
        self.res_blocks = nn.Sequential(
            *[SRDRNResidualBlock(64) for _ in range(num_res_blocks)],
        )

        # 3. Global skip conv
        self.conv_mid = nn.Conv2d(64, 64, 3, padding=1)
        self.bn_mid = nn.BatchNorm2d(64)

        # 4. Upsampling Logic
        if pixel_shuffle_mode:
            # Changed upscale factor from 12 to 8 to match dim_targeta (64)
            # Input (8x8) * 8 = 64x64
            # Channels: 64 * (8**2) = 64 * 64 = 4096
            self.upsampling = nn.Sequential(
                nn.Conv2d(64, 64 * (8**2), kernel_size=3, padding=1),
                nn.PixelShuffle(8),
                nn.PReLU()
            )
        else:
            up_blocks = []
            for s in upscale_factors:
                up_blocks.append(UpsampleBlock(64, s))
            self.upsampling = nn.Sequential(*up_blocks)

        self.global_attention = SpatialAttention(64)

        # 5. Fusion (Hanya dibuat jika pakai terrain)
        if self.use_terrain:
            self.fusion = nn.Conv2d(64 + 1, 64, kernel_size=3, padding=1)

        # 6. Output
        self.conv_output = nn.Conv2d(64, out_channels, 3, padding=1)

    def forward(self, x, dem_srtm_60=None): # Input DEM masuk di sini
        # x: GCM 5x5
        x0 = self.prelu(self.conv_input(self.noise(x)))

        x = self.spatial_dropout(x0)
        x = self.res_blocks(x)
        x = self.bn_mid(self.conv_mid(x))
        x = x + x0  # Global skip

        x = self.global_attention(x)
        x = self.upsampling(x) # Hasilnya 60x60

        # 7. Logic Fusion Terrain
        if self.use_terrain and dem_srtm_60 is not None:
            # Pastikan dimensi batch sama (B, 1, 60, 60)
            if dem_srtm_60.dim() == 3: # Jika input (1, 60, 60)
                dem_srtm_60 = dem_srtm_60.unsqueeze(0).expand(x.size(0), -1, -1, -1)
            elif dem_srtm_60.size(0) != x.size(0): # Jika batch size beda
                dem_srtm_60 = dem_srtm_60.expand(x.size(0), -1, -1, -1)

            combined = torch.cat([x, dem_srtm_60], dim=1)
            x = self.prelu(self.fusion(combined)) # Tambahkan aktivasi agar stabil

        x = self.conv_output(x)

        return x


class MultiQuantileLoss(nn.Module):
    def __init__(self, range_value_data, cc_weight=0.15):
        super().__init__()
        self.quantiles = [0.5, 0.7, 0.8, 0.9, 0.99]
        self.weights   = [1.0, 1.0, 1.0, 0.8, 0.5]
        self.ssim_weight = 0.1
        self.mae_weight  = 0.1
        self.cc_weight   = cc_weight
        self.range = range_value_data

    def forward(self, pred, target):
        total_loss = 0
        for q, w in zip(self.quantiles, self.weights):
          error = target - pred
          loss = torch.max(q * error, (q - 1) * error)
          total_loss += w * loss.mean()
        quantile_loss = total_loss / len(self.quantiles)

        # ── MAE ────────────────────────────────────────
        mae_loss = torch.mean(torch.abs(pred - target))

        # ── SSIM ───────────────────────────────────────
        ssim_loss = 1 - ssim(pred, target, data_range=self.range, size_average=True)

        # ── Spatial Pearson Correlation Loss (1 - r) ───
        p_flat = pred.view(pred.size(0), -1)
        t_flat = target.view(target.size(0), -1)
        p_dev = p_flat - torch.mean(p_flat, dim=1, keepdim=True)
        t_dev = t_flat - torch.mean(t_flat, dim=1, keepdim=True)
        cov = torch.sum(p_dev * t_dev, dim=1)
        p_var = torch.sum(p_dev**2, dim=1)
        t_var = torch.sum(t_dev**2, dim=1)
        mask_active = (t_var > 1e-6) & (p_var > 1e-6)
        if mask_active.any():
            r_active = cov[mask_active] / (torch.sqrt(p_var[mask_active] * t_var[mask_active]) + 1e-7)
            cc_loss = torch.mean(1.0 - r_active)
        else:
            cc_loss = torch.tensor(0.0, device=pred.device)

        # ── Combined ───────────────────────────────────
        loss = quantile_loss + (self.mae_weight * mae_loss) + (self.ssim_weight * ssim_loss) + (self.cc_weight * cc_loss)

        return loss


class MAESSIMLoss(nn.Module):
    """
    Combined Loss untuk Super-Resolution (MAE + SSIM + Spatial Pearson Correlation):
    L = alpha * L_MAE + beta * (1 - SSIM) + gamma * (1 - CC)
    Menyeimbangkan akurasi nilai kontinu (L1), pelestarian struktur spasial/gradien (SSIM),
    dan orientasi pola spasial / korelasi pearson (CC).
    """
    def __init__(self, range_value_data=1.0, alpha=0.8, beta=0.2, gamma=0.15):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.range = float(range_value_data) if range_value_data > 0 else 1.0

    def forward(self, pred, target):
        mae_loss = torch.mean(torch.abs(pred - target))
        ssim_val = ssim(pred, target, data_range=self.range, size_average=True)
        ssim_loss = 1.0 - ssim_val

        # Spatial Pearson Correlation Loss (1 - r) per sample
        p_flat = pred.view(pred.size(0), -1)
        t_flat = target.view(target.size(0), -1)
        p_dev = p_flat - torch.mean(p_flat, dim=1, keepdim=True)
        t_dev = t_flat - torch.mean(t_flat, dim=1, keepdim=True)
        cov = torch.sum(p_dev * t_dev, dim=1)
        p_var = torch.sum(p_dev**2, dim=1)
        t_var = torch.sum(t_dev**2, dim=1)
        mask_active = (t_var > 1e-6) & (p_var > 1e-6)
        if mask_active.any():
            r_active = cov[mask_active] / (torch.sqrt(p_var[mask_active] * t_var[mask_active]) + 1e-7)
            cc_loss = torch.mean(1.0 - r_active)
        else:
            cc_loss = torch.tensor(0.0, device=pred.device)

        return self.alpha * mae_loss + self.beta * ssim_loss + self.gamma * cc_loss


# 7. Train Model Function
def train_srdrn(
    model,
    train_loader,
    val_loader,
    num_epochs=500,
    lr=1e-4,
    loss_function = 'MAE+SSIM', # MAE+SSIM, Huber, MultiQuantileLoss, MAE, or MSE
    patience=20,
    min_delta=1e-5,
    range_value_data=1,
    is_terrain=False,
    device="cuda"
):
    is_cuda = (device == "cuda" or (hasattr(device, "type") and device.type == "cuda"))
    model = model.to(device)
    scaler = GradScaler(enabled=is_cuda)

    if loss_function in ['MAE+SSIM', 'MAE_SSIM', 'MAESSIM']:
      criterion = MAESSIMLoss(range_value_data=range_value_data, alpha=0.8, beta=0.2, gamma=0.15)
      parval = 'MAE+SSIM+CC'
    elif loss_function == 'MAE':
      criterion = nn.L1Loss()
      parval = 'MAE'
    elif loss_function in ['Huber', 'SmoothL1']:
      criterion = nn.SmoothL1Loss()
      parval = 'Huber'
    elif loss_function == 'MultiQuantileLoss':
      criterion = MultiQuantileLoss(range_value_data, cc_weight=0.15)
      parval = 'Quantile+MAE+SSIM+CC'
    else:
      criterion = nn.MSELoss()
      parval = 'MSE'
    #optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0 )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',      # karena kita monitor val_loss (semakin kecil semakin baik)
        patience=5,      # tunggu 5 epoch tanpa improve sebelum turunkan LR
        factor=0.5,      # LR baru = LR lama * 0.5
        min_lr=1e-6      # batas bawah LR agar model dapat belajar halus (diubah dari 1e-4)
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "epoch_time": []
    }

    best_val_loss = np.inf
    epochs_no_improve = 0
    best_model_state = None

    # ===== TOTAL TRAINING TIMER =====
    training_start_time = time.time()

    # Configurable GPU batch throttle (default: 40ms pause per batch to keep GPU utilization ~50-60%)
    batch_throttle_s = float(os.environ.get("S2S_GPU_THROTTLE_MS", "40")) / 1000.0

    for epoch in range(1, num_epochs + 1):

        epoch_start_time = time.time()

        # ================= TRAIN =================
        model.train()
        train_loss = 0.0

        for lr_img, hr_img, dem in train_loader:
            lr_img = lr_img.to(device, non_blocking=True)
            hr_img = hr_img.to(device, non_blocking=True)
            dem = dem.to(device, non_blocking=True)

            optimizer.zero_grad()

            with autocast(f'{device}'):
                if is_terrain == True:
                    sr_img = model(lr_img, dem)
                else:
                    sr_img = model(lr_img)
                loss = criterion(sr_img, hr_img)

            #loss.backward()
            #optimizer.step()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if is_cuda and batch_throttle_s > 0:
                torch.cuda.synchronize()
                time.sleep(batch_throttle_s)

            train_loss += loss.item()

        train_loss /= len(train_loader)
        history["train_loss"].append(train_loss)

        # ================= VALIDATION =================
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for lr_img, hr_img, dem in val_loader:
                lr_img = lr_img.to(device, non_blocking=True)
                hr_img = hr_img.to(device, non_blocking=True)
                dem = dem.to(device, non_blocking=True)

                with autocast(f'{device}'):
                    if is_terrain == True:
                        sr_img = model(lr_img, dem)
                    else:
                        sr_img = model(lr_img)
                    loss = criterion(sr_img, hr_img)

                if is_cuda and batch_throttle_s > 0:
                    torch.cuda.synchronize()
                    time.sleep(batch_throttle_s)

                val_loss += loss.item()

        val_loss /= len(val_loader)
        history["val_loss"].append(val_loss)
        scheduler.step(val_loss)

        # ================= EARLY STOPPING =================
        if best_val_loss - val_loss > min_delta:
            best_val_loss = val_loss
            epochs_no_improve = 0
            best_model_state = model.state_dict()
        else:
            epochs_no_improve += 1

        # ================= TIME =================
        epoch_time = time.time() - epoch_start_time
        history["epoch_time"].append(epoch_time)

        elapsed_time = time.time() - training_start_time
        avg_epoch_time = np.mean(history["epoch_time"])
        remaining_epochs = num_epochs - epoch
        eta = remaining_epochs * avg_epoch_time

        # ================= LOG =================
        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch [{epoch}/{num_epochs}] | "
                f"Train {parval}: {train_loss:.6f} | "
                f"Val {parval}: {val_loss:.6f} | "
                f"Epoch time: {epoch_time:.1f}s | "
                f"ETA: {eta/60:.1f} min",
                flush=True
            )

        # ================= STOP =================
        if epochs_no_improve >= patience:
            print(
                f"\nEarly stopping at epoch {epoch} "
                f"(best val {parval} = {best_val_loss:.6f})",
                flush=True
            )
            break

    # ===== TOTAL TIME =====
    total_training_time = time.time() - training_start_time
    history["total_time_sec"] = total_training_time

    print(
        f"\nTotal training time: {total_training_time/60:.2f} minutes "
        f"({total_training_time/3600:.2f} hours)"
    )

    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return model, history

# 8. Plot History Model Training
def plot_training_results(df, epoch, train_loss, val_loss, directory_path):
    # Mengatur style visualisasi
    sns.set_theme(style="whitegrid")
    
    # Membuat figure dengan 2 subplots (Loss dan Time)
    fig, ax = plt.subplots(1, 1, figsize=(15, 5))

    # --- Plot 1: Training & Validation Loss ---
    sns.lineplot(x=df[epoch].to_numpy(), y=df[train_loss].to_numpy(), ax=ax, label="Train Loss")
    sns.lineplot(x=df[epoch].to_numpy(), y=df[val_loss].to_numpy(), ax=ax, label="Val Loss")

    
    ax.set_title("Model Loss per Epoch", fontsize=14, fontweight='bold')
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()

    # Menyesuaikan layout agar tidak tumpang tindih
    plt.tight_layout()
    plt.savefig(directory_path, dpi=300)
    plt.close('all')
