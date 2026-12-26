"""Super-Resolution Deep Residual Network (SRDRN) model architecture.

This module implements PyTorch neural network modules for climate downscaling:
- `SpatialAttention`: Spatial attention weight generator.
- `GaussianNoise`: Training-time Gaussian noise injection layer.
- `SEBlock`: Squeeze-and-Excitation channel attention block.
- `SRDRNResidualBlock`: Residual block with spatial and channel attention.
- `UpsampleBlock`: Bilinear upsampling module.
- `SRDRN`: Deep residual super-resolution network supporting DEM terrain fusion.
"""

from .modul import *
from .config import *
from .data_preprocessing_modul import *
from .data_preprocessing import *

# 1. Spatial Attention
class SpatialAttention(nn.Module):
    """Spatial Attention module highlighting salient geographic grid points.

    Attributes:
        conv1 (nn.Conv2d): 1x1 convolution reducing feature maps.
        conv2 (nn.Conv2d): 1x1 convolution producing single-channel spatial attention map.
    """
    def __init__(self, in_channels):
        """Initialize SpatialAttention module.

        Parameters:
            in_channels (int): Number of input feature channels.
        """
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.conv2 = nn.Conv2d(in_channels, 1, kernel_size=1)

    def forward(self, x):
        """Forward pass for spatial attention weighting.

        Parameters:
            x (torch.Tensor): Input feature tensor of shape (B, C, H, W).

        Returns:
            torch.Tensor: Spatially weighted feature tensor of shape (B, C, H, W).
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
    """Adds zero-mean Gaussian noise during model training for regularization.

    Attributes:
        step_range (int): Lead step index.
        std (float): Standard deviation of Gaussian noise decay.
    """
    def __init__(self, std=0.1, step_range=1):
        """Initialize GaussianNoise layer.

        Parameters:
            std (float, optional): Initial noise standard deviation. Defaults to 0.1.
            step_range (int, optional): Forecast step index for noise decay calculation. Defaults to 1.
        """
        super().__init__()
        self.step_range = step_range
        self.std = max(0.005, std * (0.97 ** (self.step_range - 1)))

    def forward(self, x):
        """Apply additive Gaussian noise during training mode.

        Parameters:
            x (torch.Tensor): Input feature tensor.

        Returns:
            torch.Tensor: Noisy input tensor during training, or unchanged tensor during evaluation.
        """
        if self.training:
            noise = torch.randn_like(x) * self.std
            return x + noise
        return x

# 3. SEBlock
class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block.

    Attributes:
        avg_pool (nn.AdaptiveAvgPool2d): Global spatial average pooling.
        fc (nn.Sequential): Fully connected layers re-weighting channel activations.
    """
    def __init__(self, channel, reduction=16):
        """Initialize SEBlock.

        Parameters:
            channel (int): Number of feature channels.
            reduction (int, optional): Channel reduction ratio. Defaults to 16.
        """
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.PReLU(),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        """Forward pass for channel attention re-weighting.

        Parameters:
            x (torch.Tensor): Input feature tensor of shape (B, C, H, W).

        Returns:
            torch.Tensor: Channel-scaled feature tensor.
        """
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

# 4. SRDRN Residual Block
class SRDRNResidualBlock(nn.Module):
    """Deep residual block combining convolutions, PReLU, BatchNorm, Dropout, SEBlock, and SpatialAttention.

    Attributes:
        conv1 (nn.Conv2d): First 3x3 convolution layer.
        bn1 (nn.BatchNorm2d): First batch normalization layer.
        prelu (nn.PReLU): Parametric ReLU activation layer.
        DropOut (nn.Dropout): Spatial dropout layer.
        conv2 (nn.Conv2d): Second 3x3 convolution layer.
        bn2 (nn.BatchNorm2d): Second batch normalization layer.
        SpatialAttention (SpatialAttention): Spatial attention module.
        use_attention (bool): Flag to enable/disable attention layers.
        SEBlock (SEBlock): Channel attention module.
    """
    def __init__(self, channels=64, use_attention=ATTENTION_MECHANISM):
        """Initialize SRDRNResidualBlock.

        Parameters:
            channels (int, optional): Number of feature channels. Defaults to 64.
            use_attention (bool, optional): Whether attention layers are active. Defaults to ATTENTION_MECHANISM.
        """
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
        """Forward pass through residual block with attention and skip connection.

        Parameters:
            x (torch.Tensor): Input feature tensor of shape (B, C, H, W).

        Returns:
            torch.Tensor: Output residual tensor of shape (B, C, H, W).
        """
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
    """Spatial upsampling block using 3x3 convolution and bilinear interpolation.

    Attributes:
        conv (nn.Conv2d): 3x3 feature processing convolution.
        prelu (nn.PReLU): Parametric ReLU activation layer.
        DropOut (nn.Dropout): Dropout layer.
        scale (int or float): Upscaling factor.
    """
    def __init__(self, in_channels, scale):
        """Initialize UpsampleBlock.

        Parameters:
            in_channels (int): Input feature channel count.
            scale (int or float): Upscaling factor.
        """
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.prelu = nn.PReLU()
        self.DropOut = nn.Dropout(p=0.3)
        self.scale = scale

    def forward(self, x):
        """Forward pass performing feature refinement and bilinear upsampling.

        Parameters:
            x (torch.Tensor): Input feature tensor.

        Returns:
            torch.Tensor: Upsampled output feature tensor.
        """
        x = self.DropOut(self.prelu(self.conv(x)))
        #x = F.relu(self.conv(x))
        x = F.interpolate(x, scale_factor=self.scale, mode='bilinear', align_corners=False)
        return x

# 6. SRDRN
class SRDRN(nn.Module):
    """Super-Resolution Deep Residual Network (SRDRN) main model architecture.

    Attributes:
        use_terrain (bool): Enables topographic elevation feature fusion.
        spatial_dropout (nn.Dropout): Initial dropout layer.
        noise (GaussianNoise): Gaussian noise generator.
        conv_input (nn.Conv2d): Input convolution mapping to 64 channels.
        prelu (nn.PReLU): PReLU activation layer.
        res_blocks (nn.Sequential): Stack of SRDRNResidualBlocks.
        conv_mid (nn.Conv2d): Middle convolution before global skip connection.
        bn_mid (nn.BatchNorm2d): Middle batch normalization layer.
        upsampling (nn.Sequential): Upsampling module (PixelShuffle or sequential UpsampleBlocks).
        global_attention (SpatialAttention): Global spatial attention module.
        fusion (nn.Conv2d, optional): Terrain feature fusion convolution (if use_terrain=True).
        conv_output (nn.Conv2d): Final convolution output layer.
    """
    def __init__(self,
                 in_channels=1,
                 out_channels=1,
                 step_range=1,
                 num_res_blocks=16,
                 upscale_factors=(2, 2, 3),
                 pixel_shuffle_mode=True,  # Tambahkan ini
                 use_terrain=True):        # Tambahkan ini
        """Initialize SRDRN network architecture.

        Parameters:
            in_channels (int, optional): Input channel count. Defaults to 1.
            out_channels (int, optional): Target output channel count. Defaults to 1.
            step_range (int, optional): Forecast lead step index. Defaults to 1.
            num_res_blocks (int, optional): Number of residual blocks. Defaults to 16.
            upscale_factors (tuple, optional): Spatial upscale factors. Defaults to (2, 2, 3).
            pixel_shuffle_mode (bool, optional): Whether to use PixelShuffle upscaling. Defaults to True.
            use_terrain (bool, optional): Whether to fuse DEM terrain features. Defaults to True.
        """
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
        """Forward pass of the SRDRN super-resolution network.

        Parameters:
            x (torch.Tensor): Low-resolution GCM input tensor of shape (B, C_in, H_in, W_in).
            dem_srtm_60 (torch.Tensor, optional): High-resolution DEM tensor if use_terrain=True.

        Returns:
            torch.Tensor: High-resolution downscaled prediction tensor of shape (B, C_out, H_out, W_out).
        """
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


