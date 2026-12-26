"""GCM S2S spatial downscaling predictor class (Precip).

This module provides the `DownscaleGCMS2S` class to initialize the SRDRN neural network,
load trained weights from disk, execute forward-pass predictions, and denormalize outputs.
"""

import sys
from pathlib import Path
from .modul import *
from .config import *
from .data_preprocessing_modul import *
from .data_preprocessing import *
from .srdrn import *

_ops_dir = str(Path(__file__).resolve().parents[3])
if _ops_dir not in sys.path:
    sys.path.insert(0, _ops_dir)
from zarr_storage import SHARED_REG_CACHE


class DownscaleGCMS2S():
    """Predictor class managing model instantiation, weight loading, and downscaling."""

    def __init__(self, MODEL_PATH, MEAN_STD_PATH,
                PREDICTOR_ARRAY, USE_TERRAIN, DEM_ARRAY,
                GCM_MODEL_NAME, STEP,
                Z_SCORE, IN_CHANNELS, OUT_CHANNELS,
                NUM_RES_BLOCK, UPSCALE_FACTOR, PIXEL_SHUFFLE_MODE,
                DEVICE):
        self.model_path = MODEL_PATH
        self.mean_std_path = MEAN_STD_PATH

        self.predictor = PREDICTOR_ARRAY
        self.is_terrain = USE_TERRAIN
        self.dem_array = DEM_ARRAY

        self.gcm_model_name = GCM_MODEL_NAME
        self.step_range = STEP

        self.z_score = Z_SCORE
        self.in_channels = IN_CHANNELS
        self.out_channels = OUT_CHANNELS
        self.num_res_block = NUM_RES_BLOCK
        self.upscale_factor = UPSCALE_FACTOR
        self.pixel_shuffle = PIXEL_SHUFFLE_MODE

        self.device = DEVICE

    def MeanStdVar(self):
        """Load output variable mean and standard deviation for denormalization using Polars."""
        subsystem_name = Path(__file__).resolve().parent.parent.name
        reg_file = Path(self.mean_std_path) / 'normalization_registry.parquet'
        reg_key = str(reg_file)

        if reg_key not in SHARED_REG_CACHE:
            if reg_file.exists():
                try:
                    SHARED_REG_CACHE[reg_key] = pl.read_parquet(reg_file)
                except Exception:
                    SHARED_REG_CACHE[reg_key] = None
            else:
                SHARED_REG_CACHE[reg_key] = None

        reg_df = SHARED_REG_CACHE.get(reg_key)
        if reg_df is not None:
            try:
                match = reg_df.filter(
                    (pl.col('gcm') == self.gcm_model_name.upper()) &
                    (pl.col('step') == int(self.step_range)) &
                    (pl.col('role') == 'target')
                )
                if len(match) > 0:
                    mean = float(match['mean'][0])
                    std = float(match['std'][0])

                    if subsystem_name.upper() == 'SSRD' and mean < 50.0:
                        raise ValueError(
                            f'[Sanity Check Failed] Nilai Mean ({mean}) untuk SSRD terlalu kecil (< 50 W/m^2).'
                        )
                    if subsystem_name.upper() == 'WIND' and (mean > 50.0 or mean < 0.0):
                        raise ValueError(
                            f'[Sanity Check Failed] Nilai Mean ({mean}) untuk Wind tidak wajar (> 50 m/s atau < 0).'
                        )
                    return mean, std
            except ValueError:
                raise
            except Exception:
                pass

        norm_file = Path(self.mean_std_path) / f'{subsystem_name}_{self.gcm_model_name.upper()}_{self.step_range}.csv'
        if not norm_file.exists():
            for fb in ['Tmin', 'Tmax', 'Tavg', 'D2M', 'Wind', 'SSRD', 'Precip']:
                fb_f = Path(self.mean_std_path) / f'{fb}_{self.gcm_model_name.upper()}_{self.step_range}.csv'
                if fb_f.exists():
                    norm_file = fb_f
                    break

        if not norm_file.exists():
            raise FileNotFoundError(f'Parameter normalisasi tidak ditemukan di {self.mean_std_path} untuk {self.gcm_model_name} step {self.step_range}')

        prec_df = pl.read_csv(norm_file)
        match_y = prec_df.filter(pl.col('Variable').str.ends_with('Y'))
        if len(match_y) > 0:
            mean = float(match_y['Mean'][0])
            std = float(match_y['STD'][0])
        elif len(prec_df) >= 2:
            mean = float(prec_df['Mean'][1])
            std = float(prec_df['STD'][1])
        else:
            mean = float(prec_df['Mean'][0])
            std = float(prec_df['STD'][0])

        if subsystem_name.upper() == 'SSRD' and mean < 50.0:
            raise ValueError(
                f'[Sanity Check Failed] Nilai Mean ({mean}) untuk SSRD terlalu kecil (< 50 W/m^2).'
            )
        if subsystem_name.upper() == 'WIND' and (mean > 50.0 or mean < 0.0):
            raise ValueError(
                f'[Sanity Check Failed] Nilai Mean ({mean}) untuk Wind tidak wajar (> 50 m/s atau < 0).'
            )

        return mean, std

    def DefineModel(self):
        """Instantiate the SRDRN neural network architecture according to parameters."""
        model = SRDRN(
            in_channels=self.in_channels, out_channels=self.out_channels,
            step_range=self.step_range, num_res_blocks=self.num_res_block, upscale_factors=self.upscale_factor,
            pixel_shuffle_mode=self.pixel_shuffle, use_terrain=self.is_terrain
        )
        return model

    def LoadModel(self, model):
        """Load saved model parameters from `.pth` file and prepare model for evaluation."""
        downscale_model = f"{self.model_path}/srdrn_{self.gcm_model_name.upper()}_{self.step_range}.pth"
        model.load_state_dict(torch.load(downscale_model, map_location=self.device))
        model = model.to(self.device)
        model.eval()
        return model

    def PredictDownscale(self, model):
        """Run downscaling inference and denormalize high-resolution predictions."""
        with torch.no_grad():
            lr_img_tensor = self.predictor.to(self.device)

            dem_img_tensor = None
            if self.is_terrain == True and self.dem_array is not None:
                batch_size = lr_img_tensor.shape[0]
                dem_arr = self.dem_array.detach().cpu().numpy() if isinstance(self.dem_array, torch.Tensor) else self.dem_array
                if dem_arr.ndim == 4 and dem_arr.shape[0] == 1:
                    dem_data_replicated = np.repeat(dem_arr, batch_size, axis=0)
                elif dem_arr.ndim == 4 and dem_arr.shape[0] == batch_size:
                    dem_data_replicated = dem_arr
                else:
                    dem_data_replicated = np.repeat(dem_arr[:1], batch_size, axis=0)
                dem_img_tensor = torch.from_numpy(dem_data_replicated).float().to(self.device)

            sr_img_predicted = model(lr_img_tensor, dem_img_tensor) if self.is_terrain == True else model(lr_img_tensor)

        if self.z_score == True:
            mu_y, std_y = self.MeanStdVar()
        denormalized_sr_img_predicted = sr_img_predicted * std_y + mu_y if self.z_score == True else sr_img_predicted

        denormalized_predictions_np = denormalized_sr_img_predicted.cpu().detach().numpy()

        subsystem_name = Path(__file__).resolve().parent.parent.name.upper()
        if subsystem_name in ('PRECIP', 'SSRD', 'WIND'):
            denormalized_predictions_np = np.clip(denormalized_predictions_np, 0.0, None)

        return denormalized_predictions_np
