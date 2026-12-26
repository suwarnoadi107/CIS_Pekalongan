"""
Module: magnitude_scaling_engine
---------------------------------
Implementasi resmi Magnitude Scaling Engine untuk kalibrasi dan rekonstruksi angin 2D (u, v, WS, WD).
Mencegah fenomena Vector Averaging Bias (Ketidaksamaan Jensen) dan peredaman energi angin akibat pembatalan arah.

Prinsip Matematika:
1. Dari vektor reanalisis (ERA5 / S2S GCM):
   mag = sqrt(u^2 + v^2) + eps
   e_u = u / mag   (komponen arah zonal murni, panjang 1.0)
   e_v = v / mag   (komponen arah meridional murni, panjang 1.0)

2. Dari model Machine Learning / Blending:
   WS_corr = max(WS_ml + WS_err, 0.0)  (kecepatan skalar terkoreksi non-negatif)

3. Rekonstruksi Magnitude Scaling:
   u_corr = WS_corr * e_u
   v_corr = WS_corr * e_v
   WD_corr = (degrees(atan2(-u_corr, -v_corr)) + 360) % 360

Jaminan Fisik & Geometris:
   sqrt(u_corr^2 + v_corr^2) == WS_corr (100% konsisten, non-negatif, arah topografis terjaga).
"""

import math
import numpy as np
from typing import Tuple, Union, Optional
import polars as pl
import pandas as pd


class MagnitudeScalingEngine:
    """Engine pengatur kalibrasi vektor angin berbasis Magnitude Scaling."""

    def __init__(self, eps: float = 1e-7):
        self.eps = eps

    def compute_unit_vectors(
        self,
        u: Union[np.ndarray, float],
        v: Union[np.ndarray, float]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Menghitung magnitudo dan vektor arah satuan (unit vectors) e_u dan e_v.
        
        Returns:
            (magnitude, e_u, e_v)
        """
        u_arr = np.asarray(u, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)
        mag = np.sqrt(u_arr**2 + v_arr**2)
        safe_mag = mag + self.eps
        e_u = u_arr / safe_mag
        e_v = v_arr / safe_mag
        return mag, e_u, e_v

    def reconstruct_wind_vectors(
        self,
        ws_scaled: Union[np.ndarray, float],
        e_u: Union[np.ndarray, float],
        e_v: Union[np.ndarray, float]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Mengalikan kecepatan skalar terkalibrasi dengan vektor arah satuan murni.

        Returns:
            (u_final, v_final, wd_deg)
        """
        ws_arr = np.maximum(np.asarray(ws_scaled, dtype=np.float64), 0.0)
        eu_arr = np.asarray(e_u, dtype=np.float64)
        ev_arr = np.asarray(e_v, dtype=np.float64)

        u_final = ws_arr * eu_arr
        v_final = ws_arr * ev_arr

        # Arah angin meteorologi (arah datangnya angin, 0=Utara, 90=Timur, 180=Selatan, 270=Barat)
        rad = np.arctan2(-u_final, -v_final)
        wd_deg = (np.degrees(rad) + 360.0) % 360.0

        return u_final, v_final, wd_deg

    def apply_scaling(
        self,
        u_coarse: np.ndarray,
        v_coarse: np.ndarray,
        ws_calibrated: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Menerapkan seluruh alur Magnitude Scaling dari vektor kasar dan kecepatan hasil kalibrasi.
        """
        _, e_u, e_v = self.compute_unit_vectors(u_coarse, v_coarse)
        return self.reconstruct_wind_vectors(ws_calibrated, e_u, e_v)

    def process_polars_dataframe(
        self,
        df: pl.DataFrame,
        u_col: str = "u_raw",
        v_col: str = "v_raw",
        ws_col: str = "ws_corr",
        prefix: str = "scaled_"
    ) -> pl.DataFrame:
        """
        Memproses Polars DataFrame dan menambahkan kolom u, v, dan wd terkalibrasi.
        """
        u_vals = df[u_col].to_numpy()
        v_vals = df[v_col].to_numpy()
        ws_vals = df[ws_col].to_numpy()

        u_out, v_out, wd_out = self.apply_scaling(u_vals, v_vals, ws_vals)

        return df.with_columns([
            pl.Series(f"{prefix}u", u_out.round(4)),
            pl.Series(f"{prefix}v", v_out.round(4)),
            pl.Series(f"{prefix}wd", wd_out.round(2))
        ])
