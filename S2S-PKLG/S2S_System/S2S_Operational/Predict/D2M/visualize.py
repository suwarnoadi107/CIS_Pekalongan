"""Visualization utilities for GCM S2S dataset predictions (D2M).

This module provides spatial plotting utilities for master Zarr output files generated
by the S2S pipeline, visualizing dew point temperature maps alongside ensemble dewpoint/spread maps
over specified geographic extents using Cartopy and Matplotlib.
"""

import os
import sys
import glob
from pathlib import Path
from datetime import datetime
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Resolusi path master Zarr
_ops_dir = str(Path(__file__).resolve().parents[2])
if _ops_dir not in sys.path:
    sys.path.insert(0, _ops_dir)
from zarr_storage import get_master_zarr_path

MASTER_ZARR = get_master_zarr_path("D2M")


def plot_zarr_model(ds_model, gcm_name="ALL", step_index=5, date_str=None):
    """Plot Mean D2M and Ensemble Dewpoint/Spread maps from an xarray dataset."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), subplot_kw={'projection': ccrs.PlateCarree()})

    # ---------------- PANEL 1: Mean Dew Point Temperature ----------------
    ax1 = axes[0]
    ax1.set_extent([float(ds_model.lon.min()), float(ds_model.lon.max()),
                    float(ds_model.lat.min()), float(ds_model.lat.max())], crs=ccrs.PlateCarree())
    ax1.add_feature(cfeature.COASTLINE.with_scale('10m'), edgecolor='black', linewidth=1.2, zorder=3)

    mean_data = ds_model['mean'].isel(step=step_index)
    im1 = ax1.contourf(ds_model.lon, ds_model.lat, mean_data, levels=20, cmap='YlGnBu', transform=ccrs.PlateCarree())

    gl1 = ax1.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, linestyle='--')
    gl1.top_labels = False
    gl1.right_labels = False

    cbar1 = plt.colorbar(im1, ax=ax1, orientation='horizontal', pad=0.08, shrink=0.8)
    cbar1.set_label('Mean Dew Point Temperature (°C)', fontsize=12)
    ax1.set_title(f'{gcm_name} - Mean Dew Point (D2M)\nStep {step_index + 1} ({date_str or ""})', fontsize=14, fontweight='bold')

    # ---------------- PANEL 2: Ensemble Spread / Max Dew Point (Opsi B) ----------------
    ax2 = axes[1]
    ax2.set_extent([float(ds_model.lon.min()), float(ds_model.lon.max()),
                    float(ds_model.lat.min()), float(ds_model.lat.max())], crs=ccrs.PlateCarree())
    ax2.add_feature(cfeature.COASTLINE.with_scale('10m'), edgecolor='black', linewidth=1.2, zorder=3)

    if 'std' in ds_model.data_vars:
        p2_data = ds_model['std'].isel(step=step_index)
        cbar_lbl = 'Ensemble Std Dev (°C)'
        p2_title = f'{gcm_name} - Ensemble Spread (Std)\nStep {step_index + 1} ({date_str or ""})'
    elif 'max' in ds_model.data_vars:
        p2_data = ds_model['max'].isel(step=step_index)
        cbar_lbl = 'Ensemble Max Dew Point (°C)'
        p2_title = f'{gcm_name} - Ensemble Peak D2M\nStep {step_index + 1} ({date_str or ""})'
    else:
        p2_data = mean_data
        cbar_lbl = 'Mean Data'
        p2_title = f'{gcm_name} - Dew Point Map\nStep {step_index + 1} ({date_str or ""})'

    im2 = ax2.contourf(ds_model.lon, ds_model.lat, p2_data, levels=20, cmap='PuBuGn', transform=ccrs.PlateCarree())
    gl2 = ax2.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, linestyle='--')
    gl2.top_labels = False
    gl2.right_labels = False

    cbar2 = plt.colorbar(im2, ax=ax2, orientation='horizontal', pad=0.08, shrink=0.8)
    cbar2.set_label(cbar_lbl, fontsize=12)
    ax2.set_title(p2_title, fontsize=14, fontweight='bold')

    plt.tight_layout()
    viz_dir = Path(__file__).resolve().parent / "VIZ"
    viz_dir.mkdir(parents=True, exist_ok=True)
    out_png = viz_dir / f"{gcm_name}_step_{step_index + 1}_visualization.png"
    plt.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved visualization to: {out_png}")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use('Agg')

    if MASTER_ZARR.exists():
        print(f"Loading master operational Zarr: {MASTER_ZARR}")
        ds_master = xr.open_zarr(MASTER_ZARR)
        # Select latest operational date
        latest_ds = ds_master.isel(time=-1)
        latest_date = str(latest_ds.time.values)[:10]
        print(f"Visualizing latest operational run: {latest_date}")

        for m in latest_ds.model.values:
            ds_m = latest_ds.sel(model=m)
            plot_zarr_model(ds_m, gcm_name=str(m), step_index=4, date_str=latest_date)
    else:
        print(f"Master Zarr belum ditemukan di {MASTER_ZARR}. Silakan jalankan operasional D2M terlebih dahulu.")
