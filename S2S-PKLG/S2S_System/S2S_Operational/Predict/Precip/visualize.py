"""Visualization utilities for GCM S2S dataset predictions (Precipitation).

This module provides spatial plotting utilities for master Zarr output files generated
by the S2S pipeline, visualizing mean precipitation maps alongside rainfall
exceedance probability maps over specified geographic extents using Cartopy and Matplotlib.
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

MASTER_ZARR = get_master_zarr_path("Precip")


def plot_zarr_model(ds_model, gcm_name="ALL", step_index=5, date_str=None):
    """Plot Mean Precipitation and BMKG Rain Probability maps from an xarray dataset."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), subplot_kw={'projection': ccrs.PlateCarree()})

    # ---------------- PANEL 1: Mean Precipitation ----------------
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
    cbar1.set_label('Mean Precipitation (mm/day)', fontsize=12)
    ax1.set_title(f'{gcm_name} - Mean Precipitation (Precip)\nStep {step_index + 1} ({date_str or ""})', fontsize=14, fontweight='bold')

    # ---------------- PANEL 2: Probability of Rain (BMKG Threshold) ----------------
    ax2 = axes[1]
    ax2.set_extent([float(ds_model.lon.min()), float(ds_model.lon.max()),
                    float(ds_model.lat.min()), float(ds_model.lat.max())], crs=ccrs.PlateCarree())
    ax2.add_feature(cfeature.COASTLINE.with_scale('10m'), edgecolor='black', linewidth=1.2, zorder=3)

    prob_var = 'prob_20_50' if 'prob_20_50' in ds_model.data_vars else ('prob_10_20' if 'prob_10_20' in ds_model.data_vars else None)
    if not prob_var:
        prob_vars = [v for v in ds_model.data_vars if 'prob' in v]
        prob_var = prob_vars[0] if prob_vars else None

    if prob_var:
        prob_data = ds_model[prob_var].isel(step=step_index)
        im2 = ax2.contourf(ds_model.lon, ds_model.lat, prob_data, levels=np.linspace(0, 1, 11), cmap='OrRd', transform=ccrs.PlateCarree(), vmin=0.0, vmax=1.0)
        cbar_lbl = f'Probability ({prob_var})'
        p2_title = f'{gcm_name} - Rain Probability ({prob_var})\nStep {step_index + 1} ({date_str or ""})'
    else:
        im2 = ax2.contourf(ds_model.lon, ds_model.lat, mean_data, levels=20, cmap='OrRd', transform=ccrs.PlateCarree())
        cbar_lbl = 'Mean Data'
        p2_title = f'{gcm_name} - Rainfall Map\nStep {step_index + 1} ({date_str or ""})'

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
        print(f"Master Zarr belum ditemukan di {MASTER_ZARR}. Silakan jalankan operasional Precip terlebih dahulu.")
