"""Unified Multi-Parameter Climate NetCDF Exporter for Pekalongan 1km Grid.

This utility merges the high-resolution corrected climate variables from:
1. S2S_System: `prec_corr` (Precipitation in mm/day) & `rh_corr` (Relative Humidity in %)
2. S2S_Tavg:   `tavg_corr` (Mean Air Temperature in °C)

Into a single, standardized CF-compliant multi-variable master NetCDF:
`pekalongan_climate_1km.nc` (or specified destination).
"""

import os
import sys
import argparse
from pathlib import Path
from datetime import datetime
from typing import Optional
import xarray as xr
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent

# Support running from root or inside S2S_System wrapper
if (ROOT_DIR / "S2S_Precip").exists():
    PRECIP_DIR = ROOT_DIR / "S2S_Precip"
    TAVG_DIR = ROOT_DIR / "S2S_Tavg"
    SYSTEM_WRAPPER = ROOT_DIR
elif (ROOT_DIR / "S2S_System" / "S2S_Precip").exists():
    PRECIP_DIR = ROOT_DIR / "S2S_System" / "S2S_Precip"
    TAVG_DIR = ROOT_DIR / "S2S_System" / "S2S_Tavg"
    SYSTEM_WRAPPER = ROOT_DIR / "S2S_System"
else:
    PRECIP_DIR = ROOT_DIR / "S2S_System"
    TAVG_DIR = ROOT_DIR / "S2S_Tavg"
    SYSTEM_WRAPPER = ROOT_DIR

PRECIP_NC = PRECIP_DIR / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pekalongan_1km.nc"
TAVG_NC = TAVG_DIR / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pekalongan_1km.nc"
SYSTEM_NC = PRECIP_NC
DEFAULT_OUT = SYSTEM_WRAPPER / "pekalongan_climate_1km.nc"


def export_unified_climate_nc(
    system_nc_path: Optional[str] = None,
    tavg_nc_path: Optional[str] = None,
    output_path: Optional[str] = None,
    overwrite: bool = True
) -> Path:
    """Consolidate prec_corr, rh_corr, and tavg_corr into unified NetCDF."""
    sys_p = Path(system_nc_path or SYSTEM_NC)
    tavg_p = Path(tavg_nc_path or TAVG_NC)
    out_p = Path(output_path or DEFAULT_OUT)

    print("=" * 80)
    print("🌍 GENERATING UNIFIED MULTI-PARAMETER CLIMATE NETCDF (PEKALONGAN 1KM)")
    print("=" * 80)
    print(f"[*] Precipitation & RH Source : {sys_p}")
    print(f"[*] Temperature Source        : {tavg_p}")
    print(f"[*] Unified Output Path       : {out_p}")
    print("=" * 80)

    if not sys_p.exists():
        raise FileNotFoundError(f"Source NetCDF not found: {sys_p}")
    if not tavg_p.exists():
        raise FileNotFoundError(f"Source NetCDF not found: {tavg_p}")

    ds_sys = xr.open_dataset(sys_p)
    ds_tavg = xr.open_dataset(tavg_p)

    data_vars = {}

    # 1. Extract Precipitation variables
    if "prec_corr" in ds_sys:
        prec_da = ds_sys["prec_corr"].copy()
        prec_da.attrs = {
            "units": "mm/day",
            "long_name": "Blended High-Resolution Daily Accumulated Precipitation",
            "standard_name": "precipitation_flux",
            "valid_min": 0.0,
        }
        data_vars["prec_corr"] = prec_da

    # 2. Extract Relative Humidity variables
    if "rh_corr" in ds_sys:
        rh_da = ds_sys["rh_corr"].copy()
        rh_da.attrs = {
            "units": "%",
            "long_name": "Corrected High-Resolution Daily Relative Humidity",
            "standard_name": "relative_humidity",
            "valid_min": 0.0,
            "valid_max": 100.0,
        }
        data_vars["rh_corr"] = rh_da

    # 3. Extract Temperature variables
    target_tavg_var = "tavg_corr" if "tavg_corr" in ds_tavg else "prec_corr"
    if target_tavg_var in ds_tavg:
        tavg_da = ds_tavg[target_tavg_var].copy()
        tavg_da.attrs = {
            "units": "degC",
            "long_name": "Blended High-Resolution Daily Mean Air Temperature",
            "standard_name": "air_temperature",
        }
        data_vars["tavg_corr"] = tavg_da

    if not data_vars:
        raise ValueError("No valid meteorological variables found to combine.")

    # Harmonize coordinate dimensions
    coords = {
        "Date": ds_sys["Date"],
        "lon": ds_sys["lon"],
        "lat": ds_sys["lat"],
    }

    unified_ds = xr.Dataset(data_vars=data_vars, coords=coords)

    # Add standard CF-Convention Global Metadata
    unified_ds.attrs = {
        "title": "Pekalongan 1km High-Resolution Multi-Parameter Climate Ground Truth",
        "institution": "BMKG / Universitas Diponegoro / S2S Pekalongan Research Group",
        "source": "S2S Multi-Model Blending, Stacking MLP ML Bias Correction & 2D IDW Orde 3",
        "spatial_resolution": "1 km x 1 km (50 x 50 grid cells)",
        "temporal_resolution": "Daily",
        "date_range": f"{str(unified_ds['Date'].values[0])[:10]} to {str(unified_ds['Date'].values[-1])[:10]}",
        "creation_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "conventions": "CF-1.8",
    }

    # Set compression encoding
    encoding = {}
    for var in unified_ds.data_vars:
        encoding[var] = {"zlib": True, "complevel": 5, "dtype": "float32"}

    if out_p.exists() and overwrite:
        out_p.unlink()

    os.makedirs(out_p.parent, exist_ok=True)
    unified_ds.to_netcdf(out_p, encoding=encoding)

    file_size_mb = out_p.stat().st_size / (1024 ** 2)
    print("\n" + "=" * 80)
    print("🎉 UNIFIED CLIMATE NETCDF GENERATED SUCCESSFULLY!")
    print(f"[*] File Destination : {out_p}")
    print(f"[*] File Size        : {file_size_mb:.2f} MB")
    print(f"[*] Timestamps       : {len(unified_ds['Date'])} days")
    print(f"[*] Variables ({len(unified_ds.data_vars)})    : {', '.join(unified_ds.data_vars.keys())}")
    for var in unified_ds.data_vars:
        v = unified_ds[var].values
        valid_v = v[~np.isnan(v)]
        print(f"    - {var:10s}: Min = {valid_v.min():.2f}, Max = {valid_v.max():.2f}, Mean = {valid_v.mean():.2f} {unified_ds[var].attrs.get('units','')}")
    print("=" * 80)

    ds_sys.close()
    ds_tavg.close()
    unified_ds.close()
    return out_p


def main():
    parser = argparse.ArgumentParser(description="Generate Unified Multi-Parameter Climate NetCDF (Pekalongan 1km)")
    parser.add_argument("--sys-nc", type=str, default=None, help="Path to S2S_System pekalongan_1km.nc")
    parser.add_argument("--tavg-nc", type=str, default=None, help="Path to S2S_Tavg pekalongan_1km.nc")
    parser.add_argument("--output", type=str, default=None, help="Path for output pekalongan_climate_1km.nc")
    args = parser.parse_args()

    export_unified_climate_nc(
        system_nc_path=args.sys_nc,
        tavg_nc_path=args.tavg_nc,
        output_path=args.output
    )


if __name__ == "__main__":
    main()
