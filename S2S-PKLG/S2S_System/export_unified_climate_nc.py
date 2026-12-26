"""Unified Multi-Parameter Climate NetCDF Exporter for Pekalongan 1km Grid.

This utility merges the high-resolution corrected climate variables from:
1. S2S_Precip: `prec_corr` (Precipitation in mm/day) & `rh_corr` (Relative Humidity in %)
2. S2S_Tavg:   `tavg_corr` (Mean Air Temperature in °C)
3. S2S_Tmin:   `tmin_corr` (Minimum Air Temperature in °C)
4. S2S_Tmax:   `tmax_corr` (Maximum Air Temperature in °C)
5. S2S_Wind:   `ws_corr` (Wind Speed in m/s), `u10_corr` (Zonal Wind in m/s),
               `v10_corr` (Meridional Wind in m/s), `wd_corr` (Wind Direction in °)
6. S2S_SSRD:   `srds_corr` (Surface Solar Radiation Downwards in W/m²)
7. S2S_D2M:    `d2m_corr` (Thermodynamic Dew Point Temperature in °C via Magnus equation)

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
if (ROOT_DIR / "S2S_ModelTraining" / "S2S_Precip").exists():
    SYSTEM_WRAPPER = ROOT_DIR / "S2S_ModelTraining"
elif (ROOT_DIR / "S2S_Precip").exists():
    SYSTEM_WRAPPER = ROOT_DIR
elif (ROOT_DIR / "S2S_System" / "S2S_ModelTraining" / "S2S_Precip").exists():
    SYSTEM_WRAPPER = ROOT_DIR / "S2S_System" / "S2S_ModelTraining"
else:
    SYSTEM_WRAPPER = ROOT_DIR

PRECIP_DIR = SYSTEM_WRAPPER / "S2S_Precip"
TAVG_DIR = SYSTEM_WRAPPER / "S2S_Tavg"
TMIN_DIR = SYSTEM_WRAPPER / "S2S_Tmin"
TMAX_DIR = SYSTEM_WRAPPER / "S2S_Tmax"
WIND_DIR = SYSTEM_WRAPPER / "S2S_Wind"
SSRD_DIR = SYSTEM_WRAPPER / "S2S_SSRD"
D2M_DIR = SYSTEM_WRAPPER / "S2S_D2M"
RH_DIR = SYSTEM_WRAPPER / "S2S_RH"

PRECIP_NC = PRECIP_DIR / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pekalongan_1km.nc"
TAVG_NC = TAVG_DIR / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pekalongan_1km.nc"
TMIN_NC = TMIN_DIR / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pekalongan_1km.nc"
TMAX_NC = TMAX_DIR / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pekalongan_1km.nc"
WIND_NC = WIND_DIR / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pekalongan_1km.nc"
SSRD_NC = SSRD_DIR / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pekalongan_1km.nc"
SYSTEM_NC = PRECIP_NC
DEFAULT_OUT = SYSTEM_WRAPPER / "pekalongan_climate_1km.nc"


def calculate_dew_point_magnus(temp_c: np.ndarray, rh_percent: np.ndarray) -> np.ndarray:
    """
    Calculate 2m Dew Point Temperature (Td / D2M) using the August-Roche-Magnus thermodynamic formula.
    
    Standards : WMO / Sonntag (1990)
    Constants : b = 17.625, c = 243.04 °C
    Constraint: Td <= T (dew point depression >= 0, preventing super-saturation artifacts)
    """
    t = np.asarray(temp_c, dtype=np.float64)
    rh = np.clip(np.asarray(rh_percent, dtype=np.float64), 1.0, 100.0)
    b = 17.625
    c = 243.04
    gamma = (b * t) / (c + t) + np.log(rh / 100.0)
    td = (c * gamma) / (b - gamma)
    # Physically clamp: Dew point cannot exceed dry-bulb temperature
    return np.minimum(td, t)


def export_unified_climate_nc(
    system_nc_path: Optional[str] = None,
    tavg_nc_path: Optional[str] = None,
    tmin_nc_path: Optional[str] = None,
    tmax_nc_path: Optional[str] = None,
    wind_nc_path: Optional[str] = None,
    ssrd_nc_path: Optional[str] = None,
    output_path: Optional[str] = None,
    overwrite: bool = True
) -> Path:
    """Consolidate prec_corr, rh_corr, tavg_corr, tmin_corr, tmax_corr, ws_corr, u10_corr, v10_corr, wd_corr, d2m_corr into unified NetCDF."""
    sys_p = Path(system_nc_path or SYSTEM_NC)
    tavg_p = Path(tavg_nc_path or TAVG_NC)
    tmin_p = Path(tmin_nc_path or TMIN_NC)
    tmax_p = Path(tmax_nc_path or TMAX_NC)
    wind_p = Path(wind_nc_path or WIND_NC)
    ssrd_p = Path(ssrd_nc_path or SSRD_NC)
    out_p = Path(output_path or DEFAULT_OUT)

    print("=" * 80)
    print("🌍 GENERATING UNIFIED MULTI-PARAMETER CLIMATE NETCDF (PEKALONGAN 1KM)")
    print("=" * 80)
    print(f"[*] Precipitation & RH Source : {sys_p} ({'✅ Found' if sys_p.exists() else '❌ Missing'})")
    print(f"[*] Mean Temperature Source   : {tavg_p} ({'✅ Found' if tavg_p.exists() else '❌ Missing'})")
    print(f"[*] Minimum Temperature Source: {tmin_p} ({'✅ Found' if tmin_p.exists() else '⚠️ Missing'})")
    print(f"[*] Maximum Temperature Source: {tmax_p} ({'✅ Found' if tmax_p.exists() else '⚠️ Missing'})")
    print(f"[*] Wind (Speed & Vector) Src : {wind_p} ({'✅ Found' if wind_p.exists() else '⚠️ Missing'})")
    print(f"[*] Solar Radiation (SSRD) Src: {ssrd_p} ({'✅ Found' if ssrd_p.exists() else '⚠️ Missing'})")
    print(f"[*] Unified Master Output Path: {out_p}")
    print("=" * 80)

    if not sys_p.exists() and not tavg_p.exists():
        raise FileNotFoundError("Neither Precipitation nor Temperature NetCDF found.")

    data_vars = {}
    opened_datasets = []

    # 1. Extract Precipitation and RH
    if sys_p.exists():
        ds_sys = xr.open_dataset(sys_p)
        opened_datasets.append(ds_sys)
        if "prec_corr" in ds_sys:
            prec_da = ds_sys["prec_corr"].copy()
            prec_da.attrs = {
                "units": "mm/day",
                "long_name": "Blended High-Resolution Daily Accumulated Precipitation",
                "standard_name": "precipitation_flux",
                "valid_min": 0.0,
            }
            data_vars["prec_corr"] = prec_da

        if "rh_corr" in ds_sys:
            rh_da = ds_sys["rh_corr"].copy()
            data_vars["rh_corr"] = rh_da
        else:
            # Fallback to high-resolution corrected RH Parquet dataset
            rh_pq = PRECIP_DIR / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pklg_rh_corrected.parquet"
            if not rh_pq.exists():
                rh_pq = TAVG_DIR / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pklg_tavg_corrected.parquet"
            if rh_pq.exists() and "Date" in ds_sys and "lat" in ds_sys and "lon" in ds_sys:
                try:
                    import polars as pl
                    df_rh = pl.read_parquet(rh_pq)
                    rh_col = "mswx_rh_corrected" if "mswx_rh_corrected" in df_rh.columns else "rh_corrected"
                    if rh_col in df_rh.columns:
                        df_sorted = df_rh.sort(["date", "lat", "lon"])
                        n_dates = len(ds_sys["Date"])
                        n_lats = len(ds_sys["lat"])
                        n_lons = len(ds_sys["lon"])
                        rh_arr = df_sorted[rh_col].to_numpy().reshape((n_dates, n_lats, n_lons))
                        rh_da = xr.DataArray(
                            data=rh_arr.astype(np.float32),
                            dims=["Date", "lat", "lon"],
                            coords={"Date": ds_sys["Date"], "lat": ds_sys["lat"], "lon": ds_sys["lon"]}
                        )
                        data_vars["rh_corr"] = rh_da
                        print(f"  [✓] Loaded rh_corr from {rh_pq.name} ({rh_arr.shape})")
                except Exception as ex_rh:
                    print(f"  [*] Warning reading RH parquet: {ex_rh}")

        if "rh_corr" in data_vars:
            data_vars["rh_corr"].attrs = {
                "units": "%",
                "long_name": "Corrected High-Resolution Daily Relative Humidity",
                "standard_name": "relative_humidity",
                "valid_min": 0.0,
                "valid_max": 100.0,
            }

    # 2. Extract Mean Temperature (Tavg)
    if tavg_p.exists():
        ds_tavg = xr.open_dataset(tavg_p)
        opened_datasets.append(ds_tavg)
        target_tavg_var = "tavg_corr" if "tavg_corr" in ds_tavg else ("prec_corr" if "prec_corr" in ds_tavg else None)
        if target_tavg_var:
            tavg_da = ds_tavg[target_tavg_var].copy()
            tavg_da.attrs = {
                "units": "degC",
                "long_name": "Blended High-Resolution Daily Mean Air Temperature",
                "standard_name": "air_temperature",
            }
            data_vars["tavg_corr"] = tavg_da

    # 3. Extract Minimum Temperature (Tmin)
    if tmin_p.exists():
        ds_tmin = xr.open_dataset(tmin_p)
        opened_datasets.append(ds_tmin)
        target_tmin_var = "tmin_corr" if "tmin_corr" in ds_tmin else ("prec_corr" if "prec_corr" in ds_tmin else None)
        if target_tmin_var:
            tmin_da = ds_tmin[target_tmin_var].copy()
            tmin_da.attrs = {
                "units": "degC",
                "long_name": "Blended High-Resolution Daily Minimum Air Temperature",
                "standard_name": "air_temperature_minimum",
            }
            data_vars["tmin_corr"] = tmin_da

    # 4. Extract Maximum Temperature (Tmax)
    if tmax_p.exists():
        ds_tmax = xr.open_dataset(tmax_p)
        opened_datasets.append(ds_tmax)
        target_tmax_var = "tmax_corr" if "tmax_corr" in ds_tmax else ("prec_corr" if "prec_corr" in ds_tmax else None)
        if target_tmax_var:
            tmax_da = ds_tmax[target_tmax_var].copy()
            tmax_da.attrs = {
                "units": "degC",
                "long_name": "Blended High-Resolution Daily Maximum Air Temperature",
                "standard_name": "air_temperature_maximum",
            }
            data_vars["tmax_corr"] = tmax_da

    # 5. Extract Wind (Speed, Vectors, Direction) via Native Magnitude Scaling
    if wind_p.exists():
        ds_wind = xr.open_dataset(wind_p)
        opened_datasets.append(ds_wind)
        if "ws_corr" in ds_wind:
            ws_da = ds_wind["ws_corr"].copy()
            ws_da.attrs = {
                "units": "m s-1",
                "long_name": "Blended High-Resolution Daily 10m Wind Speed (Magnitude Scaled)",
                "standard_name": "wind_speed",
                "valid_min": 0.0,
                "valid_max": 35.0,
            }
            data_vars["ws_corr"] = ws_da

        if "u10_corr" in ds_wind:
            u_da = ds_wind["u10_corr"].copy()
            u_da.attrs = {
                "units": "m s-1",
                "long_name": "Blended High-Resolution Daily 10m Zonal Wind Component (Eastward)",
                "standard_name": "eastward_wind",
            }
            data_vars["u10_corr"] = u_da

        if "v10_corr" in ds_wind:
            v_da = ds_wind["v10_corr"].copy()
            v_da.attrs = {
                "units": "m s-1",
                "long_name": "Blended High-Resolution Daily 10m Meridional Wind Component (Northward)",
                "standard_name": "northward_wind",
            }
            data_vars["v10_corr"] = v_da

        if "wd_corr" in ds_wind:
            wd_da = ds_wind["wd_corr"].copy()
            wd_da.attrs = {
                "units": "degrees",
                "long_name": "Blended Daily 10m Meteorological Wind Direction (Coming From)",
                "standard_name": "wind_from_direction",
                "valid_min": 0.0,
                "valid_max": 360.0,
            }
            data_vars["wd_corr"] = wd_da

    # 6. Extract Surface Solar Radiation Downwards (SSRD)
    if ssrd_p.exists():
        ds_ssrd = xr.open_dataset(ssrd_p)
        opened_datasets.append(ds_ssrd)
        target_ssrd_var = "srds_corr" if "srds_corr" in ds_ssrd else ("prec_corr" if "prec_corr" in ds_ssrd else None)
        if target_ssrd_var:
            ssrd_da = ds_ssrd[target_ssrd_var].copy()
            ssrd_da.attrs = {
                "units": "W m-2",
                "long_name": "Blended High-Resolution Surface Solar Radiation Downwards",
                "standard_name": "surface_downwelling_shortwave_flux_in_air",
                "valid_min": 0.0,
            }
            data_vars["srds_corr"] = ssrd_da

    if not data_vars:
        raise ValueError("No valid meteorological variables found to combine.")

    # Harmonize Date coordinates: intersection of dates across variables
    common_dates = None
    for k, da in data_vars.items():
        d_set = set(da["Date"].values)
        if common_dates is None:
            common_dates = d_set
        else:
            common_dates = common_dates.intersection(d_set)

    if not common_dates:
        first_da = list(data_vars.values())[0]
        sorted_dates = first_da["Date"].values
    else:
        sorted_dates = np.array(sorted(list(common_dates)))

    aligned_vars = {}
    base_ref = list(data_vars.values())[0]
    for k, da in data_vars.items():
        if len(da["Date"]) != len(sorted_dates) or not np.array_equal(da["Date"].values, sorted_dates):
            aligned_vars[k] = da.sel(Date=sorted_dates)
        else:
            aligned_vars[k] = da

    # Harmonize spatial dimensions if needed (transpose to Date, lon, lat or Date, lat, lon)
    target_dims = base_ref.dims
    for k in list(aligned_vars.keys()):
        if aligned_vars[k].dims != target_dims:
            aligned_vars[k] = aligned_vars[k].transpose(*target_dims)

    coords = {
        "Date": sorted_dates,
        target_dims[1]: base_ref[target_dims[1]],
        target_dims[2]: base_ref[target_dims[2]],
    }

    # 7. High-Precision Thermodynamic Derivation of 2m Dew Point Temperature (D2M)
    if "tavg_corr" in aligned_vars and "rh_corr" in aligned_vars:
        t_vals = aligned_vars["tavg_corr"].values
        rh_vals = aligned_vars["rh_corr"].values
        d2m_vals = calculate_dew_point_magnus(t_vals, rh_vals)

        d2m_da = xr.DataArray(
            data=d2m_vals.astype(np.float32),
            dims=aligned_vars["tavg_corr"].dims,
            coords=aligned_vars["tavg_corr"].coords,
            attrs={
                "units": "degC",
                "long_name": "Thermodynamic High-Resolution Daily 2m Dew Point Temperature",
                "standard_name": "dew_point_temperature",
                "derivation_formula": "August-Roche-Magnus (b=17.625, c=243.04 degC) from tavg_corr and rh_corr",
                "valid_min": -10.0,
                "valid_max": 40.0,
            }
        )
        aligned_vars["d2m_corr"] = d2m_da
        print("  [✓] Successfully derived 7th parameter: d2m_corr (Thermodynamic Dew Point Temperature)")

    # 8. Physical Sanity & Cross-Variable Thermodynamic Bounds Enforcement
    if "tmin_corr" in aligned_vars and "tavg_corr" in aligned_vars and "tmax_corr" in aligned_vars:
        tmin_arr = aligned_vars["tmin_corr"].values
        tavg_arr = aligned_vars["tavg_corr"].values
        tmax_arr = aligned_vars["tmax_corr"].values

        # Ensure Tmin <= Tavg <= Tmax physically
        tmin_clean = np.minimum(tmin_arr, tavg_arr)
        tmax_clean = np.maximum(tmax_arr, tavg_arr)
        tavg_clean = np.clip(tavg_arr, tmin_clean, tmax_clean)

        aligned_vars["tmin_corr"].values = tmin_clean.astype(np.float32)
        aligned_vars["tavg_corr"].values = tavg_clean.astype(np.float32)
        aligned_vars["tmax_corr"].values = tmax_clean.astype(np.float32)
        print("  [✓] Applied physical thermodynamic bound: Tmin <= Tavg <= Tmax")

    if "prec_corr" in aligned_vars:
        aligned_vars["prec_corr"].values = np.maximum(aligned_vars["prec_corr"].values, 0.0).astype(np.float32)
    if "rh_corr" in aligned_vars:
        aligned_vars["rh_corr"].values = np.clip(aligned_vars["rh_corr"].values, 0.0, 100.0).astype(np.float32)
    if "ws_corr" in aligned_vars:
        aligned_vars["ws_corr"].values = np.maximum(aligned_vars["ws_corr"].values, 0.0).astype(np.float32)
    if "d2m_corr" in aligned_vars and "tavg_corr" in aligned_vars:
        aligned_vars["d2m_corr"].values = np.minimum(aligned_vars["d2m_corr"].values, aligned_vars["tavg_corr"].values).astype(np.float32)

    unified_ds = xr.Dataset(data_vars=aligned_vars, coords=coords)

    # Standard CF-Convention Global Metadata
    unified_ds.attrs = {
        "title": "Pekalongan 1km High-Resolution Multi-Parameter Climate Ground Truth",
        "institution": "BMKG / Universitas Diponegoro / S2S Pekalongan Research Group",
        "source": "S2S Multi-Model Blending, Stacking ML Bias Correction, Native Magnitude Scaling & 2D IDW Orde 1",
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

    # Automatically export/update D2M in high-resolution tabular parquet stores
    try:
        import polars as pl
        p_tavg_pq = TAVG_DIR / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pklg_tavg_corrected.parquet"
        if p_tavg_pq.exists():
            df_t = pl.read_parquet(p_tavg_pq)
            if "mswx_tavg_corrected" in df_t.columns and "mswx_rh_corrected" in df_t.columns:
                t_arr = df_t["mswx_tavg_corrected"].to_numpy()
                rh_arr = df_t["mswx_rh_corrected"].to_numpy()
                d2m_arr = calculate_dew_point_magnus(t_arr, rh_arr)
                df_d2m = df_t.with_columns(pl.Series("mswx_d2m_corrected", d2m_arr))
                
                for base_d in [PRECIP_DIR, TAVG_DIR, D2M_DIR]:
                    target_pq = base_d / "Met_ML_Training" / "_DATASET_NEW" / "_PKLG_DATA" / "pklg_d2m_corrected.parquet"
                    if target_pq.parent.exists():
                        df_d2m.write_parquet(target_pq, compression="zstd")
                        print(f"  [✓] Exported D2M tabular grid to: {target_pq.name} ({len(df_d2m):,} rows)")
    except Exception as ex_pq:
        print(f"  [*] Warning saving D2M parquet: {ex_pq}")

    file_size_mb = out_p.stat().st_size / (1024 ** 2)
    print("\n" + "=" * 80)
    print("🎉 UNIFIED CLIMATE NETCDF GENERATED SUCCESSFULLY!")
    print(f"[*] File Destination : {out_p}")
    print(f"[*] File Size        : {file_size_mb:.2f} MB")
    print(f"[*] Timestamps       : {len(unified_ds['Date'])} days ({str(unified_ds['Date'].values[0])[:10]} s/d {str(unified_ds['Date'].values[-1])[:10]})")
    print(f"[*] Variables ({len(unified_ds.data_vars)})    : {', '.join(unified_ds.data_vars.keys())}")
    for var in unified_ds.data_vars:
        v = unified_ds[var].values
        valid_v = v[~np.isnan(v)]
        if len(valid_v) > 0:
            print(f"    - {var:10s}: Min = {valid_v.min():.2f}, Max = {valid_v.max():.2f}, Mean = {valid_v.mean():.2f} {unified_ds[var].attrs.get('units','')}")
    print("=" * 80)

    for ds in opened_datasets:
        try:
            ds.close()
        except Exception:
            pass
    unified_ds.close()
    return out_p


def main():
    parser = argparse.ArgumentParser(description="Generate Unified Multi-Parameter Climate NetCDF (Pekalongan 1km)")
    parser.add_argument("--sys-nc", type=str, default=None, help="Path to S2S_Precip pekalongan_1km.nc")
    parser.add_argument("--tavg-nc", type=str, default=None, help="Path to S2S_Tavg pekalongan_1km.nc")
    parser.add_argument("--tmin-nc", type=str, default=None, help="Path to S2S_Tmin pekalongan_1km.nc")
    parser.add_argument("--tmax-nc", type=str, default=None, help="Path to S2S_Tmax pekalongan_1km.nc")
    parser.add_argument("--wind-nc", type=str, default=None, help="Path to S2S_Wind pekalongan_1km.nc")
    parser.add_argument("--ssrd-nc", type=str, default=None, help="Path to S2S_SSRD pekalongan_1km.nc")
    parser.add_argument("--output", type=str, default=None, help="Path for output pekalongan_climate_1km.nc")
    args = parser.parse_args()

    export_unified_climate_nc(
        system_nc_path=args.sys_nc,
        tavg_nc_path=args.tavg_nc,
        tmin_nc_path=args.tmin_nc,
        tmax_nc_path=args.tmax_nc,
        wind_nc_path=args.wind_nc,
        ssrd_nc_path=args.ssrd_nc,
        output_path=args.output
    )


if __name__ == "__main__":
    main()
