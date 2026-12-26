#!/usr/bin/env python3
"""
================================================================================
🌊 S2S_Operational: CENTRALIZED ZARR STORAGE & PRODUCT ENGINE
================================================================================
Modul penyimpanan terpusat berbasis Zarr (menggantikan NetCDF sepenuhnya):
- 1 Variabel = 2 Master Zarr Store di CIS_Pekalongan/Output/Weather_S2S/<Var>/:
  1. <var>_operational.zarr      -> 1 siklus inisialisasi terbaru (atomic overwrite, ringan untuk dashboard/produksi)
  2. <var>_master_compiled.zarr  -> kompilasi/akumulasi multi-hari (idempotent append along 'time' dimension)
- Opsi B: Statistik ensemble komprehensif (mean, std, min, max, median)
- Dukungan probabilitas curah hujan BMKG untuk subsistem Presipitasi
- Ekstraksi ringkas dan cepat untuk data titik stasiun ke CSV (s2s_<var>_stations.csv)
================================================================================
"""

import os
import shutil
import logging
from pathlib import Path
from datetime import datetime, date, timedelta
from typing import Optional, Union, Dict, List, Tuple

import numpy as np
import pandas as pd
import xarray as xr
import polars as pl

# Resolusi path dasar -> terpusat di CIS_Pekalongan/Output/Weather_S2S
OPERATIONAL_DIR = Path(__file__).resolve().parent
CIS_ROOT = OPERATIONAL_DIR.parents[2]
OUTPUT_DIR = CIS_ROOT / "Output" / "Weather_S2S"

# Koordinat domain spasial Pekalongan 1 km (50x50 / 60x60 grid)
LAT_MIN, LAT_MAX = -7.27, -6.78
LON_MIN, LON_MAX = 109.41, 109.90
N_LAT, N_LON = 50, 50

# Shared in-memory caches across all operational variable runners in the same process
SHARED_DEM_CACHE: Dict[Tuple[str, int], np.ndarray] = {}
SHARED_GCM_CACHE: Dict[Tuple[str, int, str], Tuple[xr.Dataset, np.ndarray, str, np.ndarray]] = {}
SHARED_REG_CACHE: Dict[str, Optional[pl.DataFrame]] = {}
SHARED_DOWNSCALE_DS_CACHE: Dict[str, xr.Dataset] = {}
_LATEST_VALID_GCM_DIR_CACHE: Dict[str, str] = {}


def _sanitize_zarr_dtypes(ds: xr.Dataset) -> xr.Dataset:
    """Konversi seluruh koordinat/variabel bertipe StringDType(na_object=nan) ke fixed Unicode (<U16) agar kompatibel dengan Zarr."""
    ds = ds.copy()
    for k in list(ds.coords.keys()):
        dt = ds.coords[k].dtype
        if dt.kind in ("O", "T", "U", "S") or "str" in str(dt).lower():
            vals = np.asarray([str(x) for x in ds.coords[k].values.flat], dtype="<U16").reshape(ds.coords[k].shape)
            ds.coords[k] = (ds.coords[k].dims, vals)
    for k in list(ds.data_vars.keys()):
        dt = ds[k].dtype
        if dt.kind in ("O", "T", "U", "S") or "str" in str(dt).lower():
            vals = np.asarray([str(x) for x in ds[k].values.flat], dtype="<U16").reshape(ds[k].shape)
            ds[k] = (ds[k].dims, vals)
    for v in ds.variables:
        ds[v].encoding.pop("chunks", None)
        ds[v].encoding.pop("preferred_chunks", None)
    return ds


def resolve_gcm_input_dir(input_root: str, target_dt: datetime, latency: int = 0) -> str:
    """Menentukan direktori input NetCDF GCM yang valid di Pulling/PROCESSED."""
    exact_str = target_dt.strftime("%Y%m%d")
    cand_exact = os.path.join(input_root, exact_str)
    if os.path.isdir(cand_exact) and os.path.exists(os.path.join(cand_exact, "T2M_ECMWF.nc")):
        return cand_exact

    if latency > 0:
        lat_str = (target_dt - timedelta(days=latency)).strftime("%Y%m%d")
        cand_lat = os.path.join(input_root, lat_str)
        if os.path.isdir(cand_lat) and os.path.exists(os.path.join(cand_lat, "T2M_ECMWF.nc")):
            return cand_lat

    lat3_str = (target_dt - timedelta(days=3)).strftime("%Y%m%d")
    cand_lat3 = os.path.join(input_root, lat3_str)
    if os.path.isdir(cand_lat3) and os.path.exists(os.path.join(cand_lat3, "T2M_ECMWF.nc")):
        return cand_lat3

    if input_root in _LATEST_VALID_GCM_DIR_CACHE:
        return _LATEST_VALID_GCM_DIR_CACHE[input_root]

    if os.path.isdir(input_root):
        subdirs = sorted(
            [d for d in os.listdir(input_root) if d.isdigit() and len(d) == 8],
            reverse=True
        )
        for d in subdirs:
            cand = os.path.join(input_root, d)
            if os.path.exists(os.path.join(cand, "T2M_ECMWF.nc")) and os.path.exists(os.path.join(cand, "PRECIP_ECMWF.nc")):
                _LATEST_VALID_GCM_DIR_CACHE[input_root] = cand
                return cand

    return cand_exact


_VAR_FOLDER_MAP = {
    "precip": "Precip",
    "tavg": "Tavg",
    "t2m": "Tavg",
    "tmin": "Tmin",
    "mn2t": "Tmin",
    "tmax": "Tmax",
    "mx2t": "Tmax",
    "d2m": "D2M",
    "rh": "RH",
    "ssrd": "SSRD",
    "srds": "SSRD",
    "wind": "Wind",
}


def get_master_zarr_path(var_name: str) -> Path:
    """Mengembalikan path Master Zarr operasional (1 siklus terbaru) untuk variabel tertentu.
    Format: CIS_Pekalongan/Output/Weather_S2S/<Var>/<var>_operational.zarr
    """
    var_clean = var_name.strip().lower()
    var_cap = _VAR_FOLDER_MAP.get(var_clean, var_name.strip().capitalize())
    var_dir = OUTPUT_DIR / var_cap
    var_dir.mkdir(parents=True, exist_ok=True)
    return var_dir / f"{var_cap.lower()}_operational.zarr"


def get_compiled_zarr_path(var_name: str) -> Path:
    """Mengembalikan path Master Zarr kompilasi multi-hari (append along 'time') untuk variabel tertentu.
    Format: CIS_Pekalongan/Output/Weather_S2S/<Var>/<var>_master_compiled.zarr
    """
    var_clean = var_name.strip().lower()
    var_cap = _VAR_FOLDER_MAP.get(var_clean, var_name.strip().capitalize())
    var_dir = OUTPUT_DIR / var_cap
    var_dir.mkdir(parents=True, exist_ok=True)
    return var_dir / f"{var_cap.lower()}_master_compiled.zarr"


def get_station_csv_path(var_name: str) -> Path:
    """Mengembalikan path tunggal CSV ekstraksi stasiun untuk variabel tertentu (tidak berlapis & nama tetap).
    Format: CIS_Pekalongan/Output/Weather_S2S/<Var>/s2s_<var>_stations.csv
    """
    zarr_p = get_master_zarr_path(var_name)
    var_slug = zarr_p.parent.name.lower()
    return zarr_p.parent / f"s2s_{var_slug}_stations.csv"


def _resolve_aws_stations_csv(local_extraction_csv: Optional[Union[str, Path]] = None) -> Optional[Path]:
    if local_extraction_csv and Path(local_extraction_csv).exists():
        return Path(local_extraction_csv)
    cands = [
        OPERATIONAL_DIR / "Predict" / "Precip" / "GCM_S2S_Product" / "aws_pekal.csv",
        OPERATIONAL_DIR.parent / "S2S_ModelTraining" / "S2S_Precip" / "DATA" / "AWS" / "aws_pekal.csv",
    ]
    for c in cands:
        if c.exists():
            return c
    return None


def export_station_csv_from_zarr(
    var_name: str,
    reference_dt: Optional[Union[str, date, datetime]] = None,
    local_extraction_csv: Optional[Union[str, Path]] = None,
    day_ds: Optional[xr.Dataset] = None
) -> Optional[Path]:
    """Mengekstrak nilai titik stasiun AWS dari Master Zarr (atau dataset harian) dan melakukan auto-replace
    ke file tunggal: CIS_Pekalongan/Output/Weather_S2S/<Var>/s2s_<var>_stations.csv
    """
    csv_file = get_station_csv_path(var_name)
    aws_csv = _resolve_aws_stations_csv(local_extraction_csv)
    if aws_csv is None:
        return None
    df_lokasi = pl.read_csv(aws_csv)

    if day_ds is not None:
        ds_slice = day_ds.isel(time=0).load() if "time" in day_ds.dims else day_ds.load()
        if "time" in day_ds.coords and day_ds.time.size > 0:
            init_str = str(day_ds.time.values[0])[:10]
        elif isinstance(reference_dt, (datetime, date)):
            init_str = reference_dt.strftime("%Y-%m-%d")
        else:
            init_str = str(reference_dt)[:10] if reference_dt else datetime.now().strftime("%Y-%m-%d")
    else:
        zarr_path = get_master_zarr_path(var_name)
        if not zarr_path.exists():
            return None
        ds_full = xr.open_zarr(zarr_path, consolidated=False)
        if ds_full.time.size == 0:
            return None
        if reference_dt is not None:
            if isinstance(reference_dt, (datetime, date)):
                d_str = reference_dt.strftime("%Y-%m-%d")
            else:
                s_clean = str(reference_dt).strip().replace("-", "")[:8]
                d_str = f"{s_clean[:4]}-{s_clean[4:6]}-{s_clean[6:8]}"
            chk_t = np.datetime64(d_str)
            if chk_t in ds_full.time.values:
                ds_slice = ds_full.sel(time=chk_t).load()
                init_str = d_str
            else:
                ds_slice = ds_full.isel(time=-1).load()
                init_str = str(ds_full.time.values[-1])[:10]
        else:
            ds_slice = ds_full.isel(time=-1).load()
            init_str = str(ds_full.time.values[-1])[:10]

    init_dt = datetime.strptime(init_str, "%Y-%m-%d").date()
    steps_vals = [int(s) for s in ds_slice["step"].values]
    valid_dates = [str(init_dt + timedelta(days=s)) for s in steps_vals]

    is_precip = csv_file.parent.name.lower() == "precip"
    prob_cols_order = [
        "prob_0_1",
        "prob_1_2.5",
        "prob_2.5_10",
        "prob_10_20",
        "prob_20_50",
        "prob_50_100",
        "prob_100",
    ]

    csv_rows = []
    models_avail = [str(m) for m in ds_slice["model"].values]
    for row in df_lokasi.iter_rows(named=True):
        loc_name = row["Lokasi"]
        lon_t = float(row["Lon"])
        lat_t = float(row["Lat"])
        for gcm_name in models_avail:
            pt_ds = ds_slice.sel(model=gcm_name).sel(lon=lon_t, lat=lat_t, method="nearest")
            grid_lat = float(pt_ds["lat"].values)
            grid_lon = float(pt_ds["lon"].values)
            n_steps = len(steps_vals)

            row_dict = {
                "Lokasi": [loc_name] * n_steps,
                "GCM": [gcm_name] * n_steps,
                "Target_Lon": [lon_t] * n_steps,
                "Target_Lat": [lat_t] * n_steps,
                "Step": steps_vals,
                "Valid_Date": valid_dates,
                "Grid_Lat": [grid_lat] * n_steps,
                "Grid_Lon": [grid_lon] * n_steps,
                "Mean": np.asarray(pt_ds["mean"].values, dtype=np.float32),
                "Std": np.asarray(pt_ds["std"].values, dtype=np.float32),
                "Min": np.asarray(pt_ds["min"].values, dtype=np.float32),
                "Max": np.asarray(pt_ds["max"].values, dtype=np.float32),
                "Median": np.asarray(pt_ds["median"].values, dtype=np.float32),
            }
            if is_precip:
                if "prob" in pt_ds.data_vars and "threshold" in pt_ds.coords:
                    thresh_vals = [str(t) for t in pt_ds["threshold"].values]
                    for t_idx, t_label in enumerate(thresh_vals):
                        col_name = f"prob_{t_label.replace('-', '_').replace('>=', '')}"
                        row_dict[col_name] = np.asarray(pt_ds["prob"].isel(threshold=t_idx).values, dtype=np.float32)
                else:
                    for p_col in prob_cols_order:
                        if p_col in pt_ds.data_vars:
                            row_dict[p_col] = np.asarray(pt_ds[p_col].values, dtype=np.float32)

            csv_rows.append(pl.DataFrame(row_dict))

    if csv_rows:
        df_all_pts = pl.concat(csv_rows)
        csv_file.parent.mkdir(parents=True, exist_ok=True)
        df_all_pts.write_csv(csv_file)
        logging.info(f"[CSV] Auto-replaced CSV stasiun: {csv_file}")
        try:
            from period_aggregation import export_variable_period_csvs
            export_variable_period_csvs(
                var_name=csv_file.parent.name,
                daily_csv=csv_file,
                init_date=init_str,
            )
        except Exception as e:
            logging.warning(f"[CSV-PERIOD] Gagal agregasi mingguan/dasarian untuk {csv_file.parent.name}: {e}")
        return csv_file
    return None


def save_downscale_to_zarr(
    array: np.ndarray,
    gcm_model_name: str,
    primary_var: str,
    daytime: Union[str, date, datetime],
    save_dir: Union[str, Path]
) -> Path:
    """Menyimpan hasil inferensi downscale ensemble (member x step x lat x lon) ke Zarr sementara."""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    zarr_out = save_path / f"{gcm_model_name}.zarr"
    
    N, S, n_lat, n_lon = array.shape
    lats = np.linspace(LAT_MIN, LAT_MAX, n_lat)
    lons = np.linspace(LON_MIN, LON_MAX, n_lon)
    members = np.arange(N, dtype=np.int32)
    steps = np.arange(1, S + 1, dtype=np.int32)
    
    if isinstance(daytime, str):
        try:
            start_date = datetime.strptime(daytime.strip()[:8], "%Y%m%d").date()
        except Exception:
            start_date = pd.to_datetime(daytime).date()
    elif isinstance(daytime, datetime):
        start_date = daytime.date()
    else:
        start_date = daytime
        
    valid_dates = np.array([str(start_date + timedelta(days=int(i))) for i in range(1, S + 1)], dtype="<U10")
    
    da = xr.DataArray(
        data=array.astype(np.float32),
        dims=("member", "step", "lat", "lon"),
        coords={
            "member": members,
            "step": steps,
            "lat": lats,
            "lon": lons,
            "valid_date": ("step", valid_dates)
        },
        name=primary_var
    )
    ds = _sanitize_zarr_dtypes(da.to_dataset())
    ds.attrs["description"] = f"Operational HRES Downscaled {gcm_model_name} {primary_var}"
    ds.attrs["init_date"] = str(start_date)
    ds.attrs["gcm"] = gcm_model_name
    
    SHARED_DOWNSCALE_DS_CACHE[str(zarr_out)] = ds.copy(deep=True)
    
    if zarr_out.exists():
        shutil.rmtree(zarr_out)
    encoding = {primary_var: {"chunks": (N, S, n_lat, n_lon)}}
    ds.to_zarr(zarr_out, mode="w", zarr_format=2, consolidated=True, encoding=encoding)
    return zarr_out


def _derive_compiled_zarr_path(master_zarr_path: Path) -> Path:
    """Menurunkan path <var>_master_compiled.zarr dari path <var>_operational.zarr."""
    if master_zarr_path.name.endswith("_operational.zarr"):
        compiled_name = master_zarr_path.name.replace("_operational.zarr", "_master_compiled.zarr")
    else:
        compiled_name = f"{master_zarr_path.stem}_compiled.zarr"
    return master_zarr_path.parent / compiled_name


def append_to_compiled_zarr(
    day_ds: xr.Dataset,
    compiled_zarr_path: Union[str, Path]
) -> Path:
    """Menambahkan atau memperbarui slice harian ke Master Zarr kompilasi multi-hari
    (<var>_master_compiled.zarr) secara idempoten dan aman terhadap korupsi metadata.
    """
    store = Path(compiled_zarr_path)
    store.parent.mkdir(parents=True, exist_ok=True)

    day_ds = _sanitize_zarr_dtypes(day_ds)
    if "time" in day_ds.dims and day_ds.sizes["time"] > 1:
        day_ds = day_ds.isel(time=[-1])
    target_time = day_ds.time.values[0]
    day_ds = day_ds.chunk({"time": 1, "model": -1, "step": -1, "lat": -1, "lon": -1})

    def _atomic_write(ds_obj: xr.Dataset) -> None:
        tmp_store = store.parent / f".{store.name}.tmp"
        if tmp_store.exists():
            shutil.rmtree(tmp_store, ignore_errors=True)
        ds_obj.to_zarr(tmp_store, mode="w", zarr_format=2, consolidated=True)
        if store.exists():
            shutil.rmtree(store, ignore_errors=True)
        shutil.move(str(tmp_store), str(store))

    if not store.exists():
        _atomic_write(day_ds)
        logging.info(f"[Zarr] Master compiled store baru dibuat: {store} (init: {str(target_time)[:10]})")
        return store

    try:
        existing = xr.open_zarr(store, consolidated=False)
        existing_times = existing.time.values if "time" in existing.coords else np.array([])
        has_mean = "mean" in existing.data_vars
    except Exception:
        _atomic_write(day_ds)
        logging.warning(f"[Zarr] Master compiled store korup, dibuat ulang: {store} (init: {str(target_time)[:10]})")
        return store

    if len(existing_times) == 0 or not has_mean:
        existing.close()
        _atomic_write(day_ds)
        return store

    if target_time in existing_times or target_time < existing_times.max():
        action_label = "Pembaruan slice" if target_time in existing_times else "Penyisipan kronologis"
        logging.info(f"[Zarr] {action_label} {str(target_time)[:10]} pada {store.name}...")
        existing.close()
        full_ds = xr.open_zarr(store, consolidated=False).load()
        full_ds = _sanitize_zarr_dtypes(full_ds)
        if target_time in full_ds.time.values:
            full_ds = full_ds.drop_sel(time=[target_time])
        if len(full_ds.time) > 0:
            combined = xr.concat([full_ds, day_ds], dim="time").sortby("time")
        else:
            combined = day_ds
        combined = _sanitize_zarr_dtypes(combined)
        combined = combined.chunk({"time": 1, "model": -1, "step": -1, "lat": -1, "lon": -1})
        _atomic_write(combined)
        logging.info(f"[Zarr] {action_label} selesai pada {store.name} (total siklus: {combined.sizes['time']})")
    else:
        existing.close()
        day_ds.to_zarr(store, mode="a", append_dim="time", zarr_format=2, consolidated=True)
        logging.info(f"[Zarr] Berhasil append tanggal {str(target_time)[:10]} ke {store.name}")

    return store


def append_or_update_operational_zarr(
    day_ds: xr.Dataset,
    master_zarr_path: Union[str, Path],
    also_update_compiled: bool = True
) -> Path:
    """Menyimpan produk operasional HRES ke DUA Master Zarr terpusat di Output/Weather_S2S/<Var>/:
    1. <var>_operational.zarr      -> overwrite atomik 1 siklus inisialisasi terbaru
    2. <var>_master_compiled.zarr  -> kompilasi akumulasi multi-hari (append along 'time')
    """
    store = Path(master_zarr_path)
    store.parent.mkdir(parents=True, exist_ok=True)

    day_ds = _sanitize_zarr_dtypes(day_ds)
    if "time" in day_ds.dims and day_ds.sizes["time"] > 1:
        day_ds = day_ds.isel(time=[-1])
    target_time = day_ds.time.values[0]
    day_ds = day_ds.chunk({"time": 1, "model": -1, "step": -1, "lat": -1, "lon": -1})

    tmp_store = store.parent / f".{store.name}.tmp"
    if tmp_store.exists():
        shutil.rmtree(tmp_store, ignore_errors=True)

    day_ds.to_zarr(tmp_store, mode="w", zarr_format=2, consolidated=True)
    if store.exists():
        shutil.rmtree(store, ignore_errors=True)
    shutil.move(str(tmp_store), str(store))
    logging.info(f"[Zarr] Master store terbaru diperbarui (overwrite, 1 siklus): {store} (init: {str(target_time)[:10]})")

    if also_update_compiled:
        compiled_store = _derive_compiled_zarr_path(store)
        append_to_compiled_zarr(day_ds, compiled_store)

    return store


def process_operational_product(
    loaded_datasets: Dict[str, xr.Dataset],
    var_name: str,
    reference_dt: datetime,
    is_precip: bool = False,
    thresholds: Optional[List[float]] = None,
    master_zarr_path: Optional[Union[str, Path]] = None,
    local_extraction_csv: Optional[Union[str, Path]] = None,
    csv_output_dir: Optional[Union[str, Path]] = None
) -> Tuple[xr.Dataset, Path]:
    """Menghitung statistik ensemble (Opsi B: mean, std, min, max, median)
    dan menyimpannya ke master Zarr store serta ekstraksi CSV stasiun.
    """
    target_zarr = Path(master_zarr_path or get_master_zarr_path(var_name))
    
    # 1. Pastikan multi-model ensemble 'ALL' tersedia
    if "ALL" not in loaded_datasets and len(loaded_datasets) > 0:
        member_offset = 0
        ensemble_list = []
        for gcm, ds_item in loaded_datasets.items():
            ds_copy = ds_item.copy()
            n_mem = ds_copy.sizes.get("member", ds_copy["member"].size)
            ds_copy.coords["member"] = np.arange(member_offset, member_offset + n_mem, dtype=np.int32)
            member_offset += n_mem
            ensemble_list.append(ds_copy)
        if len(ensemble_list) == 1:
            loaded_datasets["ALL"] = ensemble_list[0].copy()
        else:
            loaded_datasets["ALL"] = xr.concat(ensemble_list, dim="member")
            
    # 2. Hitung statistik ensemble untuk setiap model
    model_stats = {}
    csv_rows = []
    df_lokasi = None
    if local_extraction_csv and Path(local_extraction_csv).exists():
        df_lokasi = pl.read_csv(local_extraction_csv)
        
    for gcm_name, ds in loaded_datasets.items():
        v_key = next((v for v in [var_name, "t2m", "precip", "mx2t", "mn2t", "d2m", "srds", "wind"] if v in ds.data_vars), list(ds.data_vars.keys())[0])
        target_data = ds[v_key].load()
        if "valid_date" in target_data.coords:
            target_data = target_data.drop_vars("valid_date")
        n_members = target_data.member.size
        
        # Opsi B: Statistik ensemble utama
        mean_da = target_data.mean(dim="member").astype(np.float32)
        std_da = target_data.std(dim="member").astype(np.float32)
        min_da = target_data.min(dim="member").astype(np.float32)
        max_da = target_data.max(dim="member").astype(np.float32)
        median_da = target_data.median(dim="member").astype(np.float32)
        
        ds_dict = {
            "mean": mean_da,
            "std": std_da,
            "min": min_da,
            "max": max_da,
            "median": median_da,
        }
        
        # Tambahan probabilitas BMKG hanya untuk presipitasi
        if is_precip and thresholds:
            for i in range(len(thresholds)):
                lower = thresholds[i]
                if i < len(thresholds) - 1:
                    upper = thresholds[i + 1]
                    name = f"prob_{lower}_{upper}"
                    ds_dict[name] = (((target_data >= lower) & (target_data < upper)).sum(dim="member") / n_members).astype(np.float32)
                else:
                    name = f"prob_{lower}"
                    ds_dict[name] = ((target_data >= lower).sum(dim="member") / n_members).astype(np.float32)
                    
        model_ds = xr.Dataset(ds_dict)
        model_stats[gcm_name] = model_ds
        
        # Ekstraksi titik stasiun
        if df_lokasi is not None:
            for row in df_lokasi.iter_rows(named=True):
                loc_name = row["Lokasi"]
                lon_t = row["Lon"]
                lat_t = row["Lat"]
                
                pt_ds = model_ds.sel(lon=lon_t, lat=lat_t, method="nearest")
                steps_vals = pt_ds["step"].values
                n_steps = len(steps_vals)
                
                row_dict = {
                    "Lokasi": [loc_name] * n_steps,
                    "GCM": [gcm_name] * n_steps,
                    "Step": steps_vals,
                    "Mean": pt_ds["mean"].values,
                    "Std": pt_ds["std"].values,
                    "Min": pt_ds["min"].values,
                    "Max": pt_ds["max"].values,
                    "Median": pt_ds["median"].values,
                }
                if is_precip and thresholds:
                    for v in model_ds.data_vars:
                        if v.startswith("prob_"):
                            row_dict[v] = pt_ds[v].values
                            
                csv_rows.append(pl.DataFrame(row_dict))
                
    # 3. Gabungkan seluruh model ke dalam satu dataset dengan koordinat Unicode tetap (<U10)
    models_order = [m for m in ["ECMWF", "KMA", "JMA", "ALL"] if m in model_stats]
    model_coord = xr.DataArray(np.array(models_order, dtype="<U10"), dims=["model"], name="model")
    combined_models_ds = xr.concat(
        [model_stats[m] for m in models_order],
        dim=model_coord
    )
    
    # Tambahkan dimensi 'time' (waktu inisialisasi)
    time_coord = np.array([reference_dt.strftime("%Y-%m-%d")], dtype="datetime64[ns]")
    day_ds = combined_models_ds.expand_dims(time=time_coord)
    
    # Hitung valid_time (inisialisasi + step hari)
    valid_dates_matrix = np.array([
        [(reference_dt + timedelta(days=int(s))).strftime("%Y-%m-%d") for s in day_ds["step"].values]
    ], dtype="datetime64[ns]")
    
    day_ds.coords["valid_time"] = (("time", "step"), valid_dates_matrix)
    day_ds.attrs["variable"] = var_name
    day_ds.attrs["description"] = f"Operational S2S HRES Ensemble Product for {var_name}"
    day_ds.attrs["domain"] = "Pekalongan 1km (50x50)"
    
    # 4. Simpan / Append ke Master Zarr Store
    append_or_update_operational_zarr(day_ds, target_zarr)
    
    # 5. Simpan CSV ekstraksi stasiun (flat, nama tetap, auto-replace)
    export_station_csv_from_zarr(
        var_name=target_zarr.parent.name,
        reference_dt=reference_dt,
        local_extraction_csv=local_extraction_csv,
        day_ds=day_ds
    )
        
    return day_ds, target_zarr
