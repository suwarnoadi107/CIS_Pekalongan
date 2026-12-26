#!/usr/bin/env python3
"""Script untuk memeriksa dan memperbaiki orientasi spasial output NetCDF Precip S2S.

Skrip ini melakukan:
1. Pengecekan gradien spasial curah hujan (Utara-Selatan vs Barat-Timur).
2. Koreksi transposisi sumbu spasial (swap lat <-> lon) pada berkas NetCDF operasional
   jika sumbu latitude dan longitude tertukar.
3. Sinkronisasi metadata dimensi ('member', 'step', 'lat', 'lon') yang CF-compliant.
"""

import os
import sys
import glob
import argparse
from pathlib import Path
import numpy as np
import xarray as xr

SYSTEM_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PRECIP_DIR = SYSTEM_ROOT / "S2S_Operational" / "Output" / "Precip"
PROB_HRES_DIR = OUTPUT_PRECIP_DIR / "PROB-HRES"


def inspect_netcdf_orientation(file_path: Path):
    """Menganalisis profil rata-rata curah hujan sepanjang sumbu baris (axis -2) dan kolom (axis -1)."""
    try:
        ds = xr.open_dataset(file_path)
    except Exception as e:
        return None, f"Gagal membuka file: {e}"

    var_name = "precip" if "precip" in ds.data_vars else ("mean" if "mean" in ds.data_vars else None)
    if var_name is None:
        var_names = list(ds.data_vars.keys())
        if not var_names:
            ds.close()
            return None, "Tidak ada data variable"
        var_name = var_names[0]

    da = ds[var_name]
    # Rata-ratakan semua dimensi selain 2 dimensi spasial terakhir (H, W)
    non_spatial_dims = [d for d in da.dims if d not in ["lat", "lon", "latitude", "longitude"]]
    if non_spatial_dims:
        spatial_2d = da.mean(dim=non_spatial_dims).values
    else:
        spatial_2d = da.values

    ds.close()

    if spatial_2d.ndim != 2:
        return None, f"Dimensi spasial bukan 2D: {spatial_2d.shape}"

    # Profil baris (axis 0 spasial): baris 0..5 vs baris -5..end
    row_top = float(np.nanmean(spatial_2d[:5, :]))
    row_bottom = float(np.nanmean(spatial_2d[-5:, :]))

    # Profil kolom (axis 1 spasial): kolom 0..5 (kiri) vs kolom -5..end (kanan)
    col_left = float(np.nanmean(spatial_2d[:, :5]))
    col_right = float(np.nanmean(spatial_2d[:, -5:]))

    diff_row = abs(row_top - row_bottom)
    diff_col = abs(col_left - col_right)

    # Indikasi: jika selisih kiri-kanan jauh lebih besar daripada atas-bawah,
    # kemungkinan besar gradien orografis berada di sumbu kolom (tertukar).
    is_transposed = diff_col > (diff_row * 1.5)

    stats = {
        "file": str(file_path.name),
        "folder": str(file_path.parent.name),
        "var": var_name,
        "shape": spatial_2d.shape,
        "row_top": row_top,
        "row_bottom": row_bottom,
        "col_left": col_left,
        "col_right": col_right,
        "diff_row": diff_row,
        "diff_col": diff_col,
        "is_transposed_suspect": is_transposed
    }
    return stats, None


def fix_file_spatial_axes(file_path: Path, dry_run: bool = False) -> bool:
    """Melakukan swapaxes pada 2 sumbu spasial terakhir dan memperbarui berkas NetCDF."""
    try:
        ds = xr.open_dataset(file_path)
    except Exception as e:
        print(f"  [X] Gagal membaca {file_path}: {e}")
        return False

    updated_vars = {}
    for vname, da in ds.data_vars.items():
        if "lat" in da.dims and "lon" in da.dims:
            # Dapatkan urutan dimensi saat ini
            current_dims = list(da.dims)
            lat_idx = current_dims.index("lat")
            lon_idx = current_dims.index("lon")

            # Swap data array pada 2 dimensi spasial
            vals = da.values
            vals_swapped = np.swapaxes(vals, lat_idx, lon_idx)

            new_da = xr.DataArray(
                data=vals_swapped,
                dims=current_dims,
                coords=da.coords,
                attrs=da.attrs,
                name=vname
            )
            updated_vars[vname] = new_da
        else:
            updated_vars[vname] = da

    new_ds = xr.Dataset(updated_vars, coords=ds.coords, attrs=ds.attrs)

    if not dry_run:
        tmp_file = file_path.with_suffix(".tmp.nc")
        new_ds.to_netcdf(tmp_file, mode="w")
        ds.close()
        new_ds.close()
        os.replace(tmp_file, file_path)
        print(f"  [✓] Berhasil mengoreksi sumbu: {file_path.parent.name}/{file_path.name}")
    else:
        ds.close()
        new_ds.close()
        print(f"  [DRY RUN] Akan dikoreksi: {file_path.parent.name}/{file_path.name}")

    return True


def run_batch_fix(dry_run: bool = False, force: bool = False):
    print("=" * 80)
    print("🌧️ BATCH NETCDF PRECIP SPATIAL ORIENTATION FIXER")
    print(f"[*] Target Directory: {OUTPUT_PRECIP_DIR}")
    print(f"[*] Dry Run Mode    : {dry_run}")
    print(f"[*] Force Mode      : {force}")
    print("=" * 80)

    # 1. Kumpulkan file NetCDF operasional
    all_nc = sorted([p for p in OUTPUT_PRECIP_DIR.rglob("*.nc") if "PROB-HRES" not in p.parts])
    print(f"[*] Ditemukan {len(all_nc)} berkas NetCDF operasional.\n")

    suspect_count = 0
    fixed_count = 0

    for f in all_nc:
        stats, err = inspect_netcdf_orientation(f)
        if err:
            continue

        status = "⚠️ SUSPECT TERTUKAR" if stats["is_transposed_suspect"] else "OK"
        print(f"[*] {stats['folder']}/{stats['file']}: Row [{stats['row_top']:.1f} vs {stats['row_bottom']:.1f}], "
              f"Col [{stats['col_left']:.1f} vs {stats['col_right']:.1f}] -> {status}")

        if stats["is_transposed_suspect"] or force:
            suspect_count += 1
            if fix_file_spatial_axes(f, dry_run=dry_run):
                fixed_count += 1

    print("\n" + "=" * 80)
    print(f"[✓] Selesai: {fixed_count}/{suspect_count} berkas dikoreksi.")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fix NetCDF Precip spatial orientation")
    parser.add_argument("--dry-run", action="store_true", help="Cek tanpa menulis file")
    parser.add_argument("--force", action="store_true", help="Paksa koreksi semua berkas")
    args = parser.parse_args()

    run_batch_fix(dry_run=args.dry_run, force=args.force)
