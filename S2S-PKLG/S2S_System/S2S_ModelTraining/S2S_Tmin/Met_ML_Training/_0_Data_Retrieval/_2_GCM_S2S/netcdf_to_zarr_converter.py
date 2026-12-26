"""
Utility Script: Convert Processed NetCDF GCM files to Optimized Zarr Archives

Mengonversi berkas NetCDF GCM (.nc) di folder PROCESSED ke format Cloud-Native Zarr (.zarr)
dengan chunking optimal dan kompresi Zstandard (ZSTD) untuk akselerasi I/O dan hemat RAM.
"""

import os
import sys
import time
import shutil
from pathlib import Path
import xarray as xr
import numpy as np

PROCESSED_DIR = Path(__file__).resolve().parent.parent.parent / '_DATASET_NEW' / '_DATA_GCM_S2S' / 'PROCESSED'


def get_dir_size_mb(path: Path) -> float:
    total = 0
    for root, dirs, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            total += os.path.getsize(fp)
    return total / (1024 * 1024)


import argparse


def convert_nc_to_zarr(nc_file: Path, overwrite: bool = True, delete_nc: bool = True) -> dict:
    zarr_dir = nc_file.with_suffix('.zarr')
    sz_nc_mb = nc_file.stat().st_size / (1024 * 1024) if nc_file.exists() else 0.0

    if zarr_dir.exists():
        if overwrite:
            # Hapus zarr lama untuk diperbarui secara utuh dengan dataset kumulatif terbaru
            shutil.rmtree(zarr_dir)
        else:
            try:
                with xr.open_zarr(zarr_dir, consolidated=True) as ds_test:
                    print(f"[✓] Zarr sudah ada dan valid: {zarr_dir.name}")
                if delete_nc and nc_file.exists():
                    os.remove(nc_file)
                    print(f"    [✓] Menghapus NetCDF asli: {nc_file.name} (Hemat {sz_nc_mb:.2f} MB)")
                sz_zarr_mb = get_dir_size_mb(zarr_dir)
                return {
                    'file': nc_file.name,
                    'nc_mb': sz_nc_mb,
                    'zarr_mb': sz_zarr_mb,
                    'saved_pct': (1.0 - (sz_zarr_mb / sz_nc_mb)) * 100.0 if sz_nc_mb > 0 else 0.0,
                    'time_s': 0.0,
                }
            except Exception:
                print(f"[!] Zarr lama rusak, mengonversi ulang: {zarr_dir.name}")
                shutil.rmtree(zarr_dir)

    print(f"[*] Mengonversi: {nc_file.name} ({sz_nc_mb:.2f} MB)...")
    t0 = time.time()
    with xr.open_dataset(nc_file) as ds:
        chunks = {}
        for dim, size in ds.sizes.items():
            if dim in ['time', 'forecast_time']:
                chunks[dim] = min(1, size)
            elif dim in ['lead_time', 'step']:
                chunks[dim] = min(10, size)
            elif dim in ['latitude', 'lat']:
                chunks[dim] = min(50, size)
            elif dim in ['longitude', 'lon']:
                chunks[dim] = min(50, size)
            elif dim in ['number', 'member']:
                chunks[dim] = min(10, size)
            else:
                chunks[dim] = size

        ds_chunked = ds.chunk(chunks)
        ds_chunked.to_zarr(zarr_dir, mode='w', consolidated=True)

    t_convert = time.time() - t0
    sz_zarr_mb = get_dir_size_mb(zarr_dir)
    saved_pct = (1.0 - (sz_zarr_mb / sz_nc_mb)) * 100.0 if sz_nc_mb > 0 else 0.0

    # Verifikasi integritas: buka kembali dengan xr.open_zarr
    with xr.open_zarr(zarr_dir, consolidated=True) as ds_zarr:
        with xr.open_dataset(nc_file) as ds_orig:
            assert list(ds_orig.data_vars.keys()) == list(ds_zarr.data_vars.keys()), 'Data vars mismatch!'
            for v in ds_orig.data_vars:
                assert ds_orig[v].shape == ds_zarr[v].shape, f'Shape mismatch on {v}!'

    print(f"  [✓] Sukses diverifikasi dalam {t_convert:.2f}s -> {zarr_dir.name}")
    print(f"      NetCDF: {sz_nc_mb:8.2f} MB | Zarr: {sz_zarr_mb:8.2f} MB | Hemat: {saved_pct:5.1f}%")

    if delete_nc and nc_file.exists():
        os.remove(nc_file)
        print(f"      [🗑️] Dihapus NetCDF asli: {nc_file.name} (Hemat {sz_nc_mb:.2f} MB)")

    return {
        'file': nc_file.name,
        'nc_mb': sz_nc_mb,
        'zarr_mb': sz_zarr_mb,
        'saved_pct': saved_pct,
        'time_s': t_convert,
    }


def main(args_list=None):
    parser = argparse.ArgumentParser(description="Convert Processed NetCDFs to Zarr and purge .nc")
    parser.add_argument("--keep-nc", action="store_true", help="Jangan hapus berkas .nc setelah konversi")
    parser.add_argument("--overwrite", action="store_true", help="Paksa konversi ulang Zarr yang sudah ada")
    if args_list is not None:
        args = parser.parse_args(args_list)
    elif len(sys.argv) > 0 and "netcdf_to_zarr_converter" in sys.argv[0]:
        args = parser.parse_args()
    else:
        args, _ = parser.parse_known_args([])

    delete_nc = not args.keep_nc

    if not PROCESSED_DIR.exists():
        print(f"[!] Direktori PROCESSED tidak ditemukan di: {PROCESSED_DIR}")
        return

    nc_files = sorted(list(PROCESSED_DIR.glob("*.nc")))
    print("=" * 80)
    print("🌐 CONVERTING ALL PROCESSED NETCDF GCM TO CLOUD-NATIVE ZARR")
    print(f"[*] Target Directory : {PROCESSED_DIR}")
    print(f"[*] Total NC Files   : {len(nc_files)}")
    print(f"[*] Delete NC Policy : {'YA (Purely Zarr)' if delete_nc else 'TIDAK (Keep NC)'}")
    print("=" * 80)

    results = []
    for nc in nc_files:
        try:
            res = convert_nc_to_zarr(nc, overwrite=args.overwrite, delete_nc=delete_nc)
            if res:
                results.append(res)
        except Exception as e:
            print(f"  [!] Gagal mengonversi {nc.name}: {e}")

    total_nc = sum(r['nc_mb'] for r in results)
    total_zarr = sum(r['zarr_mb'] for r in results)
    total_saved = total_nc - total_zarr
    total_saved_pct = (total_saved / total_nc) * 100.0 if total_nc > 0 else 0.0

    print("\n" + "=" * 80)
    print("🎉 SELURUH KONVERSI NETCDF KE ZARR SELESAI!")
    print(f"[*] Total NetCDF (.nc) Dihapus : {total_nc:,.2f} MB ({total_nc/1024:.2f} GB)")
    print(f"[*] Total Zarr (.zarr) Baru    : {total_zarr:,.2f} MB ({total_zarr/1024:.2f} GB)")
    print(f"[*] Total Kapasitas Direklaim  : {total_saved:,.2f} MB ({total_saved/1024:.2f} GB) [{total_saved_pct:.1f}%]")
    print("=" * 80)


if __name__ == '__main__':
    main()
