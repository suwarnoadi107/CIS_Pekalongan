"""
Master Pipeline: Precipitation High-Resolution Gridded Data Blending (HRES).
-----------------------------------------------------------------------------
Pipeline ini mengotomatiskan seluruh alur kerja interpolasi galat dan blending curah hujan:
1. Stage 1: Interpolasi spasial galat/error (error_precip_mm) menggunakan IDW Orde 1 (skema interpolasi terbaik).
2. Stage 2: Blending curah hujan: blend_precip_mm = max(precip_corrected_mm + error_precip_mm, 0.0).
3. Stage 3: Menyimpan dataset final ke '_DATASET_NEW/_PKLG_DATA/blend.parquet'.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional, Union, Tuple, List, Dict

# Path resolution
CURRENT_DIR = Path(__file__).resolve().parent
MET_ML_DIR = CURRENT_DIR.parent
ROOT_DIR = MET_ML_DIR.parent

for p in [str(CURRENT_DIR), str(MET_ML_DIR), str(ROOT_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

DATASET_NEW_DIR = MET_ML_DIR / "_DATASET_NEW"
ML_DATA_DIR = DATASET_NEW_DIR / "_ML_DATA"
PKLG_DATA_DIR = DATASET_NEW_DIR / "_PKLG_DATA"

try:
    from ._1_Error_Interpolation.idw_error_interpolator import IDWErrorInterpolator
    from ._2_HRES_Data.hres_data_blender import HRESDataBlender
except (ImportError, ValueError):
    from _1_Error_Interpolation.idw_error_interpolator import IDWErrorInterpolator
    from _2_HRES_Data.hres_data_blender import HRESDataBlender


def run_hres_pipeline(
    obs_file: Optional[str] = None,
    grid_file: Optional[str] = None,
    error_interp_file: Optional[str] = None,
    blend_output_file: Optional[str] = None,
    power: Optional[float] = None,
    skip_analysis: bool = False,
    skip_nc: bool = False,
    analysis_points: int = 10,
    seed: int = 42,
    run_selection: bool = False
):
    """Menjalankan pipeline interpolasi galat dan Blending HRES presipitasi.
    
    Metode operasional: Otomatis memilih metode terbaik dari benchmark (best_interpolation_config.json).
    Jika run_selection = True, menjalankan benchmark 10 skema interpolasi spasial sebelum blending.
    """
    obs_path = obs_file or (ML_DATA_DIR / "pekal_result_raw.parquet")
    grid_path = grid_file or (PKLG_DATA_DIR / "pklg_ch_corrected.parquet")
    error_interp_path = error_interp_file or (CURRENT_DIR / "_1_Error_Interpolation" / "error_interpolated.parquet")
    blend_path = blend_output_file or (PKLG_DATA_DIR / "blend.parquet")

    print("\n" + "=" * 80)
    print("🚀 MEMULAI PIPELINE INTERPOLASI ERROR & BLENDING CURAH HUJAN HRES")
    print("=" * 80)

    # 0. Tahap Opsional: Seleksi Metode Interpolasi (Benchmark 10 Skema)
    if run_selection:
        print("\n--- [SELEKSI METODE INTERPOLASI] BENCHMARK 10 METODE INTERPOLASI SPASIAL ---")
        try:
            try:
                from ._1_Error_Interpolation.benchmark_interpolation_schemes import run_benchmark_precip
            except (ImportError, ValueError):
                from _1_Error_Interpolation.benchmark_interpolation_schemes import run_benchmark_precip
            run_benchmark_precip()
        except Exception as e_bench:
            print(f"[*] Peringatan: Gagal menjalankan benchmark otomatis: {e_bench}")

    # Menampilkan dan memuat informasi konfigurasi metode terbaik
    cfg_file = CURRENT_DIR / "_1_Error_Interpolation" / "best_interpolation_config.json"
    active_method_name = "IDW Orde 1"
    resolved_power = 1.0
    if cfg_file.exists():
        try:
            import json
            with open(cfg_file) as f:
                cfg = json.load(f)
            active_method_name = cfg.get("active_production_method", cfg.get("best_method", "IDW Orde 1"))
            resolved_power = float(cfg.get("active_power", 1.0))
            print(f"[*] Best Interpolation Benchmark Record: {cfg.get('best_method', 'N/A')} (RMSE: {cfg.get('benchmark_top_rmse_mm', cfg.get('best_rmse_mm', 'N/A'))} mm)")
        except Exception:
            pass

    if power is not None:
        resolved_power = float(power)
        active_method_name = f"IDW Orde {int(resolved_power) if resolved_power.is_integer() else resolved_power}"

    print(f"[*] Metode Operasional Terpilih         : {active_method_name} (power = {resolved_power})")

    # 1. Stage 1: Spatial Error Interpolation (Best Interpolation Scheme)
    print(f"\n--- [TAHAP 1/2] INTERPOLASI SPASIAL GALAT ({active_method_name.upper()}) ---")
    interpolator = IDWErrorInterpolator(
        obs_result_path=obs_path,
        grid_target_path=grid_path,
        output_path=error_interp_path,
        power=resolved_power
    )
    df_err = interpolator.run_interpolation()

    # 2. Stage 2: HRES Data Blending & Comparative Analysis
    print("\n--- [TAHAP 2/2] PERHITUNGAN BLENDING CURAH HUJAN HRES, ANALISIS, & NETCDF ---")
    blender = HRESDataBlender(
        ch_corrected_path=grid_path,
        error_interp_path=error_interp_path,
        output_blend_path=blend_path
    )
    df_blend = blender.blend(
        run_analysis=not skip_analysis,
        backup_and_convert_nc=not skip_nc,
        num_points=analysis_points,
        seed=seed
    )

    print("\n" + "=" * 80)
    print("✨ SELURUH TAHAPAN INTERPOLASI, BLENDING, ANALISIS, & NETCDF HRES TELAH SELESAI!")
    print(f"[*] Berkas Blending Akhir : {blend_path}")
    print(f"[*] Total Baris Data     : {len(df_blend):,}")
    print("=" * 80)
    return df_blend


def main():
    parser = argparse.ArgumentParser(description="Master HRES Precipitation Blending Pipeline")
    parser.add_argument("--obs-file", type=str, default=None, help="Path to pekal_result_raw.parquet")
    parser.add_argument("--grid-file", type=str, default=None, help="Path to pklg_ch_corrected.parquet")
    parser.add_argument("--error-file", type=str, default=None, help="Path to error_interpolated.parquet")
    parser.add_argument("--output-blend", type=str, default=None, help="Path to blend.parquet")
    parser.add_argument("--power", type=float, default=None, help="IDW power exponent (default: None, automatically resolves to best benchmark method)")
    parser.add_argument("--run-selection", action="store_true", help="Jalankan seleksi benchmark 10 metode sebelum interpolasi")
    parser.add_argument("--skip-analysis", action="store_true", help="Lewati pembuatan plot analisis time series & scatter")
    parser.add_argument("--skip-nc", action="store_true", help="Lewati pencadangan dan konversi ke pekalongan_1km.nc")
    parser.add_argument("--analysis-points", type=int, default=10, help="Jumlah titik sampel acak (default: 10)")
    parser.add_argument("--seed", type=int, default=42, help="Seed random untuk analisis (default: 42)")

    args = parser.parse_args()

    run_hres_pipeline(
        obs_file=args.obs_file,
        grid_file=args.grid_file,
        error_interp_file=args.error_file,
        blend_output_file=args.output_blend,
        power=args.power,
        skip_analysis=args.skip_analysis,
        skip_nc=args.skip_nc,
        analysis_points=args.analysis_points,
        seed=args.seed,
        run_selection=args.run_selection
    )


if __name__ == "__main__":
    main()
