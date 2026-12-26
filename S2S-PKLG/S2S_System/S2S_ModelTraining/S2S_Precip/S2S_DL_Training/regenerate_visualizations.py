#!/usr/bin/env python3
"""Script untuk menghasilkan kembali (re-generate) visualisasi perbandingan model
(Input LR, Predicted SR, Ground Truth HR) dengan orientasi spasial yang telah dikoreksi.

Koreksi:
- Predicted (SR) dan Ground Truth (HR) di-transpose (.T) sehingga:
  - Baris (Y-axis) memetakan Latitude (Selatan / Pegunungan di sisi bawah).
  - Kolom (X-axis) memetakan Longitude (Barat di sisi kiri, Timur di sisi kanan).
- Nilai curah hujan tinggi kini berada di sisi bawah (Pegunungan Dieng/Petungkriyono) sesuai topografi fisik.
"""

import os
import sys
import argparse
from pathlib import Path
import numpy as np
import polars as pl
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
MODEL_DIR = PROJECT_ROOT / "MODEL"
LOADER_DIR = MODEL_DIR / "DataLoader"
WEIGHTS_DIR = MODEL_DIR / "Model"
MEANSTD_DIR = MODEL_DIR / "MeanStd"
VIZ_DIR = MODEL_DIR / "Visualization"
os.makedirs(VIZ_DIR, exist_ok=True)

sys.path.insert(0, str(CURRENT_DIR))
from srdrn import SRDRN


def regenerate_comparison_plot(
    gcm: str = "ECMWF",
    step: int = 1,
    num_samples: int = 5,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    output_dir: Path = VIZ_DIR
) -> str:
    """Menghasilkan ulang plot visualisasi perbandingan dengan orientasi spasial yang benar."""
    loader_path = LOADER_DIR / f"Loader_{gcm}_{step}.pt"
    model_path = WEIGHTS_DIR / f"srdrn_{gcm}_{step}.pth"
    norm_path = MEANSTD_DIR / f"Precip_{gcm}_{step}.csv"

    if not loader_path.exists():
        raise FileNotFoundError(f"Loader file tidak ditemukan: {loader_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint tidak ditemukan: {model_path}")
    if not norm_path.exists():
        raise FileNotFoundError(f"MeanStd parameter tidak ditemukan: {norm_path}")

    print(f"[*] Memproses Visualisasi {gcm} Step {step}...")
    print(f"    - Loader  : {loader_path.name}")
    print(f"    - Model   : {model_path.name}")
    print(f"    - MeanStd : {norm_path.name}")

    # 1. Muat DataLoader package
    pkg = torch.load(loader_path, map_location="cpu", weights_only=False)
    predictor = pkg["predictor"]      # (N, C, 5, 5)
    predictant = pkg["predictant"]    # (N, 1, 60, 60)
    dem = pkg.get("dem")              # (N, 1, 60, 60)
    val_idx = pkg["val_idx"]
    val_idx_np = val_idx.numpy() if hasattr(val_idx, "numpy") else np.array(val_idx)
    is_terrain = pkg.get("config", {}).get("is_terrain", True)

    # 2. Muat parameter denormalisasi
    df_norm = pl.read_csv(norm_path)
    mu_X = float(df_norm.filter(pl.col("Variable") == "PrecX")["Mean"][0])
    std_X = float(df_norm.filter(pl.col("Variable") == "PrecX")["STD"][0])
    mu_y = float(df_norm.filter(pl.col("Variable") == "PrecY")["Mean"][0])
    std_y = float(df_norm.filter(pl.col("Variable") == "PrecY")["STD"][0])

    # 3. Muat arsitektur model dan weights
    in_channels = predictor.shape[1]
    model = SRDRN(
        in_channels=in_channels,
        out_channels=1,
        step_range=step,
        num_res_blocks=16,
        upscale_factors=(2, 2, 3),
        pixel_shuffle_mode=False,
        use_terrain=is_terrain
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # 4. Ambil sampel validasi
    samples_to_take = min(num_samples, len(val_idx_np))
    sel_idx = val_idx_np[:samples_to_take]

    lr_batch = predictor[sel_idx].to(device)
    hr_batch = predictant[sel_idx]
    dem_batch = dem[sel_idx].to(device) if dem is not None and is_terrain else None

    with torch.no_grad():
        sr_batch = model(lr_batch, dem_batch) if is_terrain and dem_batch is not None else model(lr_batch)

    # 5. Denormalisasi data
    lr_np = lr_batch.cpu().numpy()
    sr_np = sr_batch.cpu().numpy()
    hr_np = hr_batch.cpu().numpy()

    # Denormalisasi variabel presipitasi (channel 0)
    lr_precip = lr_np[:, 0, :, :] * std_X + mu_X
    sr_precip = sr_np[:, 0, :, :] * std_y + mu_y
    hr_precip = hr_np[:, 0, :, :] * std_y + mu_y

    # Ambil nilai member jika ada
    member_vals = [int(lr_np[k, 1, 0, 0]) if lr_np.shape[1] > 1 else 0 for k in range(samples_to_take)]

    # 6. Definisi Bounding Box
    # Domain Pekalongan Resolusi Tinggi (HR)
    min_lon_ta, max_lon_ta = 109.41, 109.90
    min_lat_ta, max_lat_ta = -7.27, -6.78
    extent_hr = [min_lon_ta, max_lon_ta, min_lat_ta, max_lat_ta]

    # Domain GCM Input (LR)
    min_lon_lr, max_lon_lr = 106.5, 112.5
    min_lat_lr, max_lat_lr = -11.0, -3.0
    extent_lr = [min_lon_lr, max_lon_lr, min_lat_lr, max_lat_lr]

    # 7. Render Gambar
    plt.figure(figsize=(20, 5 * samples_to_take))

    for k in range(samples_to_take):
        # KOREKSI TRANSPOSISI:
        # predicted_image dan ground_truth_image di-transpose (.T)
        # agar sumbu matriks memetakan baris -> Latitude (Selatan di bawah) dan kolom -> Longitude
        pred_img = sr_precip[k].T
        gt_img = hr_precip[k].T
        input_img = np.flipud(lr_precip[k])  # flip vertikal agar Utara (Laut Jawa) di atas

        member = member_vals[k]

        # PANEL 1: Input (LR)
        ax1 = plt.subplot(samples_to_take, 3, 3 * k + 1, projection=ccrs.PlateCarree())
        im1 = ax1.imshow(input_img, cmap="jet", origin="lower", extent=extent_lr, transform=ccrs.PlateCarree())
        ax1.coastlines()
        ax1.add_feature(cfeature.LAND, edgecolor="black", facecolor="lightgray")
        ax1.set_title(f"Sample {k+1} - Member {member} Input (LR)", fontsize=12, fontweight="bold")
        ax1.set_xlabel("Longitude")
        ax1.set_ylabel("Latitude")
        plt.colorbar(im1, ax=ax1, orientation="vertical", label="Precipitation (mm/day)", shrink=0.8)

        # PANEL 2: Predicted (SR)
        ax2 = plt.subplot(samples_to_take, 3, 3 * k + 2, projection=ccrs.PlateCarree())
        im2 = ax2.imshow(pred_img, cmap="jet", origin="lower", extent=extent_hr, transform=ccrs.PlateCarree())
        ax2.coastlines()
        ax2.add_feature(cfeature.LAND, edgecolor="black", facecolor="lightgray")
        ax2.set_title(f"Sample {k+1} - Member {member} Predicted (SR)", fontsize=12, fontweight="bold")
        ax2.set_xlabel("Longitude")
        ax2.set_ylabel("Latitude")
        plt.colorbar(im2, ax=ax2, orientation="vertical", label="Precipitation (mm/day)", shrink=0.8)

        # PANEL 3: Ground Truth (HR)
        ax3 = plt.subplot(samples_to_take, 3, 3 * k + 3, projection=ccrs.PlateCarree())
        im3 = ax3.imshow(gt_img, cmap="jet", origin="lower", extent=extent_hr, transform=ccrs.PlateCarree())
        ax3.coastlines()
        ax3.add_feature(cfeature.LAND, edgecolor="black", facecolor="lightgray")
        ax3.set_title(f"Sample {k+1} - Ground Truth (HR)", fontsize=12, fontweight="bold")
        ax3.set_xlabel("Longitude")
        ax3.set_ylabel("Latitude")
        plt.colorbar(im3, ax=ax3, orientation="vertical", label="Precipitation (mm/day)", shrink=0.8)

    plt.tight_layout()
    out_file = output_dir / f"viz_srdrn_{gcm}_{step}.png"
    plt.savefig(str(out_file), dpi=300, bbox_inches="tight")
    
    alt_viz = CURRENT_DIR / "Visualization"
    if alt_viz.exists() and alt_viz.resolve() != output_dir.resolve():
        try:
            import shutil
            shutil.copy2(str(out_file), str(alt_viz / out_file.name))
        except Exception:
            pass

    plt.close()

    print(f"[✓] Berhasil menyimpan visualisasi yang telah dikoreksi ke: {out_file}")
    return str(out_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Re-generate model comparison visualization with corrected spatial orientation")
    parser.add_argument("--gcm", type=str, default="ECMWF", choices=["ECMWF", "JMA", "KMA"], help="GCM Model Name")
    parser.add_argument("--step", type=int, default=1, help="Forecast Lead Step (1-34)")
    parser.add_argument("--num-samples", type=int, default=5, help="Number of validation samples to display")
    parser.add_argument("--all-steps", action="store_true", help="Generate for all 34 steps")
    args = parser.parse_args()

    if args.all_steps:
        for s in range(1, 35):
            try:
                regenerate_comparison_plot(gcm=args.gcm, step=s, num_samples=args.num_samples)
            except Exception as e:
                print(f"[!] Error step {s}: {e}")
    else:
        regenerate_comparison_plot(gcm=args.gcm, step=args.step, num_samples=args.num_samples)
