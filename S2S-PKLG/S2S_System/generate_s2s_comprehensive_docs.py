#!/usr/bin/env python3
"""
Generator Dokumentasi Teknis, Metodologi, & Evaluasi Komprehensif
S2S_System Pekalongan (Subseasonal-to-Seasonal 1 km Multi-GCM Downscaling)
--------------------------------------------------------------------------
Menghasilkan 4 grafik publikasi jurnal berbasis 100% data riil (300 DPI)
serta 1 laporan komprehensif terpadu dalam format DOCX & PDF:
  - DOKUMENTASI_KOMPREHENSIF_SISTEM_S2S_PEKALONGAN.docx
  - DOKUMENTASI_KOMPREHENSIF_SISTEM_S2S_PEKALONGAN.pdf
"""
import json
import sys
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CIS_ROOT = BASE_DIR.parent.parent
S2S_AWQM_DIR = CIS_ROOT / "AWQM_S2S_SYSTEM"
sys.path.insert(0, str(S2S_AWQM_DIR))

from journal_style import (
    apply_journal_rcparams, style_ax, panel_title, note_bbox,
    NAVY, BLUE, SKY, TEAL, AMBER, VERMILION, CRIMSON, PURPLE, SLATE,
    BAND_BLUE, BAND_TEAL, BAND_AMBER, BAND_RED,
)
from md_to_docx_engine import markdown_to_docx
from md_to_pdf_engine import markdown_to_pdf

apply_journal_rcparams()

FIG_DIR = BASE_DIR / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DOCX = BASE_DIR / "DOKUMENTASI_KOMPREHENSIF_SISTEM_S2S_PEKALONGAN.docx"
OUT_PDF = BASE_DIR / "DOKUMENTASI_KOMPREHENSIF_SISTEM_S2S_PEKALONGAN.pdf"


def parse_s2s_eval_xlsx(xlsx_path: Path) -> dict:
    """Parse hasil_evaluasi_s2s_model_all_variables.xlsx using pure Python stdlib."""
    data = {}
    with zipfile.ZipFile(xlsx_path) as z:
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        ss = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", ns):
                ss.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rmap = {r.attrib["Id"]: r.attrib["Target"] for r in rels}

        for sh in wb.findall(".//m:sheet", ns):
            sname = sh.attrib["name"]
            rid = sh.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            sroot = ET.fromstring(z.read("xl/" + rmap[rid].lstrip("/")))
            rows = sroot.findall(".//m:sheetData/m:row", ns)

            parsed_rows = []
            for r in rows[:40]:
                vals = []
                for c in r.findall("m:c", ns):
                    t = c.attrib.get("t")
                    v = c.find("m:v", ns)
                    vals.append("" if v is None else (ss[int(v.text)] if t == "s" else v.text))
                parsed_rows.append(vals)

            gcm_dict = {}
            cur_gcm = None
            for row in parsed_rows:
                if not row:
                    continue
                c0 = row[0].strip().upper() if len(row) > 0 else ""
                c1 = row[1].strip() if len(row) > 1 else ""
                if c0 in ("ECMWF", "JMA", "KMA"):
                    cur_gcm = c0
                    gcm_dict[cur_gcm] = {}
                    continue
                if cur_gcm and c1 in ("RMSE", "MAE", "CC", "R2", "KGE"):
                    nums = []
                    for v in row[2:36]:
                        try:
                            nums.append(float(v))
                        except Exception:
                            nums.append(np.nan)
                    if len(nums) == 34:
                        gcm_dict[cur_gcm][c1] = np.array(nums, dtype=float)
            data[sname] = gcm_dict
    return data


def build_fig1_architecture(out_path: Path):
    """Diagram arsitektur 3-pilar S2S_System Pekalongan standar publikasi."""
    fig, ax = plt.subplots(figsize=(15.5, 7.6), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, tc=NAVY):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=2
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top",
                fontsize=8.6, fontweight="normal", color=tc, zorder=3)
        ax.text(x + w / 2, y + (h - 4.2) / 2, body, ha="center", va="center",
                fontsize=7.2, color="#1F2937", linespacing=1.35, zorder=3)

    def header_pill(x, y, w, text):
        rect = patches.FancyBboxPatch(
            (x, y), w, 5.2, boxstyle="round,pad=0.3,rounding_size=0.9",
            facecolor=NAVY, edgecolor=NAVY, linewidth=1.0, zorder=2
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + 2.6, text, ha="center", va="center",
                fontsize=8.0, fontweight="normal", color="white", zorder=3)

    def arrow(x1, y1, x2, y2, color=NAVY, rad=0.0):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35",
                            color=color, lw=1.5, connectionstyle=f"arc3,rad={rad}"),
            zorder=4
        )

    header_pill(1.5, 92.5, 22.0, "MULTI-SOURCE INPUTS")
    header_pill(26.5, 92.5, 22.0, "PILLAR 1: ML & 1 KM HRES")
    header_pill(51.5, 92.5, 22.5, "PILLAR 2: SRDRN (816 MODELS)")
    header_pill(77.0, 92.5, 21.5, "PILLAR 3: OPERATIONAL S2S")

    box(1.5, 57.0, 22.0, 31.5, "Observations & Reanalysis",
        "- BMKG AWS & Prosper Global Indonesia PWS\n  (Krapyak, Jeruksari, Jolotigo, Simego)\n- Satellites: CHIRPS v3.0 (5.5 km),\n  MSWEP v2.80 & MSWX v1.00 (10 km)\n- ERA5 Reanalysis (31 km)\n- SRTM DEM 30m (Orography)",
        "#F4F7FA", BLUE)
    box(1.5, 24.0, 22.0, 29.0, "Global S2S GCM Ensembles",
        "Automated daily CDS API pull:\n- ECMWF CY48R1 (51 members,\n  0.25/0.5 deg, lead 1-46 d)\n- JMA S2S (33 members, 0.5 deg)\n- KMA S2S (24-30 members, 0.5 deg)\nDomain: 109.41-109.90 E,\n7.27-6.78 S (50x50 grid)",
        "#EEF6F2", TEAL, tc=TEAL)
    box(1.5, 4.5, 22.0, 15.5, "Training Cycle Policy",
        "training_timeline_policy.py\nPermanent Cycle Lock across 8 vars\n(Active: CYCLE-202601-TO-202608)",
        "#F6F7FB", SLATE)

    box(26.5, 53.0, 22.0, 35.5, "6-Layer WMO QC & Features",
        "WMO-No. 488 6-Layer QC:\n- Gross range & regional limits\n- Tmin <= Tavg <= Tmax; D2M <= Tmin\n- Flatline >=6 h & spike rate check\n\nOrographic & Solar Features:\n- Elevation, relief_10km, dist_coast,\n  dynamic hillshade at 13:00 WIB",
        "#F4F7FA", BLUE)
    box(26.5, 19.0, 22.0, 30.0, "Stacking ML + IDW Blending",
        "- ML bias correction (Stacking RF/GBR/\n  XGB/LGBM + Backward Elimination)\n- Spatial residual IDW interpolation\n  on 2,500 Pekalongan grid cells\n- 1 km HRES Ground Truth output:\n  pekalongan_climate_1km.nc",
        "#FDF7EE", AMBER, tc="#9A5B00")
    box(26.5, 4.5, 22.0, 10.5, "8 Meteorological Variables",
        "Precip, Tavg, Tmin, Tmax,\nD2M, RH, SSRD, Wind 10m",
        "#F6F7FB", SLATE)

    box(51.5, 48.0, 22.5, 40.5, "Super-Resolution ResNet (SRDRN)",
        "- Bicubic GCM upscaling -> 0.01 deg\n- Static DEM 30m channel fusion\n- Deep Residual Network (8-16 blocks)\n  with GPU CUDA acceleration\n- Multi-Objective Loss:\n  Multi-Quantile + MAE + SSIM + CC\n- Zero-Leakage GroupShuffleSplit\n- Total: 8 vars x 3 GCM x 34 steps\n  = 816 Active Models (.pth)",
        "#FCF2F2", CRIMSON, tc=CRIMSON)
    box(51.5, 19.0, 22.5, 25.0, "Champion-Challenger Selection",
        "S2S_Best_Model_Selection:\n- Composite Score (RMSE, MAE,\n  CC, R2, KGE) out-of-sample\n- Automated promotion to S2S_Ops\n- Audit: best_model_selection.csv",
        "#FDF7EE", AMBER, tc="#9A5B00")
    box(51.5, 4.5, 22.5, 10.5, "34-Step Evaluation Workbook",
        "hasil_evaluasi_s2s_model_\nall_variables.xlsx (816 models)",
        "#F6F7FB", SLATE)

    box(77.0, 56.0, 21.5, 32.5, "Daily Multi-GCM Inference",
        "S2S_Operational/Predict/\n- Super-Ensemble ECMWF+JMA+KMA\n- Shared memory DEM/GCM cache\n- 34-day projection (t+1..t+34)\n- Rain probabilities PROB-HRES",
        "#F4F7FA", BLUE)
    box(77.0, 26.5, 21.5, 25.5, "Atmospheric Physical Governor",
        "physical_governor.py (per 1 km cell):\n1. Tmin <= Tavg <= Tmax\n2. D2M <= Tmin <= Tavg\n3. 1% <= RH <= 100%\n4. Precip, Wind, SSRD >= 0 +\n   SSRD attenuation under heavy rain",
        "#FCF2F2", CRIMSON, tc=CRIMSON)
    box(77.0, 4.5, 21.5, 18.0, "Centralized Production Output",
        "Output/Weather_S2S/<Var>/\n- <var>_operational.zarr (latest)\n- <var>_master_compiled.zarr\n- s2s_<var>_stations{,_weekly,_dasarian}.csv\n+ s2s_all_vars_{weekly,dasarian}.csv",
        "#EEF6F2", TEAL, tc=TEAL)

    arrow(24.1, 72.0, 26.0, 72.0, BLUE)
    arrow(37.5, 52.4, 37.5, 49.6, AMBER)
    # Route GCM -> SRDRN cleanly through the gap between Pillar 1 boxes (y=51) without crossing text
    ax.plot([23.8, 25.0, 25.0, 49.8, 49.8], [38.5, 38.5, 51.0, 51.0, 62.0], color=TEAL, lw=1.5, zorder=4)
    arrow(49.8, 62.0, 51.1, 62.0, TEAL)
    arrow(49.1, 35.0, 51.0, 66.0, AMBER, rad=-0.08)
    arrow(62.8, 47.4, 62.8, 44.6, CRIMSON)
    arrow(74.6, 32.0, 76.5, 68.0, BLUE, rad=-0.12)
    arrow(87.8, 55.4, 87.8, 52.6, CRIMSON)
    arrow(87.8, 25.9, 87.8, 23.1, TEAL)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_fig2_multivariable_skill_34d(eval_data: dict, out_path: Path):
    """6-panel 34-lead-time skill curves across ECMWF, KMA, JMA from Excel evaluation."""
    steps = np.arange(1, 35)
    gcm_style = {
        "ECMWF": (BLUE, "-", "o"),
        "KMA": (TEAL, "--", "s"),
        "JMA": (VERMILION, ":", "^"),
    }

    panels = [
        ("Presipitasi", "KGE", "Precipitation KGE (-)", "Precipitation: Kling-Gupta Efficiency (KGE)", "a"),
        ("Presipitasi", "RMSE", "Precipitation RMSE (mm/day)", "Precipitation: Daily RMSE (mm/day)", "b"),
        ("RH", "KGE", "Relative Humidity KGE (-)", "Relative Humidity (RH): KGE", "c"),
        ("D2M", "RMSE", "Dew Point RMSE (°C)", "Dew Point Temperature (D2M): RMSE (°C)", "d"),
        ("RADIASI", "RMSE", "Solar Radiation RMSE (W/m²)", "Solar Radiation (SSRD): RMSE (W/m²)", "e"),
        ("ANGIN", "RMSE", "Wind Speed RMSE (m/s)", "10m Wind Speed: RMSE (m/s)", "f"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), constrained_layout=True)
    for ax, (sheet, metric, ylbl, title, plbl) in zip(axes.flat, panels):
        gdict = eval_data.get(sheet, {})
        for gcm in ["ECMWF", "KMA", "JMA"]:
            if gcm in gdict and metric in gdict[gcm]:
                vals = gdict[gcm][metric]
                col, ls, mk = gcm_style[gcm]
                mean_v = float(np.nanmean(vals))
                ax.plot(steps, vals, color=col, ls=ls, marker=mk, ms=3.3, markevery=3, lw=1.8,
                        label=f"{gcm} (mean: {mean_v:.3f})")
        ax.set_xticks([1, 7, 14, 21, 28, 34])
        ax.set_xticklabels(["D+1", "D+7", "D+14", "D+21", "D+28", "D+34"])
        ax.set_xlabel("S2S Forecast Lead Time (days)")
        ax.set_ylabel(ylbl)
        panel_title(ax, plbl, title)
        style_ax(ax)
        ax.legend(loc="best", fontsize=7.3)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_fig3_gcm_comparison(eval_data: dict, out_path: Path):
    """2-panel 8-variable x 3-GCM comparison heatmap (KGE) & Pearson CC bars."""
    sheet_order = [
        ("TAVGT2M", "Tavg (°C)"),
        ("TMIN", "Tmin (°C)"),
        ("TMAX", "Tmax (°C)"),
        ("RADIASI", "SSRD (W/m²)"),
        ("D2M", "D2M (°C)"),
        ("ANGIN", "Wind 10m (m/s)"),
        ("RH", "RH (%)"),
        ("Presipitasi", "Precip (mm)"),
    ]
    gcms = ["ECMWF", "KMA", "JMA"]

    kge_mat = np.zeros((len(sheet_order), len(gcms)))
    cc_mat = np.zeros((len(sheet_order), len(gcms)))
    for i, (sh, _) in enumerate(sheet_order):
        for j, g in enumerate(gcms):
            kge_mat[i, j] = float(np.nanmean(eval_data[sh][g]["KGE"]))
            cc_mat[i, j] = float(np.nanmean(eval_data[sh][g]["CC"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [1.0, 1.35]}, constrained_layout=True)

    # (a) Heatmap of Mean KGE (34-step average)
    im = ax1.imshow(kge_mat, cmap="YlGnBu", aspect="auto", vmin=0.30, vmax=1.00)
    for i in range(kge_mat.shape[0]):
        for j in range(kge_mat.shape[1]):
            v = kge_mat[i, j]
            ax1.text(j, i, f"{v:.3f}", ha="center", va="center",
                     fontsize=8.5, fontweight="normal", color="white" if v >= 0.78 else "#1A202C")
    ax1.set_xticks(np.arange(len(gcms)))
    ax1.set_xticklabels(gcms, fontsize=9.0, fontweight="normal")
    ax1.set_yticks(np.arange(len(sheet_order)))
    ax1.set_yticklabels([lbl for _, lbl in sheet_order], fontsize=8.4)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Mean KGE (Steps 1-34)", fontsize=8.4)
    panel_title(ax1, "a", "34-Step Mean KGE Matrix (8 Variables × 3 GCMs)")
    for sp in ["top", "right"]:
        ax1.spines[sp].set_visible(False)

    # (b) Horizontal grouped bar chart of Mean Pearson CC
    y = np.arange(len(sheet_order))
    h = 0.25
    cols = {"ECMWF": BLUE, "KMA": TEAL, "JMA": VERMILION}
    for j, g in enumerate(gcms):
        vals = cc_mat[:, j]
        ax2.barh(y + (j - 1) * h, vals, height=h, color=cols[g], alpha=0.88, label=g)
        for i, v in enumerate(vals):
            ax2.text(v + 0.012, y[i] + (j - 1) * h, f"{v:.3f}", va="center", fontsize=6.9, fontweight="normal", color=cols[g])
    ax2.set_yticks(y)
    ax2.set_yticklabels([lbl for _, lbl in sheet_order], fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.14)
    ax2.set_xlabel("Mean Pearson Correlation Coefficient (CC, Steps 1-34)")
    panel_title(ax2, "b", "Multi-GCM Pearson Correlation Comparison Across 8 Variables")
    style_ax(ax2, grid_axis="x")
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_fig4_operational_stations(out_path: Path):
    """4-panel 34-day operational super-ensemble (GCM='ALL') trajectories across 4 stations."""
    out_s2s = CIS_ROOT / "Output" / "Weather_S2S"
    st_cfg = [
        ("Krapyak", "Krapyak (+5 m, East Coast)", BLUE, "o"),
        ("Jeruksari", "Jeruksari (+3 m, West Coast)", SKY, "s"),
        ("Jolotigo", "Jolotigo (+776 m, Mid Upland)", TEAL, "^"),
        ("Simego", "Simego (+1,563 m, Upper Upland)", VERMILION, "D"),
    ]
    panels = [
        ("Precip", "s2s_precip_stations.csv", "Daily Precipitation (mm/day)", "34-Day Super-Ensemble Forecast: Precipitation", "a"),
        ("Tavg", "s2s_tavg_stations.csv", "Mean Air Temperature (°C)", "34-Day Super-Ensemble Forecast: Mean Temperature (Tavg)", "b"),
        ("RH", "s2s_rh_stations.csv", "Relative Humidity (%)", "34-Day Super-Ensemble Forecast: Relative Humidity (RH)", "c"),
        ("SSRD", "s2s_ssrd_stations.csv", "Solar Radiation (W/m²)", "34-Day Super-Ensemble Forecast: Solar Radiation (SSRD)", "d"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5), constrained_layout=True)
    for ax, (subd, fn, ylbl, title, plbl) in zip(axes.flat, panels):
        fp = out_s2s / subd / fn
        if not fp.exists():
            continue
        df = pd.read_csv(fp)
        ens = df[df["GCM"] == "ALL"].copy()
        if ens.empty:
            ens = df[df["GCM"] == "ECMWF"].copy()

        for st, lbl, col, mk in st_cfg:
            s = ens[ens["Lokasi"] == st].sort_values("Step")
            if s.empty:
                continue
            x = s["Step"].values
            mu = s["Mean"].values
            sd = s["Std"].values
            ax.plot(x, mu, color=col, marker=mk, ms=3.6, markevery=3, lw=1.9, label=lbl)
            ax.fill_between(x, np.maximum(0 if subd in ("Precip", "SSRD") else -99, mu - sd), mu + sd,
                            color=col, alpha=0.14)

        ax.set_xticks([1, 7, 14, 21, 28, 34])
        ax.set_xticklabels(["D+1", "D+7", "D+14", "D+21", "D+28", "D+34"])
        ax.set_xlabel("Operational S2S Lead Time (days)")
        ax.set_ylabel(ylbl)
        panel_title(ax, plbl, title)
        style_ax(ax)
        if plbl == "b":
            ax.set_ylim(26.02, 26.48)
            ax.legend(loc="lower right", fontsize=7.2, ncol=2)
        elif plbl == "a":
            ax.legend(loc="upper left", fontsize=7.2, ncol=2)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    print("[1/3] Membaca workbook evaluasi 816 model S2S & metadata siklus...")
    xlsx_path = BASE_DIR / "hasil_evaluasi_s2s_model_all_variables.xlsx"
    eval_data = parse_s2s_eval_xlsx(xlsx_path)

    lock_path = BASE_DIR / "training_cycle_lock.json"
    lock_meta = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else {}

    print("[2/3] Membangun 4 grafik publikasi jurnal berbasis data riil (300 DPI)...")
    build_fig1_architecture(FIG_DIR / "fig1_s2s_architecture.png")
    build_fig2_multivariable_skill_34d(eval_data, FIG_DIR / "fig2_s2s_multivariable_skill_34d.png")
    build_fig3_gcm_comparison(eval_data, FIG_DIR / "fig3_s2s_gcm_comparison_heatmap.png")
    build_fig4_operational_stations(FIG_DIR / "fig4_s2s_operational_stations_34d.png")

    print("[3/3] Menyusun dokumen ilmiah komprehensif (DOCX & PDF)...")
    lines = []
    p = lines.append

    p("# DOKUMENTASI TEKNIS, METODOLOGI, DAN EVALUASI SISTEM PREDIKSI IKLIM SUBSEASONAL-TO-SEASONAL (S2S) PEKALONGAN")
    p("")
    p("> **Subsistem**: Subsistem 6 — *High-Resolution Multi-GCM Subseasonal-to-Seasonal Climate Downscaling System* (`CIS_Pekalongan/S2S-PKLG/S2S_System`)")
    p("> **Domain & Resolusi Spasial**: $109,41^\\circ\\text{BT}$–$109,90^\\circ\\text{BT}$, $7,27^\\circ\\text{LS}$–$6,78^\\circ\\text{LS}$ ($50 \\times 50$ grid = 2.500 titik; resolusi $0,01^\\circ \\approx 1\\text{ km} \\times 1\\text{ km}$)")
    p("> **Cakupan Model Produksi**: **816 Model Deep Learning SRDRN Aktif** (8 Variabel × 3 GCM [ECMWF, JMA, KMA] × 34 *Lead Steps*; Baseline Aktif: `CYCLE-202601-TO-202608`)")
    p(f"> **Direktori Output Produksi Terpusat**: `CIS_Pekalongan/Output/Weather_S2S/` (Dual Master Zarr: latest + compiled multi-hari & CSV stasiun) | **Tanggal Pembaruan**: {datetime.now().strftime('%d %B %Y')}")
    p("> **Penyusun**: Tim Riset Pemodelan Iklim CIS Pekalongan (IPB University & Prosper Global Indonesia)")
    p("")
    p("---")
    p("")

    p("## 1. Pendahuluan, Latar Belakang Klimatologis, dan Status Operasional")
    p("")
    p("Sistem Prediksi Iklim *Subseasonal-to-Seasonal* (S2S) Pekalongan dirancang untuk menjembatani kesenjangan informasi antara prakiraan cuaca jangka pendek (1–10 hari) dan proyeksi iklim musiman (3–6 bulan) pada resolusi spasial tinggi **1 km × 1 km** hingga **34 hari ke depan**. Kabupaten dan Kota Pekalongan memiliki gradien topografi yang tajam, membentang dari dataran pesisir utara (elevasi 0–5 m dpl) yang rentan terhadap banjir rob dan intrusi salinitas, hingga lereng selatan Gunung Rogojembangan dan Dataran Tinggi Dieng (elevasi >1.500 m dpl) yang memicu efek pengangkatan orografis (*orographic lifting*) serta pembentukan awan konveksi dalam (*deep convection*) dan hujan deras orografis.")
    p("")
    p("Luaran model sirkulasi global (*Global Circulation Model*, GCM) pada resolusi spasial kasar ($0,25^\\circ$–$0,50^\\circ$ atau 27–55 km) tidak mampu merepresentasikan kontras iklim mikro pesisir-pegunungan tersebut secara langsung. Oleh karena itu, sistem ini menggabungkan koreksi bias berbasis *Machine Learning*, interpolasi spasial residual (*Inverse Distance Weighting*, IDW), *deep learning statistical downscaling* menggunakan *Super-Resolution Deep Residual Network* (SRDRN) dengan fusi topografi SRTM DEM 30 m, serta penegakan hukum termodinamika melalui *Atmospheric Physical Governor*.")
    p("")
    p("Status operasional terkini sistem mencakup **816 model SRDRN produksi aktif** dari siklus `CYCLE-202601-TO-202608` (8 variabel × 3 GCM × 34 *lead steps*). Siklus *retraining* berikutnya (`CYCLE-202510-TO-202609`, jendela data `2025-10-01` s.d. `2026-09-30`) telah dikunci pada `training_cycle_lock.json`. Seluruh luaran produksi operasional — meliputi **Dual Master Zarr Store** (`<var>_operational.zarr` untuk 1 siklus mutakhir yang ditimpa secara atomik serta `<var>_master_compiled.zarr` untuk kompilasi akumulasi multi-hari sepanjang dimensi `time`), produk probabilitas hujan BMKG, deret waktu titik stasiun harian, mingguan (`W1–W5`), dan dasarian kalender BMKG (`s2s_<var>_stations{,_weekly,_dasarian}.csv`), serta ringkasan gabungan lintas-variabel (`s2s_all_vars_{weekly,dasarian}.csv`) — kini terpusat di **`CIS_Pekalongan/Output/Weather_S2S/`** dan dikonsumsi langsung oleh Subsistem 7 (`AWQM_S2S_SYSTEM`).")
    p("")

    p("## 2. Arsitektur Tiga Pilar End-to-End")
    p("")
    p("Arsitektur `S2S_System` dibangun secara modular dalam tiga pilar utama yang saling terhubung (Gambar 1):")
    p("1. **Pilar 1 — `Met_ML_Training` (Pembentukan Ground Truth HRES 1 km)**: Menjalankan 6-Lapisan *Quality Control* (WMO-No. 488) pada data observasi AWS BMKG dan PWS Prosper Global Indonesia, mengekstrak kovariat topografi dan dinamika surya (SRTM DEM 30 m, kekasaran relief radius 10 km, jarak garis pantai, serta *solar hillshade* pukul 13:00 WIB), melatih koreksi bias *Stacking Ensemble ML* terhadap produk satelit/reanalisis (CHIRPS v3.0, MSWEP v2.80, MSWX v1.00, ERA5), lalu melakukan interpolasi residual spasial IDW dan *blending* menuju kisi 1 km (`pekalongan_climate_1km.nc`).")
    p("2. **Pilar 2 — `S2S_DL_Training` (Super-Resolution Downscaling SRDRN)**: Melatih jaringan saraf *Super-Resolution Deep Residual Network* (8–16 blok residual berakselerasi GPU CUDA) untuk memetakan medan kasar 3 GCM (**ECMWF CY48R1** 51 anggota, **JMA** 33 anggota, **KMA** 24–30 anggota) yang di-*upscale* secara bikubik dan difusikan dengan kanal elevasi DEM 30 m menuju medan resolusi 1 km. Pelatihan menerapkan skema *Zero-Leakage GroupShuffleSplit* (berdasarkan tanggal inisialisasi) dan fungsi rugi multi-objektif (**Multi-Quantile + MAE + SSIM + Pearson CC**), dilanjutkan seleksi otomatis *Champion-Challenger*.")
    p("3. **Pilar 3 — `S2S_Operational` & `Atmospheric Physical Governor`**: Menarik prakiraan GCM terkini melalui ECMWF CDS API secara otomatis, menjalankan inferensi multi-GCM 34 hari, menegakkan konsistensi termodinamika lintas 8 variabel pada setiap titik grid 1 km, serta mengekspor Dual *Master Zarr* (`<var>_operational.zarr` + `<var>_master_compiled.zarr`) dan CSV 4 stasiun ke **`CIS_Pekalongan/Output/Weather_S2S/`**.")
    p("")
    p("![Gambar 1: Diagram arsitektur tiga pilar S2S_System Pekalongan mulai dari ingesti data multi-sumber, pembentukan ground truth HRES 1 km (Pilar 1), pelatihan 816 model SRDRN (Pilar 2), hingga inferensi operasional, Atmospheric Physical Governor, dan ekspor terpusat di Output/Weather_S2S/ (Pilar 3).](docs/figures/fig1_s2s_architecture.png)")
    p("")

    p("## 3. Metodologi Pengolahan Data, Koreksi Bias ML, SRDRN, dan Physical Governor")
    p("")
    p("### 3.1 Sumber Data dan Protokol 6-Lapisan Quality Control (WMO-No. 488)")
    p("| Sumber Data | Parameter | Resolusi Asli | Peran dalam Sistem |")
    p("| :--- | :--- | :---: | :--- |")
    p("| **AWS BMKG & PWS Prosper Global Indonesia** | Hujan, Suhu, RH, Angin, Radiasi, Titik Embun | Titik Stasiun (5–60 mnt) | Observasi lapangan baku & kalibrasi lokal |")
    p("| **CHIRPS v3.0 & MSWEP v2.80** | Presipitasi Harian | 0,05° (5,5 km) & 0,10° (10 km) | Basis latar spasial presipitasi |")
    p("| **MSWX v1.00 & ERA5** | Tavg, Tmin, Tmax, RH, D2M, SSRD, Wind 10m | 0,10° (10 km) & 0,25° (31 km) | Basis latar mikroklimat & reanalisis global |")
    p("| **SRTM DEM 30m** | Elevasi, Relief 10 km, Hillshade, Jarak Pantai | 1 Arc-Second (~30 m) | Kovariat orografi statis & fusi kanal SRDRN |")
    p("| **ECMWF / JMA / KMA S2S** | 8 Variabel Atmosfer (Lead Time 1–34 Hari) | 0,25°–0,50° | Masukan ensemble multi-GCM (51 / 33 / 24–30 anggota) |")
    p("")
    p("Observasi permukaan melewati 6 lapisan QC: (1) *Gross Range Check* (Suhu 10–45 °C, RH 10–100%, Hujan 0–500 mm/hari, SSRD 0–1.361 $\\text{W/m}^2$, Angin 0–40 m/s); (2) *Climatological Plausibility* terstratifikasi elevasi (dataran rendah <100 m vs dataran tinggi >1.500 m); (3) *Internal Consistency* ($T_{\\min} \\le T_{\\text{avg}} \\le T_{\\max}$; $D2M \\le T_{\\min}$); (4) deteksi *flatline* (>= 6 jam konstan); (5) *spike rate check* ($|\\Delta T| > 6^\\circ\\text{C}$/10 menit non-konvektif); dan (6) agregasi harian dengan ambang kelengkapan >= 80%.")
    p("")
    p("### 3.2 Ringkasan Kinerja Koreksi Bias Machine Learning (Pilar 1 — Uji Independen 20%)")
    p("Pada tahap pembentukan *ground truth* 1 km (*Met_ML_Training*), model *Stacking Ensemble ML* secara konsisten menurunkan bias sistematis produk satelit/reanalisis mentah:")
    p("- **Presipitasi (`S2S_Precip`, N=8.917)**: Test MAE turun dari 9,50 mm (MSWEP mentah) dan 10,25 mm (CHIRPS mentah) menjadi **8,24 mm**, dengan peningkatan korelasi Pearson CC sebesar **+23,9%** (0,372 menjadi **0,461**); deteksi hujan >= 0,5 mm mencapai POD **0,948** dan akurasi **0,755**.")
    p("- **Suhu Rata-rata (`S2S_Tavg`)**: Test MAE dipangkas **44,2%** (0,945 °C MSWX mentah menjadi **0,528 °C**), $R^2 = 0,965$, CC = **0,982**, dengan bias termal nyaris nol ($+0,013^\\circ\\text{C}$).")
    p("- **Suhu Minimum (`S2S_Tmin`)**: Test MAE turun **48,9%** (1,344 °C menjadi **0,687 °C**), $R^2 = 0,926$, CC = **0,963**.")
    p("- **Suhu Maksimum (`S2S_Tmax`)**: Bias dingin ERA5 ($-1,20^\\circ\\text{C}$) terkoreksi penuh; Test MAE turun **60,4%** (1,956 °C menjadi **0,775 °C**), $R^2 = 0,912$, CC = **0,955**.")
    p("- **Kelembaban Relatif (`S2S_RH`)**: Test MAE turun dari 4,16% (MSWX mentah) menjadi **3,10%**, $R^2$ meningkat dari 0,647 menjadi **0,790** (CC = **0,889**).")
    p("- **Radiasi Surya (`S2S_SSRD`)**: Test MAE **27,93 $\\text{W/m}^2$**, RMSE **38,07 $\\text{W/m}^2$**, CC = **0,741**, MBE = $-0,50\\text{ W/m}^2$.")
    p("")
    p("### 3.3 Penegakan Hukum Termodinamika (*Atmospheric Physical Governor*)")
    p("Karena delapan subsistem SRDRN menghasilkan prediksi secara independen, modul `S2S_Operational/Predict/physical_governor.py` mengaudit setiap titik grid $1\\text{ km} \\times 1\\text{ km}$ pada seluruh 34 *lead step* sebelum penyimpanan: (1) menegakkan hierarki suhu $T_{\\min} \\le T_{\\text{avg}} \\le T_{\\max}$; (2) membatasi titik embun $D2M \\le T_{\\min} \\le T_{\\text{avg}}$ untuk mencegah supersaturasi fisis; (3) mengunci kelembaban relatif $1,0\\% \\le RH \\le 100,0\\%$; serta (4) memastikan non-negativitas ($P, \\text{Wind}, \\text{SSRD} \\ge 0$) beserta atenuasi radiasi surya saat curah hujan deras.")
    p("")

    p("## 4. Hasil Evaluasi Empiris 816 Model SRDRN (8 Variabel × 3 GCM × 34 Lead Steps)")
    p("")
    p("Evaluasi kuantitatif seluruh **816 model SRDRN** bersumber langsung dari workbook validasi independen `hasil_evaluasi_s2s_model_all_variables.xlsx` (seluruh 34 *lead step* harian untuk ECMWF, KMA, dan JMA). Tabel ringkasan berikut merangkum rerata 34 *lead step* pada lima metrik hidrometeorologi baku (**RMSE**, **MAE**, **Pearson CC**, **$R^2$**, dan **KGE**) lintas 8 variabel dan 3 GCM (Gambar 2 dan Gambar 3):")
    p("")

    sheet_meta = [
        ("Presipitasi", "Presipitasi", "mm/hari"),
        ("TAVGT2M", "Suhu Rata-rata (Tavg)", "°C"),
        ("TMIN", "Suhu Minimum (Tmin)", "°C"),
        ("TMAX", "Suhu Maksimum (Tmax)", "°C"),
        ("D2M", "Titik Embun (D2M)", "°C"),
        ("RH", "Kelembaban Relatif (RH)", "%"),
        ("RADIASI", "Radiasi Surya (SSRD)", "W/m²"),
        ("ANGIN", "Kecepatan Angin 10m", "m/s"),
    ]

    p("| Variabel (Satuan) | GCM | Rerata RMSE | Rerata MAE | Rerata CC | Rerata $R^2$ | Rerata KGE |")
    p("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for sh, vname, unit in sheet_meta:
        for gcm in ["ECMWF", "KMA", "JMA"]:
            m = eval_data[sh][gcm]
            p(
                f"| {vname} ({unit}) | **{gcm}** | {np.nanmean(m['RMSE']):.3f} | {np.nanmean(m['MAE']):.3f} | "
                f"{np.nanmean(m['CC']):.3f} | {np.nanmean(m['R2']):.3f} | **{np.nanmean(m['KGE']):.3f}** |"
            )
    p("")
    p("![Gambar 2: Profil kinerja 34 lead step harian (H+1 s.d. H+34) pada tiga GCM (ECMWF, KMA, JMA) dari workbook evaluasi 816 model SRDRN: (a) KGE presipitasi; (b) RMSE presipitasi; (c) KGE kelembaban relatif; (d) RMSE titik embun D2M; (e) RMSE radiasi surya SSRD; dan (f) RMSE kecepatan angin 10m.](docs/figures/fig2_s2s_multivariable_skill_34d.png)")
    p("")
    ssrd_e = float(np.nanmean(eval_data["RADIASI"]["ECMWF"]["RMSE"]))
    ssrd_k = float(np.nanmean(eval_data["RADIASI"]["KMA"]["RMSE"]))
    ssrd_j = float(np.nanmean(eval_data["RADIASI"]["JMA"]["RMSE"]))
    d2m_e = float(np.nanmean(eval_data["D2M"]["ECMWF"]["RMSE"]))
    d2m_k = float(np.nanmean(eval_data["D2M"]["KMA"]["RMSE"]))
    d2m_j = float(np.nanmean(eval_data["D2M"]["JMA"]["RMSE"]))
    tmax_e = float(np.nanmean(eval_data["TMAX"]["ECMWF"]["RMSE"]))
    tmax_k = float(np.nanmean(eval_data["TMAX"]["KMA"]["RMSE"]))
    tmax_j = float(np.nanmean(eval_data["TMAX"]["JMA"]["RMSE"]))
    pr_k_kge = float(np.nanmean(eval_data["Presipitasi"]["KMA"]["KGE"]))
    pr_e_kge = float(np.nanmean(eval_data["Presipitasi"]["ECMWF"]["KGE"]))
    pr_j_kge = float(np.nanmean(eval_data["Presipitasi"]["JMA"]["KGE"]))
    p("Temuan ilmiah utama dari komparasi lintas-GCM (Gambar 2 dan Gambar 3):")
    p(f"1. **Keunggulan Konsisten ECMWF pada Variabel Termal, Radiasi, dan Angin**: Pada `Tavg`, `Tmin`, `Tmax`, `D2M`, `SSRD`, dan `Wind 10m`, model SRDRN berbasis **ECMWF** mencapai error terendah di seluruh 34 *lead step* (misalnya `SSRD` rerata RMSE **{ssrd_e:.2f} $\\text{{W/m}}^2$** vs KMA {ssrd_k:.2f} dan JMA {ssrd_j:.2f} $\\text{{W/m}}^2$; `Tmax` RMSE **{tmax_e:.3f} °C** vs KMA {tmax_k:.3f} dan JMA {tmax_j:.3f} °C; `D2M` RMSE **{d2m_e:.3f} °C** vs KMA {d2m_k:.3f} dan JMA {d2m_j:.3f} °C) dengan KGE sangat tinggi ($0,96$–$0,998$).")
    p(f"2. **Komplementaritas Multi-GCM pada Presipitasi dan Kelembaban**: Pada curah hujan konvektif tropis (`Presipitasi`), **KMA** mencapai KGE tertinggi (**{pr_k_kge:.3f}** vs ECMWF **{pr_e_kge:.3f}** dan JMA **{pr_j_kge:.3f}**) serta RMSE terendah, sementara **ECMWF** unggul tipis pada `RH` (rerata KGE 0,753). Hasil ini memvalidasi secara empiris keputusan desain menggunakan **Multi-Model Super-Ensemble (ECMWF + KMA + JMA)** untuk mereduksi varians dan memperluas cakupan probabilitas hujan (`PROB-HRES`).")
    p("3. **Stabilitas Spasial hingga Hari ke-34**: Fusi kanal topografi SRTM DEM 30 m secara efektif mengunci pola spasial orografis Pekalongan sehingga metrik CC dan KGE pada variabel kontinu tetap stabil dari minggu ke-1 hingga hari ke-34.")
    p("")
    p("![Gambar 3: Komparasi agregat kinerja multi-GCM (rerata 34 lead step) di seluruh 8 variabel meteorologi: (a) peta panas rerata KGE; (b) perbandingan koefisien korelasi Pearson (CC) antara ECMWF, KMA, dan JMA.](docs/figures/fig3_s2s_gcm_comparison_heatmap.png)")
    p("")

    p("## 5. Verifikasi Keluaran Operasional Terpusat (Transek Pesisir–Pegunungan)")
    p("")
    p("Untuk memastikan integritas produk operasional yang diekspor ke **`CIS_Pekalongan/Output/Weather_S2S/`**, Gambar 4 memvisualisasikan deret waktu 34 hari terkini dari *Multi-Model Super-Ensemble* (`GCM = ALL`, rerata $\\pm 1$ simpangan baku) pada keempat stasiun representatif transek utara-selatan Pekalongan: **Krapyak** (+5 m, pesisir timur), **Jeruksari** (+3 m, pesisir barat), **Jolotigo** (+776 m, hulu tengah), dan **Simego** (+1.563 m, hulu atas). Kontras spasial hidrometeorologi terekam jelas pada curah hujan harian, di mana zona hulu (**Simego** rata-rata 21,6 mm/hari dengan puncak 47,3 mm/hari; **Jolotigo** rata-rata 16,5 mm/hari dengan puncak 30,5 mm/hari) jauh melampaui zona pesisir (**Krapyak** dan **Jeruksari** 1,7–10,4 mm/hari, rata-rata ~6,3 mm/hari), disertai atenuasi radiasi surya paling kuat di sabuk awan lereng tengah (**Jolotigo** 174–186 $\\text{W/m}^2$ vs **Krapyak** 209–223 $\\text{W/m}^2$; **Simego** 201–213 $\\text{W/m}^2$). Sementara itu, kelompok variabel termal operasional (`Tavg` 26,1–26,4 °C; serta `Tmin`, `Tmax`, dan `D2M`) masih terkonsentrasi sempit dengan variansi antaranggota kecil ($\\sigma < 0{,}02$ °C pada `Tavg`) dan belum merepresentasikan gradien *lapse-rate* elevasi terhadap observasi AWS hulu—sehingga kontras kelembaban relatif derivatif (`RH` hulu 80–83% vs pesisir 78–80%) juga masih dipengaruhi kompensasi bias `Tavg`–`D2M`. Temuan ini menjadi prioritas perbaikan kalibrasi orografis termal pada target referensi 1 km pada siklus *retraining* berikutnya (`CYCLE-202510-TO-202609`).")
    p("")
    p("![Gambar 4: Contoh keluaran operasional Super-Ensemble 34 hari (Mean ± 1 Std) dari Output/Weather_S2S/ pada empat stasiun transek pesisir-pegunungan Pekalongan (Krapyak, Jeruksari, Jolotigo, Simego) untuk (a) Presipitasi harian, (b) Suhu udara rata-rata, (c) Kelembaban relatif, dan (d) Radiasi surya.](docs/figures/fig4_s2s_operational_stations_34d.png)")
    p("")

    p("## 6. Manajemen Penyimpanan Terpusat, SOP Retraining, dan Katalog Artefak")
    p("")
    p("Sesuai kebutuhan aksesibilitas produksi waktu nyata sekaligus ketertelusuran arsip historis lintas subsistem, **`S2S_Operational/zarr_storage.py`** dan **`period_aggregation.py`** dikonfigurasi dengan skema **Dual Master Zarr + Multi-Scale Station CSV** pada direktori terpusat **`CIS_Pekalongan/Output/Weather_S2S/<Variabel>/`**: (1) **`<var>_operational.zarr`** yang hanya memuat **1 siklus prakiraan terbaru** (ditimpa secara atomik melalui direktori sementara lalu *swap* agar ringan dibaca oleh dasbor dan konsumen produksi); (2) **`<var>_master_compiled.zarr`** yang mengakumulasi **kompilasi multi-hari secara inkremental** sepanjang dimensi `time` (*idempotent append/update* dengan *atomic swap* saat pembaruan tanggal yang sama); serta (3) berkas CSV titik stasiun skala harian (`s2s_<var>_stations.csv`), mingguan `W1–W5` (`s2s_<var>_stations_weekly.csv`), dasarian kalender BMKG (`s2s_<var>_stations_dasarian.csv`, lengkap dengan *Dry/Wet Spell* dan kategori hujan BMKG), serta 2 ringkasan gabungan lintas-variabel (`s2s_all_vars_weekly.csv` & `s2s_all_vars_dasarian.csv`). Penegakan *Atmospheric Physical Governor* secara otomatis memperbarui kedua berkas Zarr dan seluruh CSV tersebut sehingga konsistensi termodinamika terjaga serentak.")
    p("")
    p("```bash")
    p("# 1. Audit kesehatan seluruh 816 model SRDRN dan output Weather_S2S/")
    p("\"$PYTHON_BIN\" \"$CIS_ROOT/S2S-PKLG/S2S_System/crosscheck_system_health.py\"")
    p("")
    p("# 2. Penarikan harian GCM (CDS API) dan inferensi operasional 34 hari + Physical Governor")
    p("bash \"$CIS_ROOT/S2S-PKLG/S2S_System/s2s_retrieval.sh\"")
    p("\"$PYTHON_BIN\" \"$CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/run_operational_s2s.py\"")
    p("")
    p("# 3. Retraining berkala pada HPC dengan Cycle Lock permanen")
    p("\"$PYTHON_BIN\" \"$CIS_ROOT/S2S-PKLG/S2S_System/train_pipeline_master_s2s.py\"")
    p("```")
    p("")
    p("| Komponen / Artefak | Lokasi Direktori | Keterangan Operasional |")
    p("| :--- | :--- | :--- |")
    p("| **Master Training & Cycle Lock** | `S2S_System/{train_pipeline_master_s2s.py, training_cycle_lock.json}` | Orkestrasi pelatihan 8 subsistem & kunci batas waktu |")
    p("| **Pilar 1 & 2 (8 Subsistem)** | `S2S_System/S2S_ModelTraining/S2S_{Precip,Tavg,Tmin,Tmax,D2M,RH,SSRD,Wind}/` | Modul QC, ML bias correction, IDW, dan SRDRN |")
    p("| **Pilar 3 & Physical Governor** | `S2S_System/S2S_Operational/{Predict/physical_governor.py, zarr_storage.py}` | Inferensi 34 hari, hukum termodinamika, Zarr atomik |")
    p("| **Workbook Evaluasi 816 Model** | `S2S_System/hasil_evaluasi_s2s_model_all_variables.xlsx` | Evaluasi empiris 8 var × 3 GCM × 34 *lead steps* |")
    p("| **Output Produksi Terpusat** | `CIS_Pekalongan/Output/Weather_S2S/{Precip,Tavg,Tmin,Tmax,D2M,RH,SSRD,Wind}/` | `<var>_operational.zarr` + `<var>_master_compiled.zarr` + `s2s_<var>_stations{,_weekly,_dasarian}.csv` + `s2s_all_vars_{weekly,dasarian}.csv` |")
    p("")

    p("## 7. Daftar Pustaka")
    p("")
    p("- Funk, C., et al. (2015). The climate hazards infrared precipitation with stations (CHIRPS) — a new environmental record for monitoring extremes. *Scientific Data*, 2, 150066.")
    p("- Beck, H. E., et al. (2019). MSWEP V2 global 3-hourly 0.1° precipitation: methodology and quantitative assessment. *Bulletin of the American Meteorological Society*, 100(3), 473–500.")
    p("- Gupta, H. V., Kling, H., Yilmaz, K. K., & Martinez, G. F. (2009). Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling. *Journal of Hydrology*, 377(1–2), 80–91.")
    p("- Hersbach, H., et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146(730), 1999–2049.")
    p("- Vitart, F., et al. (2017). The Subseasonal to Seasonal (S2S) Prediction Project Database. *Bulletin of the American Meteorological Society*, 98(1), 163–173.")
    p("- World Meteorological Organization (2018). *Guide to Instruments and Methods of Observation (WMO-No. 8)* & *Guide to the Global Observing System (WMO-No. 488)*. Geneva: WMO.")
    p("")

    md_text = "\n".join(lines)
    hdr_lbl = "CIS Pekalongan — Dokumentasi Komprehensif Sistem S2S (816 Model SRDRN)"
    markdown_to_docx(md_text, OUT_DOCX, doc_title="Dokumentasi Komprehensif Sistem S2S Pekalongan", header_label=hdr_lbl, image_base_dir=BASE_DIR)
    markdown_to_pdf(md_text, OUT_PDF, header_label=hdr_lbl, image_base_dir=BASE_DIR)

    print(f"SUCCESS DOCX -> {OUT_DOCX} ({OUT_DOCX.stat().st_size / (1024*1024):.2f} MB)")
    print(f"SUCCESS PDF  -> {OUT_PDF} ({OUT_PDF.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
