#!/usr/bin/env python3
"""
Generator Dokumentasi Teknis, Metodologi, & Evaluasi Komprehensif
AWQM_S2S_SYSTEM (Outlook Kualitas Air Sub-Seasonal 1-34 Hari & EWS Probabilistik)
---------------------------------------------------------------------------------
Menghasilkan 3 grafik publikasi jurnal berbasis 100% data riil (300 DPI)
serta 1 laporan komprehensif terpadu dalam format DOCX & PDF:
  - DOKUMENTASI_KOMPREHENSIF_AWQM_S2S_SYSTEM.docx
  - DOKUMENTASI_KOMPREHENSIF_AWQM_S2S_SYSTEM.pdf
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CIS_ROOT = BASE_DIR.parent
sys.path.insert(0, str(BASE_DIR))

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
OUT_DOCX = BASE_DIR / "DOKUMENTASI_KOMPREHENSIF_AWQM_S2S_SYSTEM.docx"
OUT_PDF = BASE_DIR / "DOKUMENTASI_KOMPREHENSIF_AWQM_S2S_SYSTEM.pdf"


def build_fig1_architecture(out_path: Path):
    """Diagram arsitektur 5-tahap AWQM_S2S_SYSTEM standar publikasi."""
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

    header_pill(1.5, 92.5, 22.0, "STAGE 1: INGEST & CALIBRATE")
    header_pill(26.5, 92.5, 22.0, "STAGES 2-3: EXOGENOUS & ML")
    header_pill(51.5, 92.5, 22.5, "STAGE 4: SEAMLESS BLENDING")
    header_pill(77.0, 92.5, 21.5, "STAGE 5: EWS & S2S OUTPUT")

    box(1.5, 58.0, 22.0, 30.5, "Read-Only Upstream Connectors",
        "- Output/Weather_S2S/<Var>/\n  s2s_<var>_stations.csv\n  (8 vars x 3 GCMs x 34 days)\n- Output/WaterQuality_Forecast/\n  FORECAST_*_latest.csv (D1-D10)\n- Historical QC CLEAN_DATASET/\n  (AWQ1-3, AWS1-4)",
        "#F4F7FA", BLUE)
    box(1.5, 26.0, 22.0, 28.0, "Unit Harmonization & Calibration",
        "- SSRD unit conversion:\n  W/m2 x 0.0864 -> MJ/m2/day\n- 32 S2S-to-AWS Calibrators:\n  * precip_scale (rainfall)\n  * affine shift+gain (continuous)\n  across 4 catchment stations",
        "#EEF6F2", TEAL, tc=TEAL)
    box(1.5, 4.5, 22.0, 17.5, "3-Tier Predictability Framework",
        "Tier 1 Numeric (14 vars)\nTier 2 Range P10-P90 (8 vars)\nTier 3 Risk Index (6 vars)",
        "#F6F7FB", SLATE)

    box(26.5, 55.0, 22.0, 33.5, "Pure Exogenous Features (Zero Drift)",
        "Zero autoregressive target lags:\n- Astronomical tidal harmonics\n  Msf (14.77 d), Mm (27.55 d),\n  Ssa (182.6 d), Sa (365.25 d)\n- Basin rainfall sums 3/7/14 d\n- VPD, THI, Arrhenius, DOsat\n- Cyclic seasonality sin/cos DOY",
        "#F4F7FA", BLUE)
    box(26.5, 19.0, 22.0, 32.0, "28 Quantile Response Models",
        "- Regularized LightGBM Quantile\n  (P10/P50/P90; AWQ1-2: 18 vars)\n- Pooled Transfer Learning\n  (AWQ3: 10 vars, N=133 days)\n- Block OOF Split Conformal\n- Monotonic sorting & clipping",
        "#FDF7EE", AMBER, tc="#9A5B00")
    box(26.5, 4.5, 22.0, 10.5, "Backtest Skill Registry",
        "models/model_skill_registry.json\n(MAE Skill, CRPS, BSS, Coverage)",
        "#F6F7FB", SLATE)

    box(51.5, 51.0, 22.5, 37.5, "Multi-GCM Inference & Blending",
        "3-GCM fusion (ECMWF, JMA, KMA)\ninto daily P10..P90 distributions:\n- D1-D7  : 100% 10D Forecast\n- D8     : 75% 10D + 25% S2S\n- D9     : 50% 10D + 50% S2S\n- D10    : 25% 10D + 75% S2S\n- D11-D34: 100% S2S Model\n(auto s2s_only fallback)",
        "#FCF2F2", CRIMSON, tc=CRIMSON)
    box(51.5, 20.0, 22.5, 27.0, "Weekly & Dasarian Aggregation",
        "PeriodAggregator (41-pt quantile):\n- 5 Weekly bins: W1 (D1-7) to\n  W5 (D29-34)\n- 3 Dasarian bins: D1 (D1-10),\n  D2 (D11-20), D3 (D21-34)\n- Status probabilities +\n  Multi-GCM Agreement %",
        "#EEF6F2", TEAL, tc=TEAL)
    box(51.5, 4.5, 22.5, 11.5, "Water S2S Orchestrator",
        "master_orchestrator.py\n(--train, --backtest, --daily-run)",
        "#F6F7FB", SLATE)

    box(77.0, 52.0, 21.5, 36.5, "EWS S2S v2.0 (Decoupled)",
        "ews/ews_s2s_engine.py (No AWQ ML):\n- S2S Multi-GCM 1km + Tidal\n- Live QA/QC Day-0 Anchor\n- S1-S9 risk probs (W1-W5/D1-D3)\n- Weighted basin P(>=20/50 mm)\n- Tropical coastal THI calibration",
        "#FCF2F2", CRIMSON, tc=CRIMSON)
    box(77.0, 26.5, 21.5, 21.5, "34-Day Logistics Budget",
        "P50 & P90 estimates per ha:\n- Aerator diesel (L/ha)\n- Dolomite lime (kg/ha)\n- Probiotic/molasses (kg/ha)",
        "#FDF7EE", AMBER, tc="#9A5B00")
    box(77.0, 4.5, 21.5, 18.0, "Centralized Production Output",
        "Output/WaterQuality_S2S/\n- AWQ_S2S_DAILY/WEEKLY/DASARIAN\n- EWS_S2S_WEEKLY/DASARIAN_MATRIX\n- EWS_S2S_OUTLOOK_latest.json",
        "#EEF6F2", TEAL, tc=TEAL)

    arrow(12.5, 57.4, 12.5, 54.6, BLUE)
    arrow(23.9, 40.0, 26.1, 68.0, TEAL, rad=-0.10)
    arrow(37.5, 54.4, 37.5, 51.6, AMBER)
    arrow(49.0, 35.0, 51.1, 66.0, CRIMSON, rad=-0.10)
    arrow(62.8, 50.4, 62.8, 47.6, TEAL)
    arrow(74.4, 33.5, 76.6, 68.0, CRIMSON, rad=-0.10)
    arrow(87.8, 51.4, 87.8, 48.6, AMBER)
    arrow(87.8, 25.9, 87.8, 23.1, TEAL)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_fig2_skill_registry(reg_df: pd.DataFrame, out_path: Path):
    """2-panel real backtest skill evaluation from model_skill_registry.json."""
    df = reg_df.copy()
    df["label"] = (
        df["station"] + " — "
        + df["variable"].str.replace("µS/cm", "uS/cm")
        .str.replace("Suhu Air (C)", "Water Temp (°C)", regex=False)
        .str.replace("Pasang Surut (cm)", "Tidal Level (cm)", regex=False)
        .str.replace("Salinitas (ppt)", "Salinity (ppt)", regex=False)
    )
    df = df.sort_values(["station", "dasarian_mae_skill"], ascending=[True, True]).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 9.4), gridspec_kw={"width_ratios": [1.35, 1.0]}, constrained_layout=True)

    y = np.arange(len(df))
    raw_sk = df["dasarian_mae_skill"].values
    plot_sk = np.clip(raw_sk, -1.05, 0.60)
    bar_cols = [TEAL if v > 0 else VERMILION for v in raw_sk]

    ax1.barh(y, plot_sk, color=bar_cols, alpha=0.86, height=0.68)
    ax1.axvline(0.0, color=NAVY, lw=1.2)
    for i, (rv, pv) in enumerate(zip(raw_sk, plot_sk)):
        if rv < -1.05:
            ax1.text(pv + 0.03, i, f"{rv:.2f} (dist. shift)", va="center", ha="left",
                     fontsize=7.0, fontweight="normal", color="white")
        elif rv >= 0:
            ax1.text(pv + 0.018, i, f"+{rv:.3f}", va="center", ha="left",
                     fontsize=7.1, fontweight="normal", color=TEAL)
        else:
            ax1.text(pv - 0.018, i, f"{rv:.3f}", va="center", ha="right",
                     fontsize=7.1, fontweight="normal", color=VERMILION)

    ax1.set_yticks(y)
    ax1.set_yticklabels(df["label"], fontsize=7.6)
    ax1.set_xlim(-1.18, 0.65)
    ax1.set_xlabel("Dasarian MAE Skill Score vs Monthly Climatology (>0 = Skillful)")
    panel_title(ax1, "a", "Dasarian Backtest Skill (16/28 Pairs Beat Climatology)")
    style_ax(ax1, grid_axis="x")
    from matplotlib.patches import Patch
    ax1.legend(handles=[
        Patch(facecolor=TEAL, label="Positive skill (>0, outperforms climatology)"),
        Patch(facecolor=VERMILION, label="Negative skill (<=0, rely on P10-P90 range)"),
    ], loc="lower right", fontsize=7.4)

    # Panel (b): P10-P90 Coverage (%) colored by Predictability Tier
    tier_cols = {"Tier_1_Numeric": BLUE, "Tier_2_Range": AMBER, "Tier_3_RiskIndex": PURPLE}
    cov_pct = df["coverage_p10_p90"].values * 100.0
    tcols = [tier_cols.get(t, SLATE) for t in df["tier"]]
    ax2.barh(y, cov_pct, color=tcols, alpha=0.86, height=0.68)
    ax2.axvline(80.0, color=NAVY, ls="--", lw=1.3, label="Nominal P10-P90 target (80%)")
    ax2.axvline(float(np.mean(cov_pct)), color=CRIMSON, ls=":", lw=1.3, label=f"Observed mean ({np.mean(cov_pct):.1f}%)")
    for i, c in enumerate(cov_pct):
        ax2.text(min(c + 1.5, 102), i, f"{c:.0f}%", va="center", fontsize=7.0, fontweight="normal", color=NAVY)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(df))
    ax2.set_xlim(0, 114)
    ax2.set_xlabel("Empirical P10-P90 Quantile Coverage on Test Set (%)")
    panel_title(ax2, "b", "Split Conformal P10-P90 Calibration by Predictability Tier")
    style_ax(ax2, grid_axis="x")
    handles2 = [
        Patch(facecolor=BLUE, label="Tier 1: Numeric (14 vars)"),
        Patch(facecolor=AMBER, label="Tier 2: Range (8 vars)"),
        Patch(facecolor=PURPLE, label="Tier 3: Risk Index (6 vars)"),
        plt.Line2D([0], [0], color=NAVY, ls="--", lw=1.3, label="Nominal target (80%)"),
        plt.Line2D([0], [0], color=CRIMSON, ls=":", lw=1.3, label=f"Observed mean ({np.mean(cov_pct):.1f}%)"),
    ]
    ax2.legend(handles=handles2, loc="lower right", fontsize=7.2)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_fig3_outlook_and_risk(out_path: Path):
    """4-panel real operational 34-day P10-P50-P90 fan charts & W1-W5 EWS risk heatmap."""
    out_s2s = CIS_ROOT / "Output" / "WaterQuality_S2S"
    d1 = pd.read_csv(out_s2s / "AWQ_S2S_DAILY_AWQ1_latest.csv")
    d3 = pd.read_csv(out_s2s / "AWQ_S2S_DAILY_AWQ3_latest.csv")
    wmat = pd.read_csv(out_s2s / "EWS_S2S_WEEKLY_MATRIX_latest.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 9.8), constrained_layout=True)

    # (a) 34-day Probabilistic Fan Chart: AWQ1 DO (mg/L)
    ax = axes[0, 0]
    sub = d1[(d1["Variable"] == "DO (mg/L)") & (d1["GCM"] == "ALL")].sort_values("Lead_Day")
    x = sub["Lead_Day"].values
    ax.axhspan(0, 2.0, color=BAND_RED, alpha=0.22, label="Critical hypoxia zone (<2.0 mg/L)")
    ax.fill_between(x, sub["P10"], sub["P90"], color=SKY, alpha=0.28, label="P10-P90 range")
    ax.fill_between(x, sub["P25"], sub["P75"], color=BLUE, alpha=0.35, label="P25-P75 range")
    ax.plot(x, sub["Median_P50"], color=NAVY, lw=2.2, label="Median P50 (Multi-GCM)")
    ax.plot(x, sub["Climatology_Mean"], color=VERMILION, ls="--", lw=1.4, label="Monthly climatology")
    for wk_b in [7.5, 14.5, 21.5, 28.5]:
        ax.axvline(wk_b, color=SLATE, ls=":", lw=0.8, alpha=0.55)
    for wk_i, (xs, lbl) in enumerate([(4, "W1"), (11, "W2"), (18, "W3"), (25, "W4"), (31.5, "W5")]):
        ax.text(xs, 0.03, lbl, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=7.8, fontweight="normal", color=NAVY)
    ax.set_xticks([1, 7, 14, 21, 28, 34])
    ax.set_xticklabels(["D+1", "D+7", "D+14", "D+21", "D+28", "D+34"])
    ax.set_ylim(-0.2, 11.4)
    ax.set_xlabel("S2S Outlook Lead Time (days)")
    ax.set_ylabel("Dissolved Oxygen — AWQ1 (mg/L)")
    panel_title(ax, "a", "34-Day Probabilistic Outlook: AWQ1 DO (P10-P50-P90)")
    style_ax(ax)
    ax.legend(loc="upper right", fontsize=7.1, ncol=2)

    # (b) 34-day Probabilistic Fan Chart: AWQ1 & AWQ3 Salinity (ppt)
    ax = axes[0, 1]
    s1 = d1[(d1["Variable"] == "Salinitas (ppt)") & (d1["GCM"] == "ALL")].sort_values("Lead_Day")
    s3 = d3[(d3["Variable"] == "Salinitas (ppt)") & (d3["GCM"] == "ALL")].sort_values("Lead_Day")
    ax.fill_between(s1["Lead_Day"], s1["P10"], s1["P90"], color=BLUE, alpha=0.18, label="AWQ1 P10-P90")
    ax.plot(s1["Lead_Day"], s1["Median_P50"], color=BLUE, lw=2.1, label="AWQ1 Median P50 (Nearshore)")
    ax.fill_between(s3["Lead_Day"], s3["P10"], s3["P90"], color=TEAL, alpha=0.20, label="AWQ3 P10-P90")
    ax.plot(s3["Lead_Day"], s3["Median_P50"], color=TEAL, lw=2.1, label="AWQ3 Median P50 (Estuary)")
    for wk_b in [7.5, 14.5, 21.5, 28.5]:
        ax.axvline(wk_b, color=SLATE, ls=":", lw=0.8, alpha=0.55)
    ax.set_xticks([1, 7, 14, 21, 28, 34])
    ax.set_xticklabels(["D+1", "D+7", "D+14", "D+21", "D+28", "D+34"])
    ax.set_xlabel("S2S Outlook Lead Time (days)")
    ax.set_ylabel("Salinity (ppt)")
    panel_title(ax, "b", "34-Day Probabilistic Outlook: AWQ1 vs AWQ3 Salinity")
    style_ax(ax)
    ax.legend(loc="upper right", fontsize=7.4)

    # (c) Weekly Probabilistic EWS Risk Heatmap (W1-W5 x 9 scenarios)
    ax = axes[1, 0]
    sc_cols = [
        ("S1_DO_Hypoxia_Prob_SiagaPlus", "S1 DO Hypoxia"),
        ("S2_Salinity_Halocline_Prob_SiagaPlus", "S2 Salinity Shock"),
        ("S3_Alkalinity_pH_Prob_SiagaPlus", "S3 pH/Alkalinity Drop"),
        ("S4_H2S_NH3_Prob_SiagaPlus", "S4 H2S/NH3 Toxicity"),
        ("S5_Paddy_Salinity_Prob_SiagaPlus", "S5 Paddy Intrusion"),
        ("S6_Paddy_Flood_Prob_SiagaPlus", "S6 Paddy Flooding"),
        ("S7_Livestock_THI_Prob_SiagaPlus", "S7 Livestock THI"),
        ("S8_Batik_Dilution_Risk_Index", "S8 Batik Risk Index"),
        ("S9_Compound_Flooding_Prob_SiagaPlus", "S9 Compound Flood"),
    ]
    mat = np.zeros((len(sc_cols), len(wmat)))
    for i, (col, _) in enumerate(sc_cols):
        mat[i, :] = pd.to_numeric(wmat[col], errors="coerce").fillna(0).values * 100.0

    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=100)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center",
                    fontsize=7.8, fontweight="normal", color="white" if v >= 60 else "#1A202C")
    ax.set_xticks(np.arange(len(wmat)))
    ax.set_xticklabels([f"{b}\n({s[5:]})" for b, s in zip(wmat["Period_Bin"], wmat["Start_Date"])], fontsize=7.6)
    ax.set_yticks(np.arange(len(sc_cols)))
    ax.set_yticklabels([lbl for _, lbl in sc_cols], fontsize=7.6)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Watch/Critical Probability (%)", fontsize=8.0)
    panel_title(ax, "c", "Weekly Probabilistic EWS Risk Matrix (W1-W5, 9 Scenarios)")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    # (d) Weekly Watershed Rainfall & Probabilistic Logistics Budget (P50 vs P90)
    ax2 = axes[1, 1]
    wx = np.arange(len(wmat))
    rain_w = pd.to_numeric(wmat["Watershed_Rain_West_Sum_mm"], errors="coerce").values
    sol_50 = pd.to_numeric(wmat["Expected_Solar_Fuel_L_per_Ha_P50"], errors="coerce").values
    sol_90 = pd.to_numeric(wmat["Expected_Solar_Fuel_L_per_Ha_P90"], errors="coerce").values
    dol_50 = pd.to_numeric(wmat["Expected_Dolomite_kg_per_Ha_P50"], errors="coerce").values
    dol_90 = pd.to_numeric(wmat["Expected_Dolomite_kg_per_Ha_P90"], errors="coerce").values

    ax2.bar(wx - 0.18, rain_w, width=0.34, color=SKY, alpha=0.88, label="West basin rainfall sum (mm)")
    ax2.bar(wx + 0.18, sol_50, width=0.34, color=NAVY, alpha=0.86, label="Aerator diesel P50 (L/ha)")
    ax2.errorbar(wx + 0.18, sol_50, yerr=[np.zeros_like(sol_50), np.maximum(0, sol_90 - sol_50)],
                 fmt="none", ecolor=NAVY, elinewidth=1.4, capsize=3.5, label="Diesel P90 upper bound")
    ax2.set_xticks(wx)
    ax2.set_xticklabels(wmat["Period_Bin"].tolist(), fontsize=8.2)
    ax2.set_ylim(0, 128)
    ax2.set_xlabel("Weekly S2S Outlook Period")
    ax2.set_ylabel("Weekly Rainfall (mm) / Diesel (L/ha)")
    style_ax(ax2, grid_axis="y")

    ax2_r = ax2.twinx()
    ax2_r.plot(wx, dol_50, color=VERMILION, marker="o", ms=5.0, lw=2.0, label="Dolomite lime P50 (kg/ha)")
    ax2_r.fill_between(wx, dol_50, dol_90, color=BAND_RED, alpha=0.28, label="Dolomite P50-P90 range")
    ax2_r.set_ylim(0, 1450)
    ax2_r.set_ylabel("Dolomite Lime Requirement (kg/ha)", color=VERMILION)
    ax2_r.tick_params(axis="y", colors=VERMILION)
    ax2_r.spines["top"].set_visible(False)
    panel_title(ax2, "d", "Basin Rainfall Accumulation & Probabilistic Logistics Budget (W1-W5)")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.9, ncol=2)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    print("[1/3] Membaca skill registry & keluaran operasional AWQM_S2S_SYSTEM...")
    reg = json.loads((BASE_DIR / "models" / "model_skill_registry.json").read_text(encoding="utf-8"))
    reg_df = pd.DataFrame(list(reg["metrics"].values()))
    updated_at = reg.get("updated_at", "2026-11-25 22:09:21")

    cal_path = BASE_DIR / "models" / "calibrators" / "s2s_aws_calibrator.json"
    cal_data = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {}

    out_s2s = CIS_ROOT / "Output" / "WaterQuality_S2S"
    ews_json = json.loads((out_s2s / "EWS_S2S_OUTLOOK_latest.json").read_text(encoding="utf-8"))
    wmat = pd.read_csv(out_s2s / "EWS_S2S_WEEKLY_MATRIX_latest.csv")
    dmat = pd.read_csv(out_s2s / "EWS_S2S_DASARIAN_MATRIX_latest.csv")

    n_total = len(reg_df)
    n_pos_w = int((reg_df["weekly_mae_skill"] > 0).sum())
    n_pos_d = int((reg_df["dasarian_mae_skill"] > 0).sum())
    n_pos_bss = int((reg_df["brier_skill_score"] > 0).sum())
    mean_cov = float(reg_df["coverage_p10_p90"].mean() * 100.0)

    print("[2/3] Membangun 3 grafik publikasi jurnal berbasis data riil (300 DPI)...")
    build_fig1_architecture(FIG_DIR / "fig1_awqm_s2s_architecture.png")
    build_fig2_skill_registry(reg_df, FIG_DIR / "fig2_awqm_s2s_skill_registry.png")
    build_fig3_outlook_and_risk(FIG_DIR / "fig3_awqm_s2s_outlook_34d_and_risk.png")

    print("[3/3] Menyusun dokumen ilmiah komprehensif (DOCX & PDF)...")
    lines = []
    p = lines.append

    p("# DOKUMENTASI TEKNIS, METODOLOGI, DAN EVALUASI AWQM_S2S_SYSTEM (OUTLOOK KUALITAS AIR 1–34 HARI)")
    p("")
    p("> **Subsistem**: Subsistem 7 — *Sub-Seasonal Water Quality Outlook (1–34 Days), Seamless Blending, & Multi-Sector Probabilistic EWS* (`CIS_Pekalongan/AWQM_S2S_SYSTEM`)")
    p(f"> **Pembaruan Pelatihan & Backtest**: `{updated_at}` WIB | **Artefak Aktif**: 28 Model Respon Kuantil (`.joblib`), 32 Kalibrator S2S-ke-AWS, & 3 Model Harmonik Pasut Astronomis")
    p(f"> **Ringkasan Evaluasi Retrospektif**: {n_pos_w}/{n_total} Skill Mingguan > 0 | {n_pos_d}/{n_total} Skill Dasarian > 0 | {n_pos_bss}/{n_total} BSS > 0 | Rerata Kalibrasi P10–P90: **{mean_cov:.1f}%**")
    p(f"> **Direktori Output Produksi Terpusat**: `CIS_Pekalongan/Output/WaterQuality_S2S/` | **Tanggal Pembaruan**: {datetime.now().strftime('%d %B %Y')}")
    p("> **Penyusun**: Tim Riset CIS Pekalongan (IPB University & Prosper Global Indonesia)")
    p("")
    p("---")
    p("")

    p("## 1. Pendahuluan, Posisi Sistem, dan Klasifikasi 3-Tier Prediktabilitas")
    p("")
    p("**AWQM_S2S_SYSTEM** merupakan Subsistem ke-7 dalam ekosistem `CIS_Pekalongan` yang menghubungkan prakiraan kualitas air jangka menengah 10 hari (`AWQM_FORECAST_SYSTEM`) dengan proyeksi iklim resolusi 1 km skala *Subseasonal-to-Seasonal* 1–34 hari (`S2S-PKLG/S2S_System`). Sistem ini dirancang untuk mendukung pengambilan keputusan taktis-strategis skala mingguan (`W1`–`W5`) dan dasarian (`D1`–`D3`), meliputi jadwal tebar benur/ikan tambak, perencanaan pemupukan sawah pesisir, penganggaran logistik (solar kincir dan kapur dolomit pada tingkat kepercayaan P50 dan P90), serta mitigasi banjir majemuk (*compound flooding*) saat puncak pasang purnama (*spring tide*).")
    p("")
    p("Karena prediktabilitas kualitas air pada rentang 11–34 hari bergantung kuat pada besarnya kendali eksogen (iklim dan astronomi) dibandingkan gangguan antropogenik sesaat, seluruh 28 pasangan stasiun-variabel diklasifikasikan ke dalam **3 Tier Prediktabilitas**:")
    p("1. **Tier 1 — Prediksi Numerik Eksogen (`Tier_1_Numeric`, 14 pasangan)**: `Pasang Surut`, `Suhu Air`, `Salinitas`, `EC`, dan `DO` — dikendalikan kuat oleh harmonik pasang surut astronomis, radiasi/suhu S2S, dan akumulasi curah hujan DAS.")
    p("2. **Tier 2 — Prediksi Rentang & Kategori (`Tier_2_Range`, 8 pasangan)**: `pH`, `TDS`, dan `Turbidity` — dikomunikasikan melalui selubung ketidakpastian kuantil `P10–P90` serta probabilitas pelampauan ambang status.")
    p("3. **Tier 3 — Indeks Risiko Probabilistik (`Tier_3_RiskIndex`, 6 pasangan)**: `BOD5` dan `COD` — dipengaruhi jadwal pelepasan limbah industri batik lokal, sehingga difokuskan pada indeks risiko pengenceran rendah dan probabilitas pelampauan baku mutu.")
    p("")

    p("## 2. Arsitektur 5-Tahap End-to-End dan Penyambungan Mulus (Seamless Blending)")
    p("")
    p("Pipeline 5 tahap `AWQM_S2S_SYSTEM` dikendalikan oleh `master_orchestrator.py` dengan konektor *read-only* langsung ke direktori terpusat **`CIS_Pekalongan/Output/Weather_S2S/`** dan **`CIS_Pekalongan/Output/WaterQuality_Forecast/`**, serta mengekspor seluruh berkas `*_latest.*` ke **`CIS_Pekalongan/Output/WaterQuality_S2S/`** sementara arsip bertanda waktu dipisahkan pada `AWQM_S2S_SYSTEM/_archive/` (Gambar 1).")
    p("")
    p("![Gambar 1: Diagram arsitektur teknis 5-tahap AWQM_S2S_SYSTEM mulai dari konektor hulu terpusat, 32 kalibrator S2S-ke-AWS, rekayasa fitur eksogen murni dan 28 model kuantil, seamless blending H1-H34, hingga EWS probabilistik 9 skenario dan penyimpanan terpusat di Output/WaterQuality_S2S/.](docs/figures/fig1_awqm_s2s_architecture.png)")
    p("")

    p("## 3. Metodologi Ilmiah: Kalibrasi S2S-AWS, Fitur Eksogen, dan Pemodelan Kuantil")
    p("")
    p("### 3.1 Harmonisasi Unit dan 32 Kalibrator S2S-ke-AWS")
    p("Sebelum digunakan sebagai masukan model kualitas air, keluaran stasiun 1 km dari `Output/Weather_S2S/` mengalami dua penyesuaian fisis oleh `S2SClimateConnector` dan `S2SClimateCalibrator`: (1) konversi satuan radiasi surya (`SSRD`) dari $\\text{W/m}^2$ menjadi $\\text{MJ/m}^2\\text{/hari}$ melalui faktor skala `0,0864`; serta (2) kalibrasi bias sistematis 32 pasangan (4 stasiun × 8 variabel) menggunakan mode `precip_scale` untuk presipitasi dan kalibrasi `affine` (*shift* + *gain*) untuk variabel kontinu agar selaras dengan klimatologi sensor AWS lokal.")
    p("")
    p("### 3.2 Matriks Fitur Eksogen Murni (*Zero Recursive Drift*)")
    p("Untuk mencegah akumulasi error rekursif (*recursive error drift*) pada horizon 11–34 hari, `ExogenousFeatureBuilder` tidak menggunakan lag autoregresif target jangka pendek (`y_{t-1}..y_{t-10}`). Seluruh prediktor bersifat eksogen murni dan tersedia penuh hingga H+34: harmonik musiman (`sin/cos DOY` orde 1–2), **harmonik pasang surut astronomis deterministik (`TidalHarmonicModel`)** untuk konstituen `Msf` (14,77 hari), `Mm` (27,55 hari), `Ssa` (182,6 hari), dan `Sa` (365,25 hari), variabel atmosfer terkalibrasi, *Vapor Pressure Deficit* (VPD), *Temperature-Humidity Index* (THI), kinetika Arrhenius, proksi DO saturasi, serta akumulasi curah hujan DAS tertimbang 3, 7, dan 14 hari (didahului konteks historis 14 hari AWS saat inferensi operasional).")
    p("")
    p("### 3.3 Pemodelan Respon Kuantil, Split Conformal, dan Pooled Transfer AWQ3")
    p("Modul `core/response_model.py` melatih tiga model kuantil independen (**P10, P50, P90**) berbasis `LGBMRegressor(objective='quantile')` terregularisasi kuat (`n_estimators=120`, `num_leaves=11`, `max_depth=4`, `reg_alpha=1,0`, `reg_lambda=5,0`). Ketidakpastian musiman dikalibrasi melalui **Block Out-of-Fold Split Conformal Calibration** guna memperlebar margin `P10–P90` secara objektif. Khusus untuk **AWQ3** yang memiliki seri observasi lebih pendek (133 hari vs 390 hari AWQ1 dan 296 hari AWQ2), diterapkan **`Pooled_LightGBM_Quantile`** (*station-pooled transfer learning*) yang memanfaatkan basis sampel lintas stasiun disertai penyesuaian *offset* dan skala lokal, diikuti pengurutan kuantil monotonik (`P10 <= P50 <= P90`) dan *physical clipping*.")
    p("")
    p("### 3.4 Skema Seamless Blending (H1–H10 ke H11–H34) dan Agregasi Periode")
    p("Pada tahap inferensi, keluaran 3 GCM (`ECMWF`, `JMA`, `KMA`) disambungkan secara mulus dengan prakiraan 10-hari `AWQM_FORECAST_SYSTEM` berdasarkan keselarasan `Valid_Date`: **H1–H7** menggunakan 100% prakiraan 10-hari (dengan *fallback* otomatis `s2s_only_fallback` jika tanggal tidak tumpang tindih), **H8–H10** menerapkan transisi bobot linier (75/25, 50/50, 25/75), dan **H11–H34** murni menggunakan model S2S multi-GCM. Distribusi harian kemudian diagregasi oleh `PeriodAggregator` menjadi **5 bin Mingguan (`W1`–`W5`)** dan **3 bin Dasarian (`D1`–`D3`)** beserta probabilitas 4 tingkat status (`Normal`, `Waspada`, `Siaga`, `Awas/Kritis`).")
    p("")

    p("## 4. Hasil Evaluasi Retrospektif (Backtest) 28 Parameter")
    p("")
    p(f"Evaluasi retrospektif dilakukan secara kronologis pada 25% ekor data terakhir tiap stasiun (`AWQ1`: 98 hari uji; `AWQ2`: 74 hari uji; `AWQ3`: 33 hari uji) terhadap baseline **Klimatologi Bulanan** (`models/model_skill_registry.json`, `{updated_at}`). Sebanyak **{n_pos_w}/{n_total} parameter** mencatat *Weekly MAE Skill* positif, **{n_pos_d}/{n_total} parameter** mencatat *Dasarian MAE Skill* positif, dan **{n_pos_bss}/{n_total} parameter** mencatat *Brier Skill Score (BSS)* positif untuk deteksi pelampauan ambang, dengan rerata cakupan interval `P10–P90` sebesar **{mean_cov:.1f}%** (Gambar 2).")
    p("")
    p("![Gambar 2: Evaluasi backtest retrospektif seluruh 28 parameter dari model_skill_registry.json: (a) Dasarian MAE Skill Score terhadap klimatologi bulanan (16/28 parameter bernilai positif); (b) cakupan aktual interval kuantil P10-P90 pasca-Split Conformal Calibration dibandingkan target nominal 80% per Tier prediktabilitas.](docs/figures/fig2_awqm_s2s_skill_registry.png)")
    p("")
    p("| Stasiun | Variabel | Tier | Engine | Daily MAE (Mod/Clim) | Weekly Skill | Dasarian Skill | BSS | Cov P10-P90 | Confidence |")
    p("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in reg_df.iterrows():
        t_short = "T1" if "1" in str(r["tier"]) else ("T2" if "2" in str(r["tier"]) else "T3")
        eng = "Pooled-LGBM" if "Pooled" in str(r["engine"]) else "LGBM-Q"
        p(
            f"| {r['station']} | {r['variable']} | `{t_short}` | {eng} | "
            f"{r['daily_mae_model']:.2f} / {r['daily_mae_clim']:.2f} | {r['weekly_mae_skill']:+.3f} | "
            f"**{r['dasarian_mae_skill']:+.3f}** | {r['brier_skill_score']:+.3f} | {r['coverage_p10_p90']*100:.1f}% | {r['skill_confidence']} |"
        )
    p("")
    p("> **Catatan Transparansi Ilmiah**: Variabel dengan pergeseran distribusi lokal pada ekor data uji (misalnya `AWQ2 Turbidity` dan dinamika lokal cepat `pH`) menghasilkan *MAE Skill* negatif dan secara otomatis diberi label `Skill_Confidence = Low` pada luaran operasional, sehingga keputusan lapangan diarahkan pada selubung probabilistik `P10–P90` dan konsensus multi-GCM. Akumulasi histori observasi lintas musim penuh (>= 2 tahun) akan meningkatkan *skill* secara bertahap pada siklus pelatihan ulang berikutnya.")
    p("")

    p("## 5. Snapshot Outlook Operasional 34 Hari dan EWS Probabilistik Multi-Sektor (v2.0.0)")
    p("")
    init_dt = ews_json.get("s2s_init_date", ews_json.get("init_date", "2026-10-24"))
    gen_at = ews_json.get("generated_at", "2026-12-06 07:45:00")
    agree = ews_json.get("gcm_consensus_score_pct", ews_json.get("multi_gcm_agreement_mean_pct", 93.6))
    overall = ews_json.get("overall_s2s_outlook_status", ews_json.get("overall_34day_status", "SIAGA"))
    ews_mode = ews_json.get("ews_mode", "S2S_CLIMATE_TIDAL_PHYSICS")
    p(f"Keluaran operasional terkini pada **`CIS_Pekalongan/Output/WaterQuality_S2S/`** (inisialisasi `{init_dt}`, dibangkitkan `{gen_at}` WIB, mode EWS **`{ews_mode}`**, `awq_ml_used_for_alerts: false`) menunjukkan tingkat kesepakatan antar-GCM (*multi-GCM agreement*) rata-rata sebesar **{agree:.1f}%** dengan status risiko puncak 34 hari **{overall}** (Gambar 3).")
    p("")
    p("> **Pembaruan Metodologi EWS S2S v2.0.0 (Terlepas dari Model ML Kuantil AWQ)**: Mengingat sejumlah variabel ML kuantil S2S masih berlabel `Skill_Confidence = Low`, mesin `ews/ews_s2s_engine.py` v2.0.0 secara *default* (`use_awq_ml=False`) menghitung probabilitas 9 skenario risiko (`S1`–`S9`) langsung dari **iklim S2S Multi-GCM 1 km terkalibrasi** (menggunakan probabilitas hujan tertimbang DAS `watershed_west_prob_ge20/50`), **harmonik pasang surut astronomis**, **jangkar observasi real-time Hari-0 tervalidasi QA/QC** (`realtime_anchor_health`), serta aturan fisika empiris. Trayektori kuantil ML (`AWQ_S2S_DAILY/WEEKLY/DASARIAN_OUTLOOK_latest.*`) tetap diekspor sebagai referensi probabilistik eksperimental, dan mode *legacy* tetap tersedia melalui flag `--use-awq-ml`.")
    p("")
    p("![Gambar 3: Keluaran operasional 34 hari terkini dari Output/WaterQuality_S2S/: (a) grafik kipas probabilistik P10-P50-P90 DO AWQ1 terhadap klimatologi bulanan dan zona hipoksia; (b) outlook probabilistik Salinitas AWQ1 vs AWQ3; (c) peta panas probabilitas Siaga/Awas 9 skenario EWS pada W1-W5; serta (d) akumulasi hujan DAS barat dan estimasi anggaran logistik solar kincir dan kapur dolomit P50/P90.](docs/figures/fig3_awqm_s2s_outlook_34d_and_risk.png)")
    p("")
    p("### 5.1 Ringkasan Matriks Risiko Probabilistik Mingguan (`W1`–`W5`)")
    p("| Bin | Periode Tanggal | Hujan Barat (mm) | P(>=20mm) | Spring Tide | DO AWQ1 P50 | S1 Hipoksia | S5 Intrusi Padi | S9 Banjir Majemuk | Solar P50/P90 (L/Ha) | Dolomit P50/P90 (kg/Ha) |")
    p("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in wmat.iterrows():
        per = f"{str(r['Start_Date'])[5:]}..{str(r['End_Date'])[5:]}"
        p(
            f"| **{r['Period_Bin']}** | {per} | {r['Watershed_Rain_West_Sum_mm']:.1f} | {r['Prob_Heavy_Rain_AnyDay_ge20mm']*100:.0f}% | "
            f"{r['Spring_Tide_Peak_Index']:+.2f} | {r['AWQ1_DO_P50_mgL']:.2f} | {r['S1_DO_Hypoxia_Prob_SiagaPlus']*100:.0f}% | "
            f"{r['S5_Paddy_Salinity_Prob_SiagaPlus']*100:.0f}% | {r['S9_Compound_Flooding_Prob_SiagaPlus']*100:.0f}% | "
            f"{r['Expected_Solar_Fuel_L_per_Ha_P50']:.1f}/{r['Expected_Solar_Fuel_L_per_Ha_P90']:.1f} | "
            f"{r['Expected_Dolomite_kg_per_Ha_P50']:.0f}/{r['Expected_Dolomite_kg_per_Ha_P90']:.0f} |"
        )
    p("")

    p("## 6. Panduan Eksekusi Operasional, Retraining, dan Katalog Artefak")
    p("")
    p("```bash")
    p("# 1. Audit kesehatan subsistem AWQM_S2S_SYSTEM & konektor terpusat")
    p("\"$PYTHON_BIN\" \"$CIS_ROOT/AWQM_S2S_SYSTEM/master_orchestrator.py\" --check-health")
    p("")
    p("# 2. Eksekusi operasional harian / mingguan (Seamless Blending + W1-W5 / D1-D3 + EWS)")
    p("\"$PYTHON_BIN\" \"$CIS_ROOT/AWQM_S2S_SYSTEM/master_orchestrator.py\" --daily-run")
    p("")
    p("# 2b. Eksekusi mandiri EWS S2S v2.0.0 (Iklim S2S 1km + Pasut Astronomis + Jangkar Real-Time)")
    p("\"$PYTHON_BIN\" \"$CIS_ROOT/AWQM_S2S_SYSTEM/ews/ews_s2s_engine.py\"")
    p("")
    p("# 3. Retraining penuh 28 model kuantil, 32 kalibrator, dan backtest retrospektif")
    p("\"$PYTHON_BIN\" \"$CIS_ROOT/AWQM_S2S_SYSTEM/master_orchestrator.py\" --stage all")
    p("")
    p("# 4. Verifikasi keluaran produksi terbaru pada direktori terpusat")
    p("ls -lh \"$CIS_ROOT/Output/WaterQuality_S2S/\"*_latest.*")
    p("```")
    p("")
    p("| Komponen / Artefak | Lokasi Direktori | Keterangan Operasional |")
    p("| :--- | :--- | :--- |")
    p("| **Master Orchestrator & Konfigurasi** | `AWQM_S2S_SYSTEM/{master_orchestrator.py, config_s2s.py}` | Pengendali 5 tahap & pemetaan jalur terpusat `Output/` |")
    p("| **Konektor Hulu** | `AWQM_S2S_SYSTEM/connectors/` | Membaca `Output/Weather_S2S/` & `Output/WaterQuality_Forecast/` |")
    p("| **Inti Pemodelan & Blending** | `AWQM_S2S_SYSTEM/core/` | Kalibrator, harmonik pasut, kuantil LightGBM, *seamless blender* |")
    p("| **Mesin EWS Probabilistik** | `AWQM_S2S_SYSTEM/ews/ews_s2s_engine.py` | EWS v2.0.0 (`S2S_CLIMATE_TIDAL_PHYSICS`) 9 skenario `W1–W5`/`D1–D3` & logistik P50/P90 |")
    p("| **Artefak Model & Registry** | `AWQM_S2S_SYSTEM/models/` | 28 model `.joblib`, 32 kalibrator, & `model_skill_registry.json` |")
    p("| **Output Produksi Terpusat** | `CIS_Pekalongan/Output/WaterQuality_S2S/` | `AWQ_S2S_*_latest.{csv,parquet}` & `EWS_S2S_*_latest.{csv,json}` |")
    p("")

    md_text = "\n".join(lines)
    hdr_lbl = "CIS Pekalongan — Dokumentasi Komprehensif AWQM_S2S_SYSTEM (Outlook 1–34 Hari)"
    markdown_to_docx(md_text, OUT_DOCX, doc_title="Dokumentasi Komprehensif AWQM_S2S_SYSTEM (Outlook 1-34 Hari)", header_label=hdr_lbl, image_base_dir=BASE_DIR)
    markdown_to_pdf(md_text, OUT_PDF, header_label=hdr_lbl, image_base_dir=BASE_DIR)

    print(f"SUCCESS DOCX -> {OUT_DOCX} ({OUT_DOCX.stat().st_size / (1024*1024):.2f} MB)")
    print(f"SUCCESS PDF  -> {OUT_PDF} ({OUT_PDF.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
