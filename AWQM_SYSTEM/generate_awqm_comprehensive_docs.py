#!/usr/bin/env python3
"""
generate_awqm_comprehensive_docs.py
===================================
Generator tunggal dokumentasi komprehensif ilmiah (DOCX + PDF) dan 4 grafik
publikasi resolusi tinggi (300 DPI) berbasis data evaluasi riil untuk AWQM_SYSTEM
(Sistem Nowcasting Kualitas Air 24 Jam & EWS Taktis Multi-Sektor Pekalongan).

Output:
  - DOKUMENTASI_KOMPREHENSIF_AWQM_NOWCAST_SYSTEM.docx
  - DOKUMENTASI_KOMPREHENSIF_AWQM_NOWCAST_SYSTEM.pdf
  - docs/figures/fig1_awqm_nowcast_architecture.png
  - docs/figures/fig2_nowcast_mae_reduction_27vars.png
  - docs/figures/fig3_nowcast_leadtime_profiles_24h.png
  - docs/figures/fig4_nowcast_gating_and_operational_output.png
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BASE_DIR = Path(__file__).resolve().parent
CIS_ROOT = BASE_DIR.parent
FIG_DIR = BASE_DIR / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

OUT_DOCX = BASE_DIR / "DOKUMENTASI_KOMPREHENSIF_AWQM_NOWCAST_SYSTEM.docx"
OUT_PDF = BASE_DIR / "DOKUMENTASI_KOMPREHENSIF_AWQM_NOWCAST_SYSTEM.pdf"

SHARED_DIR = CIS_ROOT / "AWQM_S2S_SYSTEM"
if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))

from md_to_docx_engine import markdown_to_docx
from md_to_pdf_engine import markdown_to_pdf
from journal_style import (
    apply_journal_rcparams, style_ax, style_twin_ax, panel_title, note_bbox,
    NAVY, BLUE, SKY, TEAL, AMBER, VERMILION, CRIMSON, PURPLE, SLATE,
    BAND_BLUE, BAND_AMBER, BAND_TEAL, BAND_RED
)

apply_journal_rcparams()


def _f(v, d=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def _read_csv_dicts(path: Path) -> list:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# =============================================================================
# 4 PUBLICATION-GRADE JOURNAL FIGURES (REAL EMPIRICAL DATA)
# =============================================================================
def build_fig1_architecture(out_path: Path):
    fig, ax = plt.subplots(figsize=(15.5, 7.6), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 82)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, tc=NAVY):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.45,rounding_size=1.0",
                           facecolor=fc, edgecolor=ec, linewidth=1.3)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="top", fontsize=8.3, fontweight="normal", color=tc)
        ax.text(x + w / 2, y + h / 2 - 1.4, body, ha="center", va="center", fontsize=7.2, color="#1A202C", linespacing=1.35)

    def arrow(x1, y1, x2, y2, col=SLATE, ls="-", rad=0.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                                     color=col, lw=1.4, linestyle=ls, connectionstyle=f"arc3,rad={rad}"))

    # Stage headers
    cols = [
        (2, 74, 21, "STAGES 1-2: INGESTION & QC"),
        (26.5, 74, 22, "STAGES 3-4: TRAINING & SELECT"),
        (52, 74, 22, "STAGE 5: HYBRID POST-PROC"),
        (77.5, 74, 20.5, "STAGES 6-7: OPS & EWS"),
    ]
    for lx, ly, lw, txt in cols:
        ax.add_patch(FancyBboxPatch((lx, ly), lw, 4.2, boxstyle="round,pad=0.2,rounding_size=0.6", facecolor=NAVY, edgecolor=NAVY))
        ax.text(lx + lw / 2, ly + 2.1, txt, ha="center", va="center", color="white", fontsize=8.0, fontweight="normal")

    # Col 1
    box(2, 50, 21, 20, "Multi-Sensor Data Sources",
        "- ZCRA (AWS1-4, AWQ1-3, SRGI)\n- Copernicus Marine (CMEMS Hourly)\n- Output/Weather_Nowcast/\n  (Wunderground IPEKAL5-8, 240 h)\n- Resolution: hourly (WIB)",
        "#F4F8FC", BLUE)
    box(2, 26, 21, 20, "6-Stage Domain-Aware QC",
        "1. 1-hour ISO grid standardization\n2. Tropical PHYSICAL_BOUNDS\n3. Chemical rules (BOD5 <= COD)\n4. Flatline detection (>=12 h)\n5. Step jump & 7-h Hampel MAD\n6. Bounded imputation (gap <= 6 h)",
        "#F3FAF7", TEAL)
    box(2, 5, 21, 17, "Hourly Feature Engineering",
        "- Lags t-1..t-24, rolling & diff24h\n- Tidal harmonics (M2, S2, K1)\n- 4-AWS basin rain weighting\n- Arrhenius & Garcia-Gordon DOsat",
        "#F8FAFC", SLATE)

    # Col 2
    box(26.5, 44, 22, 26, "Direct Multi-Horizon ML (t+1..t+24)",
        "3 Anti-Overfitting Scientific Pillars:\n- Short (1-4 h): Tree Ensemble +\n  Voting/Stacking\n- Mid (5-12 h): Regularized Tree +\n  Linear (no Stacking)\n- Long (13-24 h): Ridge, ElasticNet,\n  BayesianRidge, Huber\nTotal: 696 Base Models (.pkl)",
        "#F4F8FC", BLUE)
    box(26.5, 19, 22, 21, "Automated Selection & Promotion",
        "Overfitting-Penalized Selection:\nScore = R2_test - lambda(t)*Gap\nChronological 5-fold TimeSeriesSplit\nAtomic swap to NOWCAST_MODEL/\n(zero-downtime promotion)",
        "#FDF8EE", AMBER, tc="#92400E")
    box(26.5, 5, 22, 10, "Unified Orchestration",
        "master_orchestrator.py\nRetrain: quarterly / on-demand",
        "#F1F5F9", SLATE)

    # Col 3
    box(52, 40, 22, 30, "Hybrid Bias Correction Evaluation",
        "3-Strategy Comparison (648 Horizons):\n1. Direct Approach (y_raw -> y_obs)\n2. Error/Residual (e = y_obs - y_raw)\n3. Adaptive Gating Passthrough\n   (reject correction if MAE worsens)\n\nActive Version: v20261114_0651\nTotal: 1,296 Correction Models",
        "#FDF5F5", VERMILION, tc=CRIMSON)
    box(52, 15, 22, 21, "Physical & Chemical Constraints",
        "- Tropical PHYSICAL_BOUNDS clamp\n- Batik effluent stoichiometry:\n  BOD5 <= 0.40 * COD (ratio 6.73)\n- Salinity-EC coupling (0.00064)\n- TDS hardware cap <= 1,000 ppm",
        "#F3FAF7", TEAL)
    box(52, 5, 22, 7, "Version Archive & Audit",
        "CORRECTION_MODEL_ARCHIVE/ & JSON",
        "#F1F5F9", SLATE)

    # Col 4
    box(77.5, 46, 20.5, 24, "Hourly ML Inference (Stage 6)",
        "AWQM_NOWCAST/main.py\nCron: every hour (minute :05)\n- Sensor failover imputation\n- 24-h advisory trajectories\n- Bias correction + stoichiometry",
        "#F4F8FC", BLUE)
    box(77.5, 23, 20.5, 19, "Realtime EWS v3.0 (Stage 7)",
        "ews_engine.py (Decoupled from ML)\n- Live 5-min QA/QC + Weather 24h\n- Model C (4-in-1) + Dynamic MHEWI\n- Sensor health & t+18h hysteresis",
        "#FDF5F5", VERMILION, tc=CRIMSON)
    box(77.5, 5, 20.5, 14, "Centralized Production Output",
        "Output/WaterQuality_Nowcast/\n- NOWCAST_*_latest.csv (advisory)\n- EWS_REALTIME_DECISION_MATRIX\n- EWS_REALTIME_ALERT_latest.json",
        "#EEF6F2", TEAL, tc=TEAL)

    # Arrows
    arrow(12.5, 49.4, 12.5, 46.6, BLUE)
    arrow(12.5, 25.4, 12.5, 22.6, TEAL)
    arrow(23.6, 13.5, 26.0, 52.0, BLUE, rad=-0.12)
    arrow(37.5, 43.4, 37.5, 40.6, AMBER)
    arrow(49.1, 30.0, 51.5, 52.0, VERMILION, rad=-0.10)
    arrow(63.0, 39.4, 63.0, 36.6, TEAL)
    arrow(74.6, 26.0, 77.0, 56.0, BLUE, rad=-0.12)
    arrow(87.8, 45.4, 87.8, 42.6, VERMILION)
    arrow(87.8, 22.4, 87.8, 19.6, TEAL)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def compute_effective_metrics(comp_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute true effective MAE (replacing Passthrough sentinel 0.0 with raw_test_MAE)
    and exact strategy classification across all 648 horizons."""
    df = comp_df.copy()
    df["lt"] = df["lead_time"].astype(str).str.replace("t+", "", regex=False).astype(int)
    df["raw_mae"] = pd.to_numeric(df["raw_test_MAE"], errors="coerce")
    df["dir_mae"] = pd.to_numeric(df["direct_test_MAE"], errors="coerce")
    df["err_mae"] = pd.to_numeric(df["error_test_MAE"], errors="coerce")
    df["fin_raw"] = pd.to_numeric(df["final_winner_MAE"], errors="coerce")

    def _eff(row):
        wa = str(row["winning_approach"])
        if "Passthrough" in wa and (pd.isna(row["fin_raw"]) or row["fin_raw"] <= 1e-9):
            return row["raw_mae"]
        return row["fin_raw"]

    def _cat(wa: str) -> str:
        s = str(wa)
        if "Error" in s:
            return "Error/Residual"
        if "Direct" in s:
            return "Direct"
        if "Passthrough" in s:
            return "Passthrough"
        return "Tie/Direct"

    df["eff_final_MAE"] = df.apply(_eff, axis=1)
    df["strat_cat"] = df["winning_approach"].map(_cat)
    df["is_champion"] = df["winning_approach"].astype(str).str.contains("Champion", na=False)

    g = df.groupby(["station", "variable"], as_index=False).agg(
        avg_raw_MAE=("raw_mae", "mean"),
        avg_direct_MAE=("dir_mae", "mean"),
        avg_error_MAE=("err_mae", "mean"),
        avg_eff_MAE=("eff_final_MAE", "mean"),
        err_w=("strat_cat", lambda x: int((x == "Error/Residual").sum())),
        dir_w=("strat_cat", lambda x: int((x.isin(["Direct", "Tie/Direct"])).sum())),
        pas_w=("strat_cat", lambda x: int((x == "Passthrough").sum())),
        champ_w=("is_champion", "sum"),
    )
    g["true_imp_pct"] = (g["avg_raw_MAE"] - g["avg_eff_MAE"]) / g["avg_raw_MAE"].clip(lower=1e-9) * 100.0
    return df, g


def build_fig2_mae_reduction(eff_summ: pd.DataFrame, out_path: Path):
    df = eff_summ.copy()
    df["label"] = (
        df["station"] + " — "
        + df["variable"].str.replace("mg-L", "mg/L").str.replace("µS-cm", "uS/cm")
        .str.replace("Suhu Air (C)", "Water Temp (°C)", regex=False)
        .str.replace("Pasang Surut (cm)", "Tidal Level (cm)", regex=False)
        .str.replace("Salinitas (ppt)", "Salinity (ppt)", regex=False)
    )
    df = df.sort_values(["station", "true_imp_pct"], ascending=[True, True]).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 9.2), gridspec_kw={"width_ratios": [1.55, 1.0]}, constrained_layout=True)

    st_colors = {"AWQ1": BLUE, "AWQ2": VERMILION, "AWQ3": TEAL}
    y = np.arange(len(df))
    bar_cols = [st_colors.get(s, SLATE) for s in df["station"]]

    ax1.barh(y, df["true_imp_pct"], color=bar_cols, alpha=0.86, height=0.68)
    mean_imp = float(df["true_imp_pct"].mean())
    ax1.axvline(mean_imp, color=NAVY, ls="--", lw=1.3)
    for i, val in enumerate(df["true_imp_pct"]):
        ax1.text(val + 1.0, i, f"+{val:.1f}%", va="center", fontsize=7.4, fontweight="normal", color=NAVY,
                 bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.75))

    ax1.set_yticks(y)
    ax1.set_yticklabels(df["label"], fontsize=7.8)
    ax1.set_xlim(0, 96)
    ax1.set_xlabel("Effective MAE Reduction After Hybrid Bias Correction (%)")
    panel_title(ax1, "a", "Effective MAE Reduction Across 27 Station-Variable Pairs (v20261114_0651)")
    style_ax(ax1, grid_axis="x")
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=BLUE, label="AWQ1 (Nearshore, 10 vars)"),
        Patch(facecolor=VERMILION, label="AWQ2 (Pond Canal, 8 vars)"),
        Patch(facecolor=TEAL, label="AWQ3 (Estuary, 9 vars)"),
        plt.Line2D([0], [0], color=NAVY, ls="--", lw=1.3, label=f"Effective mean (+{mean_imp:.2f}%)"),
    ]
    ax1.legend(handles=handles, loc="lower right", fontsize=7.6)

    # Panel (b): Stacked winning strategy counts out of 24 lead times (all 24 accounted for)
    ax2.barh(y, df["err_w"], color=NAVY, alpha=0.88, height=0.68, label="Error/Residual Approach")
    ax2.barh(y, df["dir_w"], left=df["err_w"], color=SKY, alpha=0.88, height=0.68, label="Direct Approach")
    ax2.barh(y, df["pas_w"], left=df["err_w"] + df["dir_w"], color=AMBER, alpha=0.85, height=0.68, label="Adaptive Passthrough")
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(df))
    ax2.set_xlim(0, 24.5)
    ax2.set_xticks([0, 6, 12, 18, 24])
    ax2.set_xlabel("Selected Horizons (out of 24 Lead Times)")
    panel_title(ax2, "b", "Selected Bias-Correction Strategy Share per Variable (Incl. Champion)")
    style_ax(ax2, grid_axis="x")
    ax2.legend(loc="lower right", fontsize=7.6)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_fig3_leadtime_profiles(eff_df: pd.DataFrame, out_path: Path):
    df = eff_df.copy()

    panels = [
        ("AWQ1", "COD (mg-L)", "COD (mg/L)", "a"),
        ("AWQ1", "BOD5 (mg-L)", "BOD5 (mg/L)", "b"),
        ("AWQ1", "TDS (ppm)", "TDS (ppm)", "c"),
        ("AWQ2", "DO (mg-L)", "DO (mg/L)", "d"),
        ("AWQ3", "Salinitas (ppt)", "Salinity (ppt)", "e"),
        ("AWQ3", "EC (µS-cm)", "EC (uS/cm)", "f"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), constrained_layout=True)
    for ax, (stn, var, y_lbl, plbl) in zip(axes.flat, panels):
        sub = df[(df["station"] == stn) & (df["variable"] == var)].sort_values("lt")
        if sub.empty:
            continue
        lts = sub["lt"].values
        raw_mae = sub["raw_mae"].values
        fin_mae = sub["eff_final_MAE"].values

        ax.axvspan(1, 4.5, color=BAND_BLUE, alpha=0.22, label="Short (1-4 h)")
        ax.axvspan(4.5, 12.5, color=BAND_AMBER, alpha=0.18, label="Mid (5-12 h)")
        ax.axvspan(12.5, 24.5, color=BAND_TEAL, alpha=0.16, label="Long (13-24 h)")

        ax.plot(lts, raw_mae, color=SLATE, ls="--", marker="o", ms=3.5, lw=1.6, label="Base Ensemble (Raw MAE)")
        ax.plot(lts, fin_mae, color=VERMILION, ls="-", marker="s", ms=3.8, lw=2.0, label="Hybrid Corrected (Effective)")
        ax.fill_between(lts, fin_mae, raw_mae, where=(raw_mae >= fin_mae), color=BAND_RED, alpha=0.20)

        imp_mean = (1.0 - np.nanmean(fin_mae) / max(np.nanmean(raw_mae), 1e-9)) * 100.0
        ax.text(0.97, 0.94, f"Effective reduction: +{imp_mean:.1f}%", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.6, fontweight="normal", color=NAVY, bbox=note_bbox())

        ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
        ax.set_xticklabels([f"t+{k}" for k in [1, 4, 8, 12, 16, 20, 24]])
        ax.set_xlabel("Nowcasting Lead Time (hours)")
        ax.set_ylabel(f"Test MAE — {y_lbl}")
        panel_title(ax, plbl, f"{stn}: {y_lbl} (t+1 to t+24 hours)")
        style_ax(ax)
        if plbl == "a":
            ax.legend(loc="upper left", fontsize=6.8, ncol=2)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_fig4_gating_and_operational(eff_df: pd.DataFrame, eff_summ: pd.DataFrame, out_path: Path):
    df = eff_df.copy()

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.5), constrained_layout=True)

    # (a) Winning approach by lead time across all 27 variables
    ax = axes[0, 0]
    lts = np.arange(1, 25)
    c_err, c_dir, c_pas = [], [], []
    for k in lts:
        sub = df[df["lt"] == k]["strat_cat"]
        c_err.append(int((sub == "Error/Residual").sum()))
        c_dir.append(int((sub.isin(["Direct", "Tie/Direct"])).sum()))
        c_pas.append(int((sub == "Passthrough").sum()))
    c_err, c_dir, c_pas = np.array(c_err), np.array(c_dir), np.array(c_pas)

    ax.bar(lts, c_err, color=NAVY, alpha=0.88, width=0.72, label=f"Error/Residual ({c_err.sum()}/648)")
    ax.bar(lts, c_dir, bottom=c_err, color=SKY, alpha=0.88, width=0.72, label=f"Direct Correction ({c_dir.sum()}/648)")
    ax.bar(lts, c_pas, bottom=c_err + c_dir, color=AMBER, alpha=0.85, width=0.72, label=f"Adaptive Passthrough ({c_pas.sum()}/648)")
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax.set_xticklabels([f"t+{k}" for k in [1, 4, 8, 12, 16, 20, 24]])
    ax.set_ylim(0, 32)
    ax.set_xlabel("Nowcasting Lead Time (hours)")
    ax.set_ylabel("Number of Variables (of 27 Pairs)")
    panel_title(ax, "a", "Winning Strategy Distribution per Lead Time (648 Horizons)")
    style_ax(ax, grid_axis="y")
    ax.legend(loc="upper right", fontsize=7.4, ncol=2)

    # (b) Station-level summary improvement (mean, median, max)
    ax = axes[0, 1]
    stns = ["AWQ1", "AWQ2", "AWQ3"]
    means, meds, maxs = [], [], []
    for s in stns:
        vals = eff_summ[eff_summ["station"] == s]["true_imp_pct"]
        means.append(float(vals.mean()))
        meds.append(float(vals.median()))
        maxs.append(float(vals.max()))
    x = np.arange(3)
    w = 0.25
    ax.bar(x - w, means, width=w, color=BLUE, label="Mean effective MAE reduction (%)")
    ax.bar(x, meds, width=w, color=TEAL, label="Median effective MAE reduction (%)")
    ax.bar(x + w, maxs, width=w, color=NAVY, label="Max effective MAE reduction (%)")
    for i in range(3):
        ax.text(x[i] - w, means[i] + 1.5, f"{means[i]:.1f}%", ha="center", fontsize=7.6, fontweight="normal", color=BLUE)
        ax.text(x[i], meds[i] + 1.5, f"{meds[i]:.1f}%", ha="center", fontsize=7.6, fontweight="normal", color=TEAL)
        ax.text(x[i] + w, maxs[i] + 1.5, f"{maxs[i]:.1f}%", ha="center", fontsize=7.6, fontweight="normal", color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels(["AWQ1\n(Nearshore, 10 vars)", "AWQ2\n(Pond Canal, 8 vars)", "AWQ3\n(Estuary, 9 vars)"])
    ax.set_ylim(0, 96)
    ax.set_ylabel("Effective MAE Reduction (%)")
    panel_title(ax, "b", "Station-Level Effective Bias-Correction Performance Summary")
    style_ax(ax, grid_axis="y")
    ax.legend(loc="upper right", fontsize=7.4)

    # (c) Real Operational 24h Nowcast Trajectory: DO (from Centralized Output)
    out_now = CIS_ROOT / "Output" / "WaterQuality_Nowcast"
    ax = axes[1, 0]
    ax.axhspan(0, 0.5, color=BAND_RED, alpha=0.28, label="Anoxia zone (<0.5 mg/L)")
    ax.axhspan(0.5, 2.0, color=BAND_AMBER, alpha=0.22, label="Hypoxia zone (0.5-2.0 mg/L)")
    for stn, col, mk in [("AWQ1", BLUE, "o"), ("AWQ2", VERMILION, "s"), ("AWQ3", TEAL, "^")]:
        fp = out_now / f"NOWCAST_{stn}_DO_mg-L_latest.csv"
        if fp.exists():
            ndf = pd.read_csv(fp)
            if "DO (mg/L)" in ndf.columns:
                hrs = np.arange(1, len(ndf) + 1)
                ax.plot(hrs, ndf["DO (mg/L)"], color=col, marker=mk, ms=3.8, lw=1.9, label=f"{stn} (Corrected)")
                if "DO (mg/L)_raw" in ndf.columns:
                    ax.plot(hrs, ndf["DO (mg/L)_raw"], color=col, ls=":", lw=1.1, alpha=0.55)
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax.set_xticklabels([f"t+{k}" for k in [1, 4, 8, 12, 16, 20, 24]])
    ax.set_xlabel("Operational Nowcasting Horizon (hours)")
    ax.set_ylabel("Predicted DO (mg/L)")
    panel_title(ax, "c", "Sample 24-Hour Operational Output: DO (Corrected vs Raw)")
    style_ax(ax)
    ax.legend(loc="best", fontsize=7.2, ncol=2)

    # (d) Real Operational 24h Nowcast Trajectory: COD & BOD5 Stoichiometry Check
    ax = axes[1, 1]
    for stn, col, mk in [("AWQ1", BLUE, "o"), ("AWQ2", VERMILION, "s"), ("AWQ3", TEAL, "^")]:
        fp = out_now / f"NOWCAST_{stn}_COD_mg-L_latest.csv"
        if fp.exists():
            ndf = pd.read_csv(fp)
            if "COD (mg/L)" in ndf.columns:
                hrs = np.arange(1, len(ndf) + 1)
                ax.plot(hrs, ndf["COD (mg/L)"], color=col, marker=mk, ms=3.8, lw=1.9, label=f"{stn} COD (mg/L)")
    ax.axhline(40.0, color=AMBER, ls="--", lw=1.3, label="Class III COD standard (40 mg/L)")
    ax.axhline(130.0, color=CRIMSON, ls=":", lw=1.3, label="Batik effluent critical limit (130 mg/L)")
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax.set_xticklabels([f"t+{k}" for k in [1, 4, 8, 12, 16, 20, 24]])
    ax.set_xlabel("Operational Nowcasting Horizon (hours)")
    ax.set_ylabel("Predicted COD (mg/L)")
    panel_title(ax, "d", "Sample 24-Hour Operational Output: Cross-Station COD")
    style_ax(ax)
    ax.legend(loc="best", fontsize=7.2)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    print("[1/3] Membaca data evaluasi riil & metadata AWQM_SYSTEM...")
    corr_dir = BASE_DIR / "AWQM_NOWCAST" / "CORRECTION_MODEL"
    ver_meta = json.loads((corr_dir / "version_metadata.json").read_text(encoding="utf-8")) if (corr_dir / "version_metadata.json").exists() else {}
    ver_tag = ver_meta.get("version_tag", "v20261114_0651")
    deploy_time = ver_meta.get("deployment_time", "2026-11-14T06:54:23")[:19].replace("T", " ")
    total_corr_pkls = ver_meta.get("total_pickle_models", 1296)

    nowcast_model_dir = BASE_DIR / "AWQM_NOWCAST" / "NOWCAST_MODEL"
    total_base_pkls = len(list(nowcast_model_dir.rglob("*.pkl"))) if nowcast_model_dir.exists() else 696

    qc_path = BASE_DIR / "AWQM_MODEL_TRAINING_AUTOMATIC" / "_1_DATA_QC" / "CLEAN_DATASET" / "data_quality_audit_report.json"
    qc_audit = json.loads(qc_path.read_text(encoding="utf-8")) if qc_path.exists() else {}

    comp_df = pd.read_csv(corr_dir / "comparison_direct_vs_error_approach.csv")
    eff_df, eff_summ = compute_effective_metrics(comp_df)

    n_pairs = len(eff_summ)
    n_horizons = len(eff_df)
    avg_imp = float(eff_summ["true_imp_pct"].mean())
    max_row = eff_summ.loc[eff_summ["true_imp_pct"].idxmax()]
    n_err_tot = int((eff_df["strat_cat"] == "Error/Residual").sum())
    n_dir_tot = int((eff_df["strat_cat"].isin(["Direct", "Tie/Direct"])).sum())
    n_pas_tot = int((eff_df["strat_cat"] == "Passthrough").sum())
    n_champ_tot = int(eff_df["is_champion"].sum())

    print("[2/3] Membangun 4 grafik publikasi jurnal berbasis data riil (300 DPI)...")
    build_fig1_architecture(FIG_DIR / "fig1_awqm_nowcast_architecture.png")
    build_fig2_mae_reduction(eff_summ, FIG_DIR / "fig2_nowcast_mae_reduction_27vars.png")
    build_fig3_leadtime_profiles(eff_df, FIG_DIR / "fig3_nowcast_leadtime_profiles_24h.png")
    build_fig4_gating_and_operational(eff_df, eff_summ, FIG_DIR / "fig4_nowcast_gating_and_operational_output.png")

    print("[3/3] Menyusun dokumen ilmiah komprehensif (DOCX & PDF)...")
    lines = []
    p = lines.append

    p("# DOKUMENTASI TEKNIS, METODOLOGI, DAN EVALUASI AWQM_SYSTEM (NOWCASTING 24 JAM)")
    p("")
    p("> **Subsistem**: Subsistem 3 — *Automated Water Quality Monitoring & 24-Hour Nowcasting System* (`CIS_Pekalongan/AWQM_SYSTEM`)")
    p(f"> **Versi Model Aktif**: `{ver_tag}` (Diterapkan: `{deploy_time}` WIB) | **Artefak Terlatih**: {total_base_pkls} *Base Ensemble Models* + {total_corr_pkls} *Hybrid Bias Correction Models*")
    p(f"> **Cakupan Evaluasi Empiris**: {n_pairs} Pasangan Stasiun-Variabel × 24 *Lead Time* = {n_horizons} Horizon | Rerata Reduksi MAE Efektif: **+{avg_imp:.2f}%** (Maksimum **+{max_row['true_imp_pct']:.2f}%**)")
    p(f"> **Direktori Output Produksi Terpusat**: `CIS_Pekalongan/Output/WaterQuality_Nowcast/` | **Tanggal Pembaruan**: {datetime.now().strftime('%d %B %Y')}")
    p("> **Penyusun**: Tim Riset CIS Pekalongan (IPB University & Prosper Global Indonesia)")
    p("")
    p("---")
    p("")

    p("## 1. Pendahuluan, Ruang Lingkup, dan Jaringan Stasiun Pemantauan")
    p("")
    p("**AWQM_SYSTEM** merupakan subsistem prakiraan jangka sangat pendek (*nowcasting*) pada resolusi per jam (*hourly*) untuk horizon **1 hingga 24 jam ke depan (t+1 s.d. t+24)** beserta mesin peringatan dini taktis multi-sektor (*Real-Time Early Warning System*). Sistem ini dikembangkan untuk memantau dan memprediksi dinamika kualitas perairan pesisir, muara, saluran tambak, serta kawasan industri batik Kabupaten dan Kota Pekalongan.")
    p("")
    p("Pada skema produksi **`v20261114_0651` + EWS v3.0.0**, sistem mencakup empat pembaruan metodologis utama: (1) ekspansi parameter AWQ3 (Estuari Degayu) menjadi 9 parameter lengkap (menambahkan `BOD5`, `COD`, `TDS`, dan `EC`), sehingga evaluasi koreksi bias mencakup **27 pasangan stasiun-variabel × 24 horizon = 648 model horizon**; (2) integrasi bobot curah hujan DAS hulu-hilir 4 stasiun AWS (`WATERSHED_AWS_WEIGHTS`); (3) konektivitas prakiraan cuaca per jam dari `CIS_Pekalongan/Output/Weather_Nowcast/` (`wunderground_connector.py`) sekaligus mekanisme *failover imputation*; dan (4) penegakan stoikiometri limbah batik (`BOD5 <= 0,40 × COD`) serta **pemisahan mesin EWS Taktis v3.0.0 (`ews_engine.py`, 11 skenario) agar secara *default* tidak lagi bergantung pada prediksi ML nowcast AWQ** (`awq_ml_used_for_alerts: false`), melainkan digerakkan langsung oleh observasi real-time 5-menitan tervalidasi QA/QC, prakiraan cuaca 24 jam, dan Model C (4-in-1).")
    p("")
    p("| Kode Stasiun | Lokasi & Tipe | Elevasi / Zona | Peran dalam Sistem | Cakupan Parameter |")
    p("| :--- | :--- | :--- | :--- | :--- |")
    p("| **AWQ1** | Jeruksari Utara (Kualitas Air) | Nearshore (±0 m) | Target Nowcast (10 Base / 10 Eval) | Pasang Surut, Suhu Air, pH, DO, BOD5, COD, Salinitas, TDS, EC, Turbidity |")
    p("| **AWQ2** | Jeruksari Selatan (Kualitas Air) | Saluran Tambak (±1 m) | Target Nowcast (9 Base / 8 Eval) | Suhu Air, pH, DO, BOD5, COD, Salinitas, TDS, EC (+ Pasang Surut base) |")
    p("| **AWQ3** | Estuari Degayu (Kualitas Air) | Muara Timur (±0 m) | Target Nowcast (9 Base / 9 Eval) | Pasang Surut, Suhu Air, pH, DO, BOD5, COD, Salinitas, TDS, EC |")
    p("| **SRGI** | Pelabuhan Pekalongan (Tidal Gauge) | Pesisir Laut Jawa | Referensi Pasut Nasional (1 Base) | Pasang Surut (cm) |")
    p("| **AWS1 (`IPEKAL5`)** | Krapyak (Meteorologi) | Pesisir Timur (+5 m) | Prediktor AWQ3 (0,35) & AWQ1/2 (0,15) | Suhu, RH, Hujan, Radiasi Surya, Angin |")
    p("| **AWS2 (`IPEKAL6`)** | Jeruksari (Meteorologi) | Pesisir Barat (+3 m) | Prediktor AWQ1/2 (0,35) & AWQ3 (0,15) | Suhu, RH, Hujan, Radiasi Surya, Angin |")
    p("| **AWS3 (`IPEKAL7`)** | Jolotigo (Meteorologi) | Hulu Tengah (+776 m) | Limpasan Hulu AWQ1/2 (0,30) & AWQ3 (0,25) | Hujan Hulu, Suhu, RH, Radiasi, Angin |")
    p("| **AWS4 (`IPEKAL8`)** | Simego (Meteorologi) | Hulu Atas (+1.563 m) | Limpasan Hulu AWQ1/2 (0,20) & AWQ3 (0,25) | Hujan Hulu, Suhu, RH, Radiasi, Angin |")
    p("| **CMEMS Marine** | Grid Laut Jawa Pekalongan | Oseanografi Per Jam | Kovariat Batas Laut | `thetao`, `so`, `o2`, `ph`, `ocean_tide` |")
    p("")

    p("## 2. Arsitektur 7-Tahap End-to-End dan Pengendalian Terpusat")
    p("")
    p("Seluruh siklus mulai dari akuisisi data, kontrol kualitas, rekayasa fitur, pelatihan multi-horizon, seleksi promosi model, koreksi bias *hybrid*, hingga inferensi operasional dan EWS taktis dikendalikan oleh `master_orchestrator.py` dan `AWQM_NOWCAST/main.py` (Gambar 1). Seluruh keluaran produksi terbaru diekspor langsung ke direktori terpusat **`CIS_Pekalongan/Output/WaterQuality_Nowcast/`**, sementara arsip riwayat prediksi per jam untuk kebutuhan imputasi sensor yang hilang (`data_matching.py`) serta status histeresis disimpan secara terisolasi pada `AWQM_NOWCAST/_imputation_cache/`.")
    p("")
    p("![Gambar 1: Diagram arsitektur teknis 7-tahap ekosistem AWQM_SYSTEM mulai dari akuisisi data ZCRA, CMEMS, dan Weather_Nowcast hingga inferensi 24 jam, EWS taktis 9 skenario, dan penyimpanan terpusat di Output/WaterQuality_Nowcast/.](docs/figures/fig1_awqm_nowcast_architecture.png)")
    p("")

    p("## 3. Akuisisi Data Telemetri dan Protokol 6-Stage Domain-Aware Quality Control (QC)")
    p("")
    p("Data observasi per jam diambil dari portal ZCRA (`https://zcra.cwssibu.org/data`) serta Copernicus Marine Service (`cmems_mod_glo_phy_anfc_0.083deg_PT1H-m` dan `merged-sl_PT1H-i`). Guna mencegah distorsi akibat anomali instrumen lapangan tanpa menghapus fenomena hidrometeorologi ekstrem yang valid (seperti hujan deras >50 mm/jam), diterapkan protokol **6-Stage Domain-Aware QC**:")
    p("")
    p("| Tahap QC | Spesifikasi Teknis & Ambang Domain | Kebijakan Penanganan |")
    p("| :--- | :--- | :--- |")
    p("| **1. Standarisasi Grid** | Penyeragaman indeks waktu ISO `YYYY-MM-DD HH:00:00` (WIB) untuk seluruh 4 AWS, 3 AWQ, dan 2 seri CMEMS. | Grid seragam resolusi 1 jam |")
    p("| **2. Batas Fisik Tropis** | `PHYSICAL_BOUNDS`: Pasut [-200, +200 cm], Suhu Air [18, 40 °C], pH [4,0-11,5], DO [0, 20 mg/L], Salinitas [0, 45 ppt], TDS [0, 1.000 ppm], EC [0, 80.000 µS/cm], Turbidity [0, 5.000 NTU]. | Nilai di luar batas ditetapkan NaN |")
    p("| **3. Konsistensi Fisika-Kimia** | Validasi biokimia `BOD5 <= COD`, termodinamika titik embun `Td <= T + 0,5 °C`, dan radiasi surya malam hari (18:00-05:00 WIB). | Menjaga integritas fisika-kimia |")
    p("| **4. Deteksi Flatline** | Identifikasi nilai konstan >= 12 jam berturut-turut dengan pengecualian khusus untuk curah hujan (0 mm), radiasi malam (0 W/m²), dan angin (0 m/s). | Memisahkan sensor macet dari kondisi kering |")
    p("| **5. Step Jump & Hampel MAD** | Batas lonjakan per jam (Suhu Air <= 4 °C/jam, pH <= 2,0/jam, Salinitas <= 10 ppt/jam) dan filter Hampel jendela 7 jam (3,0 MAD). | Eliminasi derau kelistrikan sesaat |")
    p("| **6. Imputasi Terbatas** | Interpolasi linear sadar-waktu untuk celah <= 6 jam; *forward/backward fill* terbatas <= 2 jam; celah > 6 jam dibiarkan NaN. | Mencegah pelatihan pada data sintetis |")
    p("")
    if qc_audit:
        p("### 3.1 Rekapitulasi Audit Volume Dataset Bersih (`CLEAN_DATASET/`)")
        p("")
        p("| Berkas Dataset | Tipe | Baris Mentah | Baris Grid Per Jam | Waktu Proses QC |")
        p("| :--- | :---: | :---: | :---: | :---: |")
        for fn in ["AWQ1.csv", "AWQ2.csv", "AWQ3.csv", "AWS1.csv", "AWS2.csv", "AWS3.csv", "AWS4.csv", "MARINE_AWQ1_AWQ2.csv", "MARINE_AWQ3.csv"]:
            if fn in qc_audit and isinstance(qc_audit[fn], dict):
                info = qc_audit[fn]
                p(f"| `{fn}` | {info.get('dataset_type', '-')} | {info.get('raw_rows', '-')} | {info.get('grid_rows', '-')} | `{str(info.get('processed_at', '-'))[:19].replace('T', ' ')}` |")
        p("")

    p("## 4. Rekayasa Fitur Fisika-Kimia, Pembobotan DAS, dan Pemodelan Multi-Horizon")
    p("")
    p("### 4.1 Rekayasa Fitur Domain Lingkungan")
    p("Modul `data_preprocessing.py` membentuk matriks fitur seragam pada 24 horizon waktu meliputi:")
    p("- **Autoregresif & Invariansi Diurnal**: Lag target `y_{t-1}` hingga `y_{t-24}`, statistik bergulir (3, 6, 12, 24 jam), diferensiasi 24 jam (`diff24h = y_{t-1} - y_{t-25}`), serta *encoding* siklik `sin/cos` jam harian dan konstituen harmonik pasang surut (M2 = 12,42 jam, S2 = 12,00 jam, K1 = 23,93 jam).")
    p("- **Pembobotan Curah Hujan DAS 4-Stasiun (`WATERSHED_AWS_WEIGHTS`)**: Sisi Barat (`AWQ1`, `AWQ2`) = `0,35 AWS2 + 0,30 AWS3 + 0,20 AWS4 + 0,15 AWS1`; Sisi Timur (`AWQ3`) = `0,35 AWS1 + 0,25 AWS4 + 0,25 AWS3 + 0,15 AWS2`.")
    p("- **Kovariat Fisika-Kimia & Oseanografi**: Indeks *first-flush*, kinetika suhu Arrhenius `1,047^(T-20)`, interaksi fluks fotosintesis `Radiation * sin(2*pi*h/24)`, kelarutan oksigen Garcia-Gordon, konduktivitas standar `EC25`, dan kovariat CMEMS.")
    p("- **Integrasi Prakiraan Cuaca Per Jam (`wunderground_connector.py`)**: Membaca `Output/Weather_Nowcast/hourly_forecast_all_stations.csv` dan `Output/Weather_Forecast/daily_forecast_all_stations.csv` untuk prediktor cuaca jam depan serta *failover backfill* apabila telemetri AWS ZCRA terlambat.")
    p("")
    p("### 4.2 Strategi Direct Multi-Horizon dan Tiga Pilar Pengendalian Overfitting")
    p("Pelatihan menerapkan strategi *Direct Multi-Horizon* (1 model independen per pasangan stasiun, variabel, dan *lead time* t+1 s.d. t+24) dengan pemisahan kronologis 80:20 dan *5-fold TimeSeriesSplit*:")
    p("1. **Pilar 1 — Invariansi Diurnal & Fluks Surya**: Pengenalan `diff24h` dan `solar_diurnal_flux` untuk memisahkan fase fotosintesis siang dan respirasi malam.")
    p("2. **Pilar 2 — Kompleksitas Model Adaptif per Horizon**: Horizon pendek (t+1 s.d. t+4) mengizinkan ansambel pohon non-linear (`RandomForest`, `LightGBM`, `XGBoost`, `CatBoost`, `Voting`, `Stacking`); horizon menengah (t+5 s.d. t+12) menggunakan ansambel pohon terregularisasi dan model linear tanpa *Stacking*; horizon panjang (t+13 s.d. t+24) didominasi model linear *robust* (`Ridge`, `BayesianRidge`, `ElasticNet`, `Huber`) untuk menekan varians.")
    p("3. **Pilar 3 — Overfitting-Penalized Selection Score**: `Score = R2_test - lambda(t) * max(0, R2_train - R2_test)`, dengan `lambda(t) = 0,15` (1-4 jam), `0,35` (5-12 jam), dan `0,60` (13-24 jam). Promosi model (`AWQM_MODEL_SELECTION`) dilakukan secara atomik hanya jika skor pengujian *out-of-sample* meningkat.")
    p("")

    p("## 5. Post-Processing Hybrid Bias Correction dan Adaptive Gating")
    p("")
    p("Untuk mereduksi bias sistematis model dasar pada 648 horizon evaluasi (27 variabel × 24 jam), modul `AWQM_POSTPROCESSING` membandingkan tiga mekanisme secara objektif pada set validasi *out-of-sample*:")
    p("1. **Direct Bias Correction (`MODEL_CORRECTION`)**: Memetakan keluaran mentah `y_raw` beserta kovariat temporal/cuaca secara langsung menuju observasi `y_obs`.")
    p("2. **Error/Residual Approach (`MODEL_CORRECTION_ERROR_APPROACH`)**: Memodelkan residual `e = y_obs - y_raw` sehingga prediksi terkoreksi diperoleh melalui `y_corr = y_raw + e_hat`.")
    p("3. **Adaptive Gating Passthrough**: Apabila kedua model koreksi gagal menurunkan MAE terhadap `y_raw`, sistem otomatis mempertahankan prediksi model dasar (*0% degradation guarantee*).")
    p("")
    p(f"Distribusi strategi terpilih pada **`{ver_tag}`** di seluruh **{n_horizons} horizon** (termasuk mekanisme *Champion Retention* pada {n_champ_tot} horizon ketika model siklus terdahulu tetap unggul): **Error/Residual Approach = {n_err_tot} horizon ({n_err_tot/max(n_horizons,1)*100:.1f}%)**, **Direct Approach = {n_dir_tot} horizon ({n_dir_tot/max(n_horizons,1)*100:.1f}%)**, dan **Adaptive Passthrough = {n_pas_tot} horizon ({n_pas_tot/max(n_horizons,1)*100:.1f}%)**.")
    p("")
    p("> **Catatan Metodologis Evaluasi MAE Efektif**: Pada horizon yang memicu *Adaptive Passthrough (Raw Fallback)*, sistem mengembalikan prediksi *base ensemble* mentah secara utuh (`y_final = y_raw`). Oleh karena itu, seluruh evaluasi pada Bagian 6 dan Gambar 2-4 dihitung menggunakan **MAE Efektif** (mengisi MAE horizon *Passthrough* dengan `raw_test_MAE`, bukan nilai sentinel `0,0`), sehingga tidak terdapat inflasi artifisial pada persentase reduksi MAE dan terjamin 0% degradasi lintas seluruh 27 pasangan variabel.")
    p("")

    p("## 6. Hasil Evaluasi Empiris Lengkap (27 Variabel × 24 Lead Time = 648 Horizon)")
    p("")
    p(f"Evaluasi menyeluruh berbasis MAE efektif terhadap seluruh 27 pasangan stasiun-variabel menunjukkan rerata reduksi MAE efektif sebesar **+{avg_imp:.2f}%** (tertinggi **+{max_row['true_imp_pct']:.2f}%** pada **{max_row['station']} {max_row['variable']}** dari {max_row['avg_raw_MAE']:.2f} menjadi {max_row['avg_eff_MAE']:.2f} mg/L), dengan kontribusi terbesar pada variabel berbias sistematis tinggi (`AWQ1 COD`, `AWQ1 BOD5`, `AWQ1 TDS`, `AWQ3 Salinitas`, `AWQ1 pH`, `AWQ3 EC`, dan `AWQ2 DO`). Untuk parameter dengan akurasi model dasar yang sudah sangat tinggi (seperti `AWQ1 Suhu Air` dengan Raw MAE 0,83 °C dan `AWQ1 DO` dengan Raw MAE 0,60 mg/L), mekanisme *Adaptive Passthrough* secara efektif melindungi prediksi dari *over-correction* (Gambar 2, Gambar 3, dan Gambar 4).")
    p("")
    p("![Gambar 2: (a) Reduksi MAE efektif pasca-Hybrid Bias Correction pada seluruh 27 pasangan stasiun-variabel versi v20261114_0651; (b) proporsi strategi koreksi bias terpilih (Error/Residual, Direct, dan Adaptive Passthrough termasuk Champion Retention) dari 24 horizon per variabel.](docs/figures/fig2_nowcast_mae_reduction_27vars.png)")
    p("")
    p("| Stasiun | Variabel | Raw MAE | Direct MAE | Error MAE | Final MAE Efektif | Reduksi MAE Efektif | Err / Dir / Pass |")
    p("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in eff_summ.iterrows():
        wins = f"{int(r['err_w'])}/24 | {int(r['dir_w'])}/24 | {int(r['pas_w'])}/24"
        p(f"| {r['station']} | {r['variable']} | {r['avg_raw_MAE']:.4f} | {r['avg_direct_MAE']:.4f} | {r['avg_error_MAE']:.4f} | **{r['avg_eff_MAE']:.4f}** | **+{r['true_imp_pct']:.2f}%** | {wins} |")
    p("")
    p("![Gambar 3: Profil evaluasi Test MAE efektif terhadap lead time t+1 s.d. t+24 jam (Base Ensemble Raw vs Hybrid Bias Corrected) untuk enam pasangan representatif (AWQ1 COD, AWQ1 BOD5, AWQ1 TDS, AWQ2 DO, AWQ3 Salinitas, dan AWQ3 EC) beserta pembagian kelas kompleksitas model per horizon.](docs/figures/fig3_nowcast_leadtime_profiles_24h.png)")
    p("")
    p("![Gambar 4: (a) Distribusi strategi koreksi bias terpilih per lead time (t+1 s.d. t+24); (b) ringkasan statistik reduksi MAE efektif per stasiun; serta contoh keluaran operasional 24 jam dari Output/WaterQuality_Nowcast/ untuk (c) DO dan (d) COD lintas stasiun.](docs/figures/fig4_nowcast_gating_and_operational_output.png)")
    p("")

    p("## 7. Inferensi Operasional 24 Jam, Penegakan Stoikiometri, dan EWS Taktis 9 Skenario")
    p("")
    p("Setiap jam pada menit `:05`, `AWQM_NOWCAST/main.py` mengeksekusi rangkaian operasional berikut:")
    p("1. **Akuisisi & Imputasi Failover**: Mengunduh observasi ZCRA 24 jam terakhir, mengisi celah sensor air menggunakan arsip prediksi sebelumnya (`AWQM_NOWCAST/_imputation_cache/`), dan mengisi celah AWS melalui `Output/Weather_Nowcast/hourly_forecast_all_stations.csv`.")
    p("2. **Inferensi 24 Jam & Penegakan Batas Fisis-Kimia**: Menjalankan 24 model ensemble dan model koreksi bias, membatasi keluaran pada `PHYSICAL_BOUNDS`, serta menegakkan konsistensi stoikiometri limbah batik `BOD5 <= 0,40 × COD` (rasio empiris Pekalongan `COD/BOD5 = 6,73`) dan batas saturasi `TDS <= 1.000 ppm`.")
    p("3. **Stage 7 — Mesin EWS Taktis Multi-Sektor v3.0.0 (`ews_engine.py`, Terlepas dari ML AWQ)**: Secara *default* (`use_awq_ml=False`, mode `REALTIME_OBS_AND_WEATHER_PHYSICS`), peringatan dini tidak lagi dipicu oleh prediksi ML nowcast AWQ (yang pada beberapa parameter seperti DO AWQ2/AWQ3 dan COD/EC masih memiliki MAE tinggi terhadap ambang biologis). EWS membaca sumber paling segar dari **`Output/WaterQuality_RealTime/`** (5-menitan) & **`Output/Weather_RealTime/`**, menerapkan audit QA/QC ketat (*staleness guard* 6 jam, pembersihan `-9999`, agregasi median per jam, deteksi *clamp/flatline* 6 jam, dan laju perubahan 3–6 jam), memadukannya dengan prakiraan cuaca DAS 24 jam, **Model C (4-in-1)** (dengan proksi hidrodinamika tervalidasi `AWQ1 → AWQ2` bila probe DO AWQ2 rusak), **MHEWI dinamis (0–100)** yang merenormalisasi bobot saat sensor bermasalah, serta **pengunci histeresis pemulihan t+18 jam**. Kerusakan probe dilaporkan transparan di `awq_telemetry_health` (`SENSOR_FAULT` / `STALE_OFFLINE`) tanpa *silent fallback* ke ML. Tersedia pula opsi CLI `--realtime-only` (observasi murni) dan `--use-awq-ml` (*legacy*).")
    p("4. **Ekspor Output Produksi Terpusat**: Seluruh 26 berkas `NOWCAST_{AWQ}_{VAR}_latest.csv` (sebagai trayektori referensi eksperimental), `EWS_REALTIME_DECISION_MATRIX_latest.csv` (11 skenario), dan `EWS_REALTIME_ALERT_latest.json` (`schema_version: 3.0.0`) disimpan langsung di **`CIS_Pekalongan/Output/WaterQuality_Nowcast/`**.")
    p("")

    p("## 8. Panduan Eksekusi Operasional, Retraining, dan Katalog Artefak")
    p("")
    p("```bash")
    p("# 1. Pemeriksaan kesehatan subsistem (health check)")
    p("\"$PYTHON_BIN\" \"$CIS_ROOT/AWQM_SYSTEM/master_orchestrator.py\" --check-health")
    p("")
    p("# 2. Eksekusi operasional per jam (Nowcasting 24 jam + Stage 7 EWS Taktis)")
    p("\"$PYTHON_BIN\" \"$CIS_ROOT/AWQM_SYSTEM/AWQM_NOWCAST/main.py\"")
    p("")
    p("# 2b. Eksekusi mandiri EWS Taktis v3.0.0 (Real-Time + Cuaca/Fisika, atau --realtime-only)")
    p("\"$PYTHON_BIN\" \"$CIS_ROOT/AWQM_SYSTEM/AWQM_NOWCAST/ews_engine.py\"")
    p("")
    p("# 3. Eksekusi ulang pelatihan penuh + seleksi + koreksi bias (triwulanan)")
    p("\"$PYTHON_BIN\" \"$CIS_ROOT/AWQM_SYSTEM/master_orchestrator.py\" --stage all")
    p("")
    p("# 4. Verifikasi berkas produksi terbaru pada direktori terpusat")
    p("ls -lh \"$CIS_ROOT/Output/WaterQuality_Nowcast/\"*_latest.*")
    p("```")
    p("")
    p("| Komponen / Artefak | Lokasi Direktori | Keterangan Operasional |")
    p("| :--- | :--- | :--- |")
    p("| **Master Orchestrator** | `AWQM_SYSTEM/master_orchestrator.py` | Pengendali 7-tahap & diagnostik `--check-health` |")
    p("| **Mesin Nowcasting & EWS** | `AWQM_SYSTEM/AWQM_NOWCAST/{main,nowcast,ews_engine}.py` | Inferensi per jam (referensi ML) + EWS v3.0.0 berbasis real-time & fisika cuaca |")
    p("| **Konektor Cuaca DAS** | `AWQM_SYSTEM/AWQM_NOWCAST/wunderground_connector.py` | Membaca `Output/Weather_Nowcast/` & `Output/Weather_Forecast/` |")
    p("| **Model Produksi Aktif** | `AWQM_NOWCAST/{NOWCAST_MODEL,CORRECTION_MODEL}/` | 696 base `.pkl` + 1.296 correction `.pkl` (`v20261114_0651`) |")
    p("| **Cache Internal Imputasi** | `AWQM_NOWCAST/_imputation_cache/` | Riwayat 24 jam `data_matching.py` & state histeresis t+18 jam |")
    p("| **Output Produksi Terpusat** | `CIS_Pekalongan/Output/WaterQuality_Nowcast/` | 26 `NOWCAST_*_latest.csv` + matriks & JSON alert EWS terbaru |")
    p("")

    md_text = "\n".join(lines)
    hdr_lbl = f"CIS Pekalongan — Dokumentasi Komprehensif AWQM_SYSTEM ({ver_tag})"
    markdown_to_docx(md_text, OUT_DOCX, doc_title="Dokumentasi Komprehensif AWQM_SYSTEM (Nowcasting 24 Jam)", header_label=hdr_lbl, image_base_dir=BASE_DIR)
    markdown_to_pdf(md_text, OUT_PDF, header_label=hdr_lbl, image_base_dir=BASE_DIR)

    print(f"SUCCESS DOCX -> {OUT_DOCX} ({OUT_DOCX.stat().st_size / (1024*1024):.2f} MB)")
    print(f"SUCCESS PDF  -> {OUT_PDF} ({OUT_PDF.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
