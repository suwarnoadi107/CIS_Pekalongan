#!/usr/bin/env python3
"""
period_aggregation.py
---------------------
Modul agregasi deret waktu titik stasiun Weather_S2S dari skala harian (34 hari)
menjadi skala:
1. Mingguan (W1-W5: H1-7, H8-14, H15-21, H22-28, H29-34)
2. Dasarian Kalender BMKG (Tgl 1-10 = Dasarian I, Tgl 11-20 = Dasarian II,
   Tgl 21-akhir bulan = Dasarian III) lengkap dengan indikator parsial & kategori BMKG
3. Ringkasan Gabungan Lintas-Variabel (8 variabel iklim) di root Output/Weather_S2S/:
   - s2s_all_vars_weekly.csv
   - s2s_all_vars_dasarian.csv

Menggunakan pure Python standard library agar cepat, ringan, dan bebas ketergantungan
tambahan di seluruh lingkungan HPC/Linux.
"""

from __future__ import annotations

import calendar
import csv
import logging
import math
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

OPERATIONAL_DIR = Path(__file__).resolve().parent
CIS_ROOT = OPERATIONAL_DIR.parents[2]
OUTPUT_DIR = CIS_ROOT / "Output" / "Weather_S2S"

VAR_FOLDERS: Dict[str, str] = {
    "precip": "Precip",
    "tavg": "Tavg",
    "tmin": "Tmin",
    "tmax": "Tmax",
    "d2m": "D2M",
    "rh": "RH",
    "ssrd": "SSRD",
    "wind": "Wind",
}

VAR_UNITS: Dict[str, str] = {
    "precip": "mm",
    "tavg": "C",
    "tmin": "C",
    "tmax": "C",
    "d2m": "C",
    "rh": "%",
    "ssrd": "W/m2",
    "wind": "m/s",
}

MONTH_NAMES_ID = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "Mei", 6: "Jun",
    7: "Jul", 8: "Agt", 9: "Sep", 10: "Okt", 11: "Nov", 12: "Des",
}

WEEKLY_BINS: List[Tuple[str, int, int, int]] = [
    ("W1", 1, 7, 7),
    ("W2", 8, 14, 7),
    ("W3", 15, 21, 7),
    ("W4", 22, 28, 7),
    ("W5", 29, 34, 7),
]

GCM_ORDER = ["ECMWF", "JMA", "KMA", "ALL"]
BASE_GCMS = ("ECMWF", "JMA", "KMA")


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
        return default if (math.isnan(v) or math.isinf(v)) else v
    except Exception:
        return default


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _stdev_pop(vals: Sequence[float]) -> float:
    n = len(vals)
    if n <= 1:
        return 0.0
    m = sum(vals) / n
    return math.sqrt(sum((x - m) ** 2 for x in vals) / n)


def _max_spell(flags: Sequence[bool]) -> int:
    best = 0
    cur = 0
    for f in flags:
        if f:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _prob_any_day(daily_probs: Sequence[float]) -> float:
    """Hitung peluang minimal 1 hari melampaui ambang selama periode: 1 - prod(1 - p_i)."""
    prod_none = 1.0
    for p in daily_probs:
        p_clamped = min(max(p, 0.0), 1.0)
        prod_none *= (1.0 - p_clamped)
    return min(max(1.0 - prod_none, 0.0), 1.0)


def _bmkg_dasarian_category(total_mm: float) -> str:
    """Klasifikasi curah hujan dasarian standar BMKG (mm/dasarian)."""
    if total_mm <= 50.0:
        return "Rendah (0-50 mm)"
    if total_mm <= 150.0:
        return "Menengah (50-150 mm)"
    if total_mm <= 300.0:
        return "Tinggi (150-300 mm)"
    return "Sangat Tinggi (>300 mm)"


def _map_weekly_bin(step: int) -> Tuple[str, str, int]:
    for label, s_start, s_end, cal_days in WEEKLY_BINS:
        if s_start <= step <= s_end:
            return label, f"{label} (H{s_start}-H{s_end})", cal_days
    return "W5", "W5 (H29-H34)", 7


def _map_bmkg_dasarian(valid_dt: date) -> Tuple[str, str, int]:
    """Petakan tanggal valid ke Dasarian Kalender BMKG (Tgl 1-10, 11-20, 21-akhir bulan)."""
    y, m, d = valid_dt.year, valid_dt.month, valid_dt.day
    mon_id = MONTH_NAMES_ID[m]
    last_day = calendar.monthrange(y, m)[1]
    if d <= 10:
        return f"{y:04d}-{m:02d}_D1", f"{mon_id} {y} Dasarian I (Tgl 1-10)", 10
    if d <= 20:
        return f"{y:04d}-{m:02d}_D2", f"{mon_id} {y} Dasarian II (Tgl 11-20)", 10
    return f"{y:04d}-{m:02d}_D3", f"{mon_id} {y} Dasarian III (Tgl 21-{last_day})", last_day - 20


def _read_daily_station_csv(daily_csv: Path) -> List[Dict[str, str]]:
    with open(daily_csv, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv_dicts(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _infer_init_date(rows: List[Dict[str, str]], init_date: Optional[str] = None) -> str:
    if init_date:
        return str(init_date)[:10]
    for r in rows:
        try:
            st = int(float(r["Step"]))
            vd = datetime.strptime(r["Valid_Date"][:10], "%Y-%m-%d").date()
            return str(vd - timedelta(days=st))
        except Exception:
            continue
    return datetime.now().strftime("%Y-%m-%d")


def _aggregate_group(
    var_slug: str,
    period_type: str,
    init_date: str,
    loc: str,
    gcm: str,
    period_seq: str,
    period_bin: str,
    period_label: str,
    cal_days: int,
    grp_rows: List[Dict[str, str]],
) -> Dict[str, Any]:
    grp_rows = sorted(grp_rows, key=lambda r: int(float(r["Step"])))
    first = grp_rows[0]
    last = grp_rows[-1]
    days_count = len(grp_rows)
    is_partial = days_count < cal_days

    means = [_safe_float(r["Mean"]) for r in grp_rows]
    stds = [_safe_float(r["Std"]) for r in grp_rows]
    mins = [_safe_float(r["Min"]) for r in grp_rows]
    maxs = [_safe_float(r["Max"]) for r in grp_rows]
    medians = [_safe_float(r["Median"]) for r in grp_rows]
    dates = [r["Valid_Date"][:10] for r in grp_rows]

    base: Dict[str, Any] = {
        "Init_Date": init_date,
        "Lokasi": loc,
        "GCM": gcm,
        "Target_Lon": round(_safe_float(first["Target_Lon"]), 4),
        "Target_Lat": round(_safe_float(first["Target_Lat"]), 4),
        "Grid_Lat": round(_safe_float(first["Grid_Lat"]), 6),
        "Grid_Lon": round(_safe_float(first["Grid_Lon"]), 6),
        "Period_Type": period_type,
        "Period_Seq": period_seq,
        "Period_Bin": period_bin,
        "Period_Label": period_label,
        "Lead_Start": int(float(first["Step"])),
        "Lead_End": int(float(last["Step"])),
        "Start_Date": dates[0],
        "End_Date": dates[-1],
        "Days_Count": days_count,
        "Calendar_Days": cal_days,
        "Is_Partial": is_partial,
    }

    if var_slug == "precip":
        total_mean = sum(means)
        peak_idx = max(range(days_count), key=lambda i: means[i])

        # Dry / Wet spell indicators (ETCCDI standard: 1.0 mm/day threshold + >=10 mm heavy wet spell)
        rainy_flags = [x >= 1.0 for x in means]
        dry_flags = [x < 1.0 for x in means]
        heavy_wet_flags = [x >= 10.0 for x in means]

        # Cumulative exceedance probabilities derived from daily ensemble probability channels
        p_ge1_daily = [1.0 - min(max(_safe_float(r.get("prob_0_1", 0.0)), 0.0), 1.0) for r in grp_rows]
        p_ge10_daily = [
            _safe_float(r.get("prob_10_20", 0.0))
            + _safe_float(r.get("prob_20_50", 0.0))
            + _safe_float(r.get("prob_50_100", 0.0))
            + _safe_float(r.get("prob_100", 0.0))
            for r in grp_rows
        ]
        p_ge20_daily = [
            _safe_float(r.get("prob_20_50", 0.0))
            + _safe_float(r.get("prob_50_100", 0.0))
            + _safe_float(r.get("prob_100", 0.0))
            for r in grp_rows
        ]
        p_ge50_daily = [
            _safe_float(r.get("prob_50_100", 0.0)) + _safe_float(r.get("prob_100", 0.0))
            for r in grp_rows
        ]
        p_ge100_daily = [_safe_float(r.get("prob_100", 0.0)) for r in grp_rows]

        base.update({
            "Unit": "mm",
            "Total_Precip_mm": round(total_mean, 3),
            "Total_Precip_Median_mm": round(sum(medians), 3),
            "Total_Precip_Min_mm": round(sum(mins), 3),
            "Total_Precip_Max_mm": round(sum(maxs), 3),
            "Total_Precip_Std_mm": round(math.sqrt(sum(s * s for s in stds)), 3),
            "Daily_Mean_mm": round(_mean(means), 3),
            "Daily_Std_mm": round(_stdev_pop(means), 3),
            "Peak_Day_mm": round(means[peak_idx], 3),
            "Peak_Day_Date": dates[peak_idx],
            "Rainy_Days_ge1mm": sum(1 for f in rainy_flags if f),
            "Dry_Days_lt1mm": sum(1 for f in dry_flags if f),
            "Wet_Days_ge10mm": sum(1 for x in means if x >= 10.0),
            "Heavy_Rain_Days_ge20mm": sum(1 for x in means if x >= 20.0),
            "VeryHeavy_Days_ge50mm": sum(1 for x in means if x >= 50.0),
            "Max_Dry_Spell_Days": _max_spell(dry_flags),
            "Max_Wet_Spell_Days": _max_spell(rainy_flags),
            "Max_Heavy_Wet_Spell_Days": _max_spell(heavy_wet_flags),
            "Prob_AnyDay_Rain_ge1mm": round(_prob_any_day(p_ge1_daily), 4),
            "Prob_AnyDay_ge10mm": round(_prob_any_day(p_ge10_daily), 4),
            "Prob_AnyDay_ge20mm": round(_prob_any_day(p_ge20_daily), 4),
            "Prob_AnyDay_ge50mm": round(_prob_any_day(p_ge50_daily), 4),
            "Prob_AnyDay_ge100mm": round(_prob_any_day(p_ge100_daily), 4),
            "GCM_Spread_Std": 0.0,
        })
        if period_type == "DASARIAN":
            base["BMKG_Dasarian_Category"] = _bmkg_dasarian_category(total_mean)
    else:
        base.update({
            "Unit": VAR_UNITS.get(var_slug, ""),
            "Period_Mean": round(_mean(means), 4),
            "Period_Median": round(_mean(medians), 4),
            "Period_Min": round(min(means), 4),
            "Period_Max": round(max(means), 4),
            "Temporal_Std": round(_stdev_pop(means), 4),
            "Ensemble_Std_Mean": round(_mean(stds), 4),
            "Ensemble_Min": round(min(mins), 4),
            "Ensemble_Max": round(max(maxs), 4),
            "GCM_Spread_Std": 0.0,
        })
        if var_slug == "ssrd":
            # Konversi W/m2 rata-rata harian ke MJ/m2/hari (faktor 86400 / 1e6 = 0.0864)
            mj_daily = [x * 0.0864 for x in means]
            base["Daily_Mean_MJ_m2"] = round(_mean(mj_daily), 4)
            base["Total_Energy_MJ_m2"] = round(sum(mj_daily), 3)

    return base


def _attach_gcm_spread(rows: List[Dict[str, Any]], metric_col: str) -> None:
    """Isi kolom GCM_Spread_Std (simpangan baku antar ECMWF/JMA/KMA) per Lokasi & Period_Bin."""
    by_loc_bin: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for r in rows:
        if r["GCM"] in BASE_GCMS:
            by_loc_bin[(r["Lokasi"], r["Period_Bin"])].append(float(r[metric_col]))
    for r in rows:
        vals = by_loc_bin.get((r["Lokasi"], r["Period_Bin"]), [])
        r["GCM_Spread_Std"] = round(_stdev_pop(vals), 4)


def export_variable_period_csvs(
    var_name: str,
    daily_csv: Optional[Path] = None,
    init_date: Optional[str] = None,
) -> Tuple[Optional[Path], Optional[Path]]:
    """Hasilkan s2s_<var>_stations_weekly.csv dan s2s_<var>_stations_dasarian.csv
    dari berkas harian s2s_<var>_stations.csv.
    """
    var_slug = var_name.strip().lower()
    if var_slug in ("t2m",):
        var_slug = "tavg"
    elif var_slug in ("mn2t",):
        var_slug = "tmin"
    elif var_slug in ("mx2t",):
        var_slug = "tmax"
    elif var_slug in ("srds",):
        var_slug = "ssrd"

    folder_name = VAR_FOLDERS.get(var_slug)
    if folder_name is None:
        return None, None

    var_dir = OUTPUT_DIR / folder_name
    daily_path = Path(daily_csv) if daily_csv else (var_dir / f"s2s_{var_slug}_stations.csv")
    if not daily_path.exists():
        return None, None

    rows = _read_daily_station_csv(daily_path)
    if not rows:
        return None, None

    init_str = _infer_init_date(rows, init_date=init_date)
    metric_col = "Total_Precip_mm" if var_slug == "precip" else "Period_Mean"

    # Urutan lokasi sesuai kemunculan di CSV harian
    loc_order: List[str] = []
    for r in rows:
        if r["Lokasi"] not in loc_order:
            loc_order.append(r["Lokasi"])

    # Urutan dasarian kalender BMKG secara kronologis
    dasarian_meta: Dict[str, Tuple[str, int]] = {}
    for r in rows:
        vd = datetime.strptime(r["Valid_Date"][:10], "%Y-%m-%d").date()
        dbin, dlabel, cal_d = _map_bmkg_dasarian(vd)
        dasarian_meta[dbin] = (dlabel, cal_d)
    dasarian_bins_sorted = sorted(dasarian_meta.keys())
    dasarian_seq_map = {b: f"D{i + 1}" for i, b in enumerate(dasarian_bins_sorted)}

    weekly_groups: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    dasarian_groups: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)

    for r in rows:
        loc = r["Lokasi"]
        gcm = r["GCM"]
        step = int(float(r["Step"]))
        vd = datetime.strptime(r["Valid_Date"][:10], "%Y-%m-%d").date()
        wbin, _, _ = _map_weekly_bin(step)
        dbin, _, _ = _map_bmkg_dasarian(vd)
        weekly_groups[(loc, gcm, wbin)].append(r)
        dasarian_groups[(loc, gcm, dbin)].append(r)

    weekly_out: List[Dict[str, Any]] = []
    for loc in loc_order:
        for gcm in GCM_ORDER:
            for wbin, s_start, s_end, cal_d in WEEKLY_BINS:
                grp = weekly_groups.get((loc, gcm, wbin))
                if not grp:
                    continue
                weekly_out.append(_aggregate_group(
                    var_slug=var_slug,
                    period_type="WEEKLY",
                    init_date=init_str,
                    loc=loc,
                    gcm=gcm,
                    period_seq=wbin,
                    period_bin=wbin,
                    period_label=f"{wbin} (H{s_start}-H{s_end})",
                    cal_days=cal_d,
                    grp_rows=grp,
                ))

    dasarian_out: List[Dict[str, Any]] = []
    for loc in loc_order:
        for gcm in GCM_ORDER:
            for dbin in dasarian_bins_sorted:
                grp = dasarian_groups.get((loc, gcm, dbin))
                if not grp:
                    continue
                dlabel, cal_d = dasarian_meta[dbin]
                dasarian_out.append(_aggregate_group(
                    var_slug=var_slug,
                    period_type="DASARIAN",
                    init_date=init_str,
                    loc=loc,
                    gcm=gcm,
                    period_seq=dasarian_seq_map[dbin],
                    period_bin=dbin,
                    period_label=dlabel,
                    cal_days=cal_d,
                    grp_rows=grp,
                ))

    _attach_gcm_spread(weekly_out, metric_col)
    _attach_gcm_spread(dasarian_out, metric_col)

    weekly_path = var_dir / f"s2s_{var_slug}_stations_weekly.csv"
    dasarian_path = var_dir / f"s2s_{var_slug}_stations_dasarian.csv"

    if weekly_out:
        _write_csv_dicts(weekly_path, list(weekly_out[0].keys()), weekly_out)
        logging.info(f"[CSV-WEEKLY] Written: {weekly_path} ({len(weekly_out)} rows)")
    if dasarian_out:
        _write_csv_dicts(dasarian_path, list(dasarian_out[0].keys()), dasarian_out)
        logging.info(f"[CSV-DASARIAN] Written: {dasarian_path} ({len(dasarian_out)} rows)")

    return weekly_path, dasarian_path


def export_combined_all_vars_summaries() -> Tuple[Optional[Path], Optional[Path]]:
    """Bangun 2 berkas ringkasan lintas-variabel (8 variabel iklim) di Output/Weather_S2S/:
    - s2s_all_vars_weekly.csv
    - s2s_all_vars_dasarian.csv
    """
    outputs: List[Optional[Path]] = []
    for suffix, out_name in [
        ("weekly", "s2s_all_vars_weekly.csv"),
        ("dasarian", "s2s_all_vars_dasarian.csv"),
    ]:
        by_key: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        key_order: List[Tuple[str, str, str]] = []

        for var_slug, folder_name in VAR_FOLDERS.items():
            fp = OUTPUT_DIR / folder_name / f"s2s_{var_slug}_stations_{suffix}.csv"
            if not fp.exists():
                continue
            rows = _read_daily_station_csv(fp)
            for r in rows:
                k = (r["Lokasi"], r["GCM"], r["Period_Bin"])
                if k not in by_key:
                    key_order.append(k)
                    by_key[k] = {
                        "Init_Date": r["Init_Date"],
                        "Lokasi": r["Lokasi"],
                        "GCM": r["GCM"],
                        "Target_Lon": r["Target_Lon"],
                        "Target_Lat": r["Target_Lat"],
                        "Grid_Lat": r["Grid_Lat"],
                        "Grid_Lon": r["Grid_Lon"],
                        "Period_Type": r["Period_Type"],
                        "Period_Seq": r["Period_Seq"],
                        "Period_Bin": r["Period_Bin"],
                        "Period_Label": r["Period_Label"],
                        "Lead_Start": r["Lead_Start"],
                        "Lead_End": r["Lead_End"],
                        "Start_Date": r["Start_Date"],
                        "End_Date": r["End_Date"],
                        "Days_Count": r["Days_Count"],
                        "Calendar_Days": r["Calendar_Days"],
                        "Is_Partial": r["Is_Partial"],
                    }
                rec = by_key[k]
                if var_slug == "precip":
                    rec["Precip_Total_mm"] = r["Total_Precip_mm"]
                    rec["Precip_Daily_Mean_mm"] = r["Daily_Mean_mm"]
                    rec["Precip_Peak_Day_mm"] = r["Peak_Day_mm"]
                    rec["Precip_Peak_Day_Date"] = r["Peak_Day_Date"]
                    rec["Precip_Rainy_Days_ge1mm"] = r["Rainy_Days_ge1mm"]
                    rec["Precip_Dry_Days_lt1mm"] = r["Dry_Days_lt1mm"]
                    rec["Precip_Heavy_Days_ge20mm"] = r["Heavy_Rain_Days_ge20mm"]
                    rec["Precip_Max_Dry_Spell_Days"] = r["Max_Dry_Spell_Days"]
                    rec["Precip_Max_Wet_Spell_Days"] = r["Max_Wet_Spell_Days"]
                    rec["Precip_Max_Heavy_Wet_Spell_Days"] = r["Max_Heavy_Wet_Spell_Days"]
                    rec["Precip_Prob_AnyDay_ge1mm"] = r["Prob_AnyDay_Rain_ge1mm"]
                    rec["Precip_Prob_AnyDay_ge20mm"] = r["Prob_AnyDay_ge20mm"]
                    rec["Precip_Prob_AnyDay_ge50mm"] = r["Prob_AnyDay_ge50mm"]
                    rec["Precip_Prob_AnyDay_ge100mm"] = r["Prob_AnyDay_ge100mm"]
                    if suffix == "dasarian":
                        rec["Precip_BMKG_Category"] = r.get("BMKG_Dasarian_Category", "")
                elif var_slug == "tavg":
                    rec["Tavg_Mean_C"] = r["Period_Mean"]
                elif var_slug == "tmin":
                    rec["Tmin_Mean_C"] = r["Period_Mean"]
                    rec["Tmin_Min_C"] = r["Period_Min"]
                elif var_slug == "tmax":
                    rec["Tmax_Mean_C"] = r["Period_Mean"]
                    rec["Tmax_Max_C"] = r["Period_Max"]
                elif var_slug == "d2m":
                    rec["D2M_Mean_C"] = r["Period_Mean"]
                elif var_slug == "rh":
                    rec["RH_Mean_Pct"] = r["Period_Mean"]
                    rec["RH_Min_Pct"] = r["Period_Min"]
                    rec["RH_Max_Pct"] = r["Period_Max"]
                elif var_slug == "ssrd":
                    rec["SSRD_Mean_Wm2"] = r["Period_Mean"]
                    rec["SSRD_Total_MJ_m2"] = r.get("Total_Energy_MJ_m2", "")
                elif var_slug == "wind":
                    rec["Wind_Mean_ms"] = r["Period_Mean"]
                    rec["Wind_Max_ms"] = r["Period_Max"]

        if not key_order:
            outputs.append(None)
            continue

        # Susun urutan kolom baku
        base_cols = [
            "Init_Date", "Lokasi", "GCM", "Target_Lon", "Target_Lat", "Grid_Lat", "Grid_Lon",
            "Period_Type", "Period_Seq", "Period_Bin", "Period_Label",
            "Lead_Start", "Lead_End", "Start_Date", "End_Date",
            "Days_Count", "Calendar_Days", "Is_Partial",
        ]
        precip_cols = [
            "Precip_Total_mm", "Precip_Daily_Mean_mm", "Precip_Peak_Day_mm", "Precip_Peak_Day_Date",
            "Precip_Rainy_Days_ge1mm", "Precip_Dry_Days_lt1mm", "Precip_Heavy_Days_ge20mm",
            "Precip_Max_Dry_Spell_Days", "Precip_Max_Wet_Spell_Days", "Precip_Max_Heavy_Wet_Spell_Days",
            "Precip_Prob_AnyDay_ge1mm", "Precip_Prob_AnyDay_ge20mm",
            "Precip_Prob_AnyDay_ge50mm", "Precip_Prob_AnyDay_ge100mm",
        ]
        if suffix == "dasarian":
            precip_cols.append("Precip_BMKG_Category")
        other_cols = [
            "Tavg_Mean_C", "Tmin_Mean_C", "Tmin_Min_C", "Tmax_Mean_C", "Tmax_Max_C",
            "D2M_Mean_C", "RH_Mean_Pct", "RH_Min_Pct", "RH_Max_Pct",
            "SSRD_Mean_Wm2", "SSRD_Total_MJ_m2", "Wind_Mean_ms", "Wind_Max_ms",
        ]
        ordered_cols = base_cols + precip_cols + other_cols
        final_rows = [{c: by_key[k].get(c, "") for c in ordered_cols} for k in key_order]
        out_path = OUTPUT_DIR / out_name
        _write_csv_dicts(out_path, ordered_cols, final_rows)
        logging.info(f"[CSV-ALL-VARS] Written: {out_path} ({len(final_rows)} rows)")
        outputs.append(out_path)

    return outputs[0], outputs[1]


def export_all_variables_period_csvs() -> Dict[str, Any]:
    """Bangkitkan seluruh CSV mingguan & dasarian BMKG untuk 8 variabel + 2 ringkasan gabungan."""
    summary: Dict[str, Any] = {"variables": {}, "combined": {}}
    for var_slug in VAR_FOLDERS:
        w_p, d_p = export_variable_period_csvs(var_slug)
        if w_p and d_p:
            summary["variables"][var_slug] = {"weekly": str(w_p), "dasarian": str(d_p)}
    cw_p, cd_p = export_combined_all_vars_summaries()
    if cw_p:
        summary["combined"]["weekly"] = str(cw_p)
    if cd_p:
        summary["combined"]["dasarian"] = str(cd_p)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    res = export_all_variables_period_csvs()
    print(f"[OK] Generated weekly & BMKG dasarian CSVs for {len(res['variables'])} variables + {len(res['combined'])} combined files.")
