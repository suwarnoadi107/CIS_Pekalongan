#!/usr/bin/env python3
"""
Module: generate_enso_roni.py
-----------------------------
Sistem Akuisisi & Generator Data ENSO Real-Time (RONI & SOI), Prediksi (Outlook),
dan Probabilitas dari NOAA Climate Prediction Center (CPC) & Queensland
Government Long Paddock dalam format 3 file CSV utama untuk CIS_Pekalongan.

Sumber Resmi:
1. RONI Real-Time ERSSTv6 (12 musim / 1 tahun terakhir — komponen lautan):
   https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni/
2. RONI Outlook (Prediksi Indeks 9 Musim, Persentil 5%-95%):
   https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni/outlook/
3. ENSO Probabilities (Probabilitas La Nina / Neutral / El Nino 9 Musim):
   https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni/probabilities/
4. ENSO Strength Probabilities (Probabilitas 9 Kategori Kekuatan ENSO):
   https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni/strengths/
5. SOI Real-Time 30 Hari Terakhir (Troup SOI, 1887-1989 base — komponen atmosfer):
   https://www.longpaddock.qld.gov.au/soi/
   (feed resmi: Last30daysSOIindexValues.ribs)

Keluaran CSV (Output/ENSO/):
- enso_roni_realtime_latest.csv : 12 musim 3-bulanan RONI terbaru (lautan)
- enso_soi_realtime.csv         : 30 hari terakhir SOI real-time harian/30d/90d (atmosfer)
- enso_forecast_combined.csv    : Tabel terpadu 9 musim prediksi RONI + probabilitas
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import logging
import os
import re
import sys
import tempfile
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import requests
except ImportError:  # pragma: no cover - fallback to stdlib urllib
    requests = None

import urllib.request


# ==============================================================================
# KONFIGURASI & KONSTANTA
# ==============================================================================

BASE_DIR = Path(__file__).resolve().parent
CIS_ROOT = BASE_DIR.parent
DEFAULT_OUTPUT_DIR = CIS_ROOT / "Output" / "ENSO"

NOAA_BASE_URL = "https://www.cpc.ncep.noaa.gov"
URLS = {
    "roni_realtime": f"{NOAA_BASE_URL}/products/analysis_monitoring/enso/roni/",
    "outlook": f"{NOAA_BASE_URL}/products/analysis_monitoring/enso/roni/outlook/",
    "probabilities": f"{NOAA_BASE_URL}/products/analysis_monitoring/enso/roni/probabilities/",
    "strengths": f"{NOAA_BASE_URL}/products/analysis_monitoring/enso/roni/strengths/",
    "soi_last30": (
        "https://data.longpaddock.qld.gov.au/SeasonalClimateOutlook/"
        "SouthernOscillationIndex/30DaySOIValues/Last30daysSOIindexValues.ribs"
    ),
}

WIB_TZ = dt.timezone(dt.timedelta(hours=7))

USER_AGENT = (
    "Mozilla/5.0 (compatible; CIS-Pekalongan-ENSO-Bot/1.0; "
    "+https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/roni/outlook/)"
)

SEASONS_ORDER = [
    "DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ",
    "JJA", "JAS", "ASO", "SON", "OND", "NDJ",
]

SEASON_TO_CENTER_MONTH = {season: idx + 1 for idx, season in enumerate(SEASONS_ORDER)}

SEASON_MONTH_NAMES = {
    "DJF": "Dec Jan Feb",
    "JFM": "Jan Feb Mar",
    "FMA": "Feb Mar Apr",
    "MAM": "Mar Apr May",
    "AMJ": "Apr May Jun",
    "MJJ": "May Jun Jul",
    "JJA": "Jun Jul Aug",
    "JAS": "Jul Aug Sep",
    "ASO": "Aug Sep Oct",
    "SON": "Sep Oct Nov",
    "OND": "Oct Nov Dec",
    "NDJ": "Nov Dec Jan",
}

MONTH_NAME_TO_NUM = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4,
    "jun": 6, "jul": 7, "aug": 8, "sep": 9,
    "oct": 10, "nov": 11, "dec": 12,
}

STRENGTH_COLUMNS = [
    ("la_nina_very_strong_pct", "Very Strong La Nina"),
    ("la_nina_strong_pct", "Strong La Nina"),
    ("la_nina_moderate_pct", "Moderate La Nina"),
    ("la_nina_weak_pct", "Weak La Nina"),
    ("neutral_pct", "Neutral"),
    ("el_nino_weak_pct", "Weak El Nino"),
    ("el_nino_moderate_pct", "Moderate El Nino"),
    ("el_nino_strong_pct", "Strong El Nino"),
    ("el_nino_very_strong_pct", "Very Strong El Nino"),
]


# ==============================================================================
# UTILITAS KLASIFIKASI & TANGGAL
# ==============================================================================

def classify_roni(value: float) -> Tuple[str, str]:
    """Klasifikasi fase dan kekuatan ENSO berdasarkan ambang batas resmi NOAA CPC RONI."""
    if value >= 2.0:
        return "El Nino", "Very Strong El Nino"
    if value >= 1.5:
        return "El Nino", "Strong El Nino"
    if value >= 1.0:
        return "El Nino", "Moderate El Nino"
    if value >= 0.5:
        return "El Nino", "Weak El Nino"
    if value <= -2.0:
        return "La Nina", "Very Strong La Nina"
    if value <= -1.5:
        return "La Nina", "Strong La Nina"
    if value <= -1.0:
        return "La Nina", "Moderate La Nina"
    if value <= -0.5:
        return "La Nina", "Weak La Nina"
    return "Neutral", "Neutral"


def classify_soi(value: float) -> str:
    """
    Klasifikasi fase ENSO berdasarkan ambang batas resmi Long Paddock Troup SOI (+/- 7):
    - SOI <= -7.0 : El Nino (negatif)
    - SOI >= +7.0 : La Nina (positif)
    - lainnya     : Neutral
    """
    if value <= -7.0:
        return "El Nino"
    if value >= 7.0:
        return "La Nina"
    return "Neutral"


def format_season_label(season: str, center_year: int) -> str:
    """Format label musim yang jelas untuk musim lintas tahun (DJF, NDJ)."""
    if season == "DJF":
        return f"DJF {center_year - 1}/{center_year}"
    if season == "NDJ":
        return f"NDJ {center_year}/{center_year + 1}"
    return f"{season} {center_year}"


def parse_issued_date(text: str) -> Tuple[Optional[str], Optional[int], Optional[int]]:
    """Ekstrak 'Issued December 2026' -> ('2026-12', 2026, 12)."""
    m = re.search(r"Issued\s+([A-Za-z]+)\s+(\d{4})", text, flags=re.IGNORECASE)
    if not m:
        return None, None, None
    month_name = m.group(1).strip().lower()
    year = int(m.group(2))
    month_num = MONTH_NAME_TO_NUM.get(month_name)
    if month_num is None:
        return None, year, None
    return f"{year:04d}-{month_num:02d}", year, month_num


def resolve_forecast_years(
    seasons: List[str],
    issued_year: Optional[int],
    issued_month: Optional[int],
) -> List[Tuple[int, int]]:
    """Menentukan (center_year, center_month) untuk urutan 9 musim prediksi."""
    if not seasons:
        return []

    now_wib = dt.datetime.now(WIB_TZ)
    ref_year = issued_year or now_wib.year
    ref_month = issued_month or now_wib.month

    first_cm = SEASON_TO_CENTER_MONTH[seasons[0].upper()]
    candidates = []
    for y in (ref_year - 1, ref_year, ref_year + 1):
        diff_months = (y - ref_year) * 12 + (first_cm - ref_month)
        candidates.append((abs(diff_months), diff_months, y))
    candidates.sort(key=lambda x: (x[0], -x[1]))
    cur_year = candidates[0][2]
    cur_month = first_cm

    resolved: List[Tuple[int, int]] = [(cur_year, cur_month)]
    for season in seasons[1:]:
        expected_cm = SEASON_TO_CENTER_MONTH[season.upper()]
        cur_month += 1
        if cur_month > 12:
            cur_month = 1
            cur_year += 1
        if cur_month != expected_cm:
            if expected_cm < cur_month:
                cur_year += 1
            cur_month = expected_cm
        resolved.append((cur_year, cur_month))

    return resolved


# ==============================================================================
# HTML TABLE PARSER (STDLIB ONLY)
# ==============================================================================

def _clean_ws(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(s or "")).strip()


class StructuredTableParser(HTMLParser):
    """
    Parser HTML ringan berbasis stdlib untuk mengekstrak seluruh <table> beserta:
    - teks sel utama (memisahkan teks tooltip <span class="tooltip">)
    - class pada <span> di dalam sel (untuk status roni-warm/cold)
    - penanganan otomatis tag <tr>/<td>/<th> yang tidak ditutup eksplisit
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: List[Dict[str, Any]] = []
        self._current_table: Optional[Dict[str, Any]] = None
        self._in_row = False
        self._current_row: Optional[Dict[str, Any]] = None
        self._in_cell = False
        self._current_cell: Optional[Dict[str, Any]] = None
        self._tooltip_depth = 0

    def _flush_cell(self) -> None:
        if self._in_cell and self._current_cell is not None and self._current_row is not None:
            cell = self._current_cell
            self._current_row["cells"].append(
                {
                    "tag": cell["tag"],
                    "span_classes": cell["span_classes"],
                    "text": _clean_ws("".join(cell["text_parts"])),
                    "tooltip": _clean_ws("".join(cell["tooltip_parts"])),
                }
            )
        self._in_cell = False
        self._current_cell = None
        self._tooltip_depth = 0

    def _flush_row(self) -> None:
        self._flush_cell()
        if self._in_row and self._current_row is not None and self._current_table is not None:
            if self._current_row["cells"]:
                self._current_table["rows"].append(self._current_row)
        self._in_row = False
        self._current_row = None

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        tag = tag.lower()

        if tag == "table":
            tbl = {
                "id": attr_map.get("id", ""),
                "style": attr_map.get("style", ""),
                "rows": [],
                "_parent": self._current_table,
            }
            self._current_table = tbl
            return

        if self._current_table is None:
            return

        if tag == "tr":
            self._flush_row()
            self._in_row = True
            self._current_row = {
                "class": attr_map.get("class", ""),
                "cells": [],
            }
        elif tag in ("th", "td") and self._in_row:
            self._flush_cell()
            self._in_cell = True
            self._tooltip_depth = 0
            self._current_cell = {
                "tag": tag,
                "span_classes": [],
                "text_parts": [],
                "tooltip_parts": [],
            }
        elif self._in_cell:
            cls = attr_map.get("class", "")
            if self._tooltip_depth > 0:
                self._tooltip_depth += 1
            elif "tooltip" in cls.split():
                self._tooltip_depth = 1
            if tag == "span" and cls:
                self._current_cell["span_classes"].extend(cls.split())

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()

        if self._in_cell and self._tooltip_depth > 0 and tag not in (
            "th", "td", "tr", "tbody", "thead", "tfoot", "table"
        ):
            self._tooltip_depth -= 1
            return

        if tag in ("th", "td") and self._in_cell:
            self._flush_cell()
        elif tag in ("tr", "tbody", "thead", "tfoot") and self._current_table is not None:
            self._flush_row()
        elif tag == "table" and self._current_table is not None:
            self._flush_row()
            finished = self._current_table
            parent = finished.pop("_parent", None)
            self.tables.append(finished)
            self._current_table = parent

    def handle_data(self, data: str) -> None:
        if self._in_cell and self._current_cell is not None:
            if self._tooltip_depth > 0:
                self._current_cell["tooltip_parts"].append(data)
            else:
                self._current_cell["text_parts"].append(data)


# ==============================================================================
# HTTP CLIENT WITH RETRY & BACKOFF
# ==============================================================================

class HttpClient:
    """HTTP client dengan retry otomatis, fallback stdlib urllib bila requests tidak ada."""

    def __init__(self, timeout: int = 45, retries: int = 3, backoff: float = 2.0) -> None:
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self._session = None
        if requests is not None:
            self._session = requests.Session()
            self._session.headers.update({"User-Agent": USER_AGENT})

    def get_text(self, url: str) -> str:
        last_err: Optional[Exception] = None
        for attempt in range(1, self.retries + 1):
            try:
                if self._session is not None:
                    resp = self._session.get(url, timeout=self.timeout)
                    resp.raise_for_status()
                    raw = resp.content
                else:
                    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                    with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                        raw = resp.read()
                try:
                    return raw.decode("utf-8")
                except UnicodeDecodeError:
                    return raw.decode("latin-1", errors="replace")
            except Exception as exc:
                last_err = exc
                if attempt < self.retries:
                    wait_s = self.backoff * attempt
                    logging.warning(
                        "Gagal fetch %s (percobaan %d/%d): %s — retry dalam %.1fs...",
                        url, attempt, self.retries, exc, wait_s,
                    )
                    time.sleep(wait_s)
        raise RuntimeError(f"Gagal mengunduh {url} setelah {self.retries} percobaan: {last_err}")


# ==============================================================================
# PARSER TABEL NOAA CPC
# ==============================================================================

def _extract_heading_issued(page_html: str) -> Tuple[Optional[str], Optional[int], Optional[int]]:
    h2_match = re.search(r"<h2[^>]*>(.*?)</h2>", page_html, flags=re.IGNORECASE | re.DOTALL)
    if h2_match:
        h2_text = _clean_ws(re.sub(r"<[^>]+>", " ", h2_match.group(1)))
        parsed = parse_issued_date(h2_text)
        if parsed[0] is not None:
            return parsed
    return parse_issued_date(re.sub(r"<[^>]+>", " ", page_html))


def parse_roni_realtime_latest(page_html: str, window: int = 12) -> List[Dict[str, Any]]:
    """Parse data RONI real-time terbaru (ERSSTv6) sebanyak `window` musim terakhir."""
    parser = StructuredTableParser()
    parser.feed(page_html)

    target_table = None
    for tbl in parser.tables:
        if "display:none" in tbl.get("style", "").replace(" ", "").lower():
            continue
        if len(tbl["rows"]) < 10:
            continue
        first_cells = [c["text"].upper() for c in tbl["rows"][0]["cells"]]
        if "YEAR" in first_cells and "DJF" in first_cells and "NDJ" in first_cells:
            target_table = tbl
            break

    if target_table is None:
        raise ValueError("Tabel data RONI real-time tidak ditemukan pada halaman NOAA.")

    records: List[Dict[str, Any]] = []
    for row in target_table["rows"]:
        if "cell-headings" in row.get("class", "").split():
            continue
        cells = row["cells"]
        if not cells or not re.fullmatch(r"\d{4}", cells[0]["text"]):
            continue
        year = int(cells[0]["text"])

        for idx, cell in enumerate(cells[1:]):
            if idx >= len(SEASONS_ORDER):
                break
            val_str = cell["text"].strip()
            if not val_str:
                continue
            try:
                val = float(val_str)
            except ValueError:
                continue

            season = SEASONS_ORDER[idx]
            center_month = SEASON_TO_CENTER_MONTH[season]
            span_classes = set(cell.get("span_classes", []))

            if "roni-warm" in span_classes:
                official_episode = "El Nino"
            elif "roni-cold" in span_classes:
                official_episode = "La Nina"
            else:
                official_episode = "Neutral"

            instant_phase, strength_category = classify_roni(val)
            records.append(
                {
                    "year": year,
                    "season": season,
                    "season_label": format_season_label(season, year),
                    "months": SEASON_MONTH_NAMES[season],
                    "center_month": center_month,
                    "center_date": f"{year:04d}-{center_month:02d}-15",
                    "roni_c": round(val, 2),
                    "official_episode": official_episode,
                    "instant_phase": instant_phase,
                    "strength_category": strength_category,
                    "is_preliminary_estimate": False,
                }
            )

    if not records:
        raise ValueError("Tidak ada baris numerik RONI yang berhasil diparse.")

    for rec in records[-2:]:
        rec["is_preliminary_estimate"] = True

    return records[-window:] if window > 0 else records


def parse_roni_outlook(page_html: str) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Parse tabel Official NOAA RONI Outlook (9 musim x 7 persentil: 5%..95%)."""
    issued_ym, issued_year, issued_month = _extract_heading_issued(page_html)

    parser = StructuredTableParser()
    parser.feed(page_html)

    target_table = next((t for t in parser.tables if t.get("id") == "outlook-table"), None)
    if target_table is None:
        for tbl in parser.tables:
            if tbl["rows"]:
                hdr = [c["text"] for c in tbl["rows"][0]["cells"]]
                if "Season" in hdr and "50%" in hdr:
                    target_table = tbl
                    break

    if target_table is None:
        raise ValueError("Tabel #outlook-table tidak ditemukan pada halaman RONI Outlook.")

    raw_rows = []
    for row in target_table["rows"]:
        if "cell-headings" in row.get("class", "").split():
            continue
        cells = row["cells"]
        if len(cells) < 8:
            continue
        season = cells[0]["text"].upper()
        if season not in SEASON_TO_CENTER_MONTH:
            continue
        months = cells[0]["tooltip"] or SEASON_MONTH_NAMES[season]
        vals = [float(cells[i]["text"]) for i in range(1, 8)]
        raw_rows.append((season, months, vals))

    if not raw_rows:
        raise ValueError("Tidak ada data prediksi yang berhasil diparse dari RONI Outlook.")

    resolved_dates = resolve_forecast_years([r[0] for r in raw_rows], issued_year, issued_month)

    records: List[Dict[str, Any]] = []
    for lead_idx, ((season, months, vals), (cy, cm)) in enumerate(
        zip(raw_rows, resolved_dates), start=1
    ):
        p05, p15, p25, p50, p75, p85, p95 = vals
        p50_phase, p50_strength = classify_roni(p50)
        records.append(
            {
                "issued_date": issued_ym or "",
                "lead_index": lead_idx,
                "season": season,
                "season_label": format_season_label(season, cy),
                "months": months,
                "center_year": cy,
                "center_month": cm,
                "center_date": f"{cy:04d}-{cm:02d}-15",
                "p05": p05,
                "p15": p15,
                "p25": p25,
                "p50": p50,
                "p75": p75,
                "p85": p85,
                "p95": p95,
                "p50_phase": p50_phase,
                "p50_strength": p50_strength,
            }
        )

    return issued_ym, records


def parse_enso_probabilities(page_html: str) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Parse tabel Official NOAA CPC ENSO Probabilities (La Nina, Neutral, El Nino %)."""
    issued_ym, issued_year, issued_month = _extract_heading_issued(page_html)

    parser = StructuredTableParser()
    parser.feed(page_html)

    target_table = next((t for t in parser.tables if t.get("id") == "probabilities-table"), None)
    if target_table is None:
        for tbl in parser.tables:
            if tbl["rows"]:
                hdr = " ".join(c["text"].lower() for c in tbl["rows"][0]["cells"])
                if "season" in hdr and "neutral" in hdr and len(tbl["rows"][0]["cells"]) == 4:
                    target_table = tbl
                    break

    if target_table is None:
        raise ValueError("Tabel #probabilities-table tidak ditemukan pada halaman ENSO Probabilities.")

    raw_rows = []
    for row in target_table["rows"]:
        if "cell-headings" in row.get("class", "").split():
            continue
        cells = row["cells"]
        if len(cells) < 4:
            continue
        season = cells[0]["text"].upper()
        if season not in SEASON_TO_CENTER_MONTH:
            continue
        la_nina = int(round(float(cells[1]["text"])))
        neutral = int(round(float(cells[2]["text"])))
        el_nino = int(round(float(cells[3]["text"])))
        raw_rows.append((season, la_nina, neutral, el_nino))

    if not raw_rows:
        raise ValueError("Tidak ada data probabilitas ENSO yang berhasil diparse.")

    resolved_dates = resolve_forecast_years([r[0] for r in raw_rows], issued_year, issued_month)

    records: List[Dict[str, Any]] = []
    for (season, la_nina, neutral, el_nino), (cy, cm) in zip(raw_rows, resolved_dates):
        dominant_phase, dominant_prob = max(
            [("El Nino", el_nino), ("Neutral", neutral), ("La Nina", la_nina)],
            key=lambda x: x[1],
        )
        records.append(
            {
                "season": season,
                "center_date": f"{cy:04d}-{cm:02d}-15",
                "la_nina_pct": la_nina,
                "neutral_pct": neutral,
                "el_nino_pct": el_nino,
                "dominant_phase": dominant_phase,
                "dominant_prob_pct": dominant_prob,
            }
        )

    return issued_ym, records


def parse_enso_strength_probabilities(page_html: str) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Parse tabel Official NOAA CPC ENSO Strength Probabilities (9 kategori kekuatan)."""
    issued_ym, issued_year, issued_month = _extract_heading_issued(page_html)

    parser = StructuredTableParser()
    parser.feed(page_html)

    target_table = next((t for t in parser.tables if t.get("id") == "probabilities-table"), None)
    if target_table is None:
        for tbl in parser.tables:
            if tbl["rows"] and len(tbl["rows"][0]["cells"]) == 10:
                target_table = tbl
                break

    if target_table is None:
        raise ValueError("Tabel #probabilities-table tidak ditemukan pada halaman ENSO Strengths.")

    raw_rows = []
    for row in target_table["rows"]:
        if "cell-headings" in row.get("class", "").split():
            continue
        cells = row["cells"]
        if len(cells) < 10:
            continue
        season = cells[0]["text"].upper()
        if season not in SEASON_TO_CENTER_MONTH:
            continue
        bins = [int(round(float(cells[i]["text"]))) for i in range(1, 10)]
        raw_rows.append((season, bins))

    if not raw_rows:
        raise ValueError("Tidak ada data strength probabilities yang berhasil diparse.")

    resolved_dates = resolve_forecast_years([r[0] for r in raw_rows], issued_year, issued_month)

    records: List[Dict[str, Any]] = []
    for (season, bins), (cy, cm) in zip(raw_rows, resolved_dates):
        rec: Dict[str, Any] = {
            "season": season,
            "center_date": f"{cy:04d}-{cm:02d}-15",
        }
        for (col_key, _), val in zip(STRENGTH_COLUMNS, bins):
            rec[col_key] = val

        best_idx = max(range(len(bins)), key=lambda i: bins[i])
        rec["dominant_strength"] = STRENGTH_COLUMNS[best_idx][1]
        rec["dominant_strength_prob_pct"] = bins[best_idx]
        records.append(rec)

    return issued_ym, records


def parse_soi_last30(raw_text: str) -> List[Dict[str, Any]]:
    """
    Parse data SOI real-time 30 hari terakhir dari Long Paddock Queensland:
    Last30daysSOIindexValues.ribs (Troup SOI, 1887-1989 base period).
    Kolom sumber: Date, Tahiti (hPa), Darwin (hPa), Daily**, 30 day Av.SOI, 90 day Av.SOI.
    """
    line_re = re.compile(
        r"^\s*(\d{1,2})-([A-Za-z]{3})-(\d{4})\s+"
        r"([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+"
        r"([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s*$"
    )
    records: List[Dict[str, Any]] = []
    for line in raw_text.splitlines():
        m = line_re.match(line)
        if not m:
            continue
        day = int(m.group(1))
        mon = MONTH_NAME_TO_NUM.get(m.group(2).lower())
        year = int(m.group(3))
        if mon is None:
            continue
        tahiti = float(m.group(4))
        darwin = float(m.group(5))
        daily_contrib = float(m.group(6))
        soi_30d = float(m.group(7))
        soi_90d = float(m.group(8))
        records.append(
            {
                "date": f"{year:04d}-{mon:02d}-{day:02d}",
                "tahiti_mslp_hpa": round(tahiti, 2),
                "darwin_mslp_hpa": round(darwin, 2),
                "soi_daily_contribution": round(daily_contrib, 2),
                "soi_30day_avg": round(soi_30d, 2),
                "soi_90day_avg": round(soi_90d, 2),
                "soi_30day_phase": classify_soi(soi_30d),
                "soi_90day_phase": classify_soi(soi_90d),
            }
        )

    if not records:
        raise ValueError("Tidak ada baris data SOI yang berhasil diparse dari Long Paddock.")

    records.sort(key=lambda r: r["date"])
    return records


def combine_forecast_tables(
    outlook_records: List[Dict[str, Any]],
    prob_records: List[Dict[str, Any]],
    strength_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Gabungkan tabel Outlook + Probabilities + Strength Probabilities per musim."""
    prob_by_key = {(r["season"], r["center_date"]): r for r in prob_records}
    str_by_key = {(r["season"], r["center_date"]): r for r in strength_records}

    combined: List[Dict[str, Any]] = []
    for o in outlook_records:
        key = (o["season"], o["center_date"])
        p = prob_by_key.get(key) or next((r for r in prob_records if r["season"] == o["season"]), {})
        s = str_by_key.get(key) or next((r for r in strength_records if r["season"] == o["season"]), {})

        row: Dict[str, Any] = {
            "issued_date": o["issued_date"],
            "lead_index": o["lead_index"],
            "season": o["season"],
            "season_label": o["season_label"],
            "months": o["months"],
            "center_year": o["center_year"],
            "center_month": o["center_month"],
            "center_date": o["center_date"],
            "roni_p05": o["p05"],
            "roni_p15": o["p15"],
            "roni_p25": o["p25"],
            "roni_p50": o["p50"],
            "roni_p75": o["p75"],
            "roni_p85": o["p85"],
            "roni_p95": o["p95"],
            "p50_phase": o["p50_phase"],
            "p50_strength": o["p50_strength"],
            "prob_la_nina_pct": p.get("la_nina_pct", ""),
            "prob_neutral_pct": p.get("neutral_pct", ""),
            "prob_el_nino_pct": p.get("el_nino_pct", ""),
            "dominant_phase": p.get("dominant_phase", ""),
            "dominant_prob_pct": p.get("dominant_prob_pct", ""),
        }
        for col_key, _ in STRENGTH_COLUMNS:
            row[f"str_{col_key}"] = s.get(col_key, "")
        row["dominant_strength"] = s.get("dominant_strength", "")
        row["dominant_strength_prob_pct"] = s.get("dominant_strength_prob_pct", "")
        combined.append(row)

    return combined


# ==============================================================================
# ATOMIC CSV WRITER
# ==============================================================================

def write_csv_atomic(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Tidak dapat menulis CSV kosong ke {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


# ==============================================================================
# PIPELINE UTAMA (3 FILE CSV UTAMA)
# ==============================================================================

def run_pipeline(
    output_dir: Path,
    latest_roni_window: int = 12,
    include_soi: bool = True,
    timeout: int = 45,
    retries: int = 3,
) -> None:
    """Jalankan pipeline pengambilan & ekspor 3 tabel CSV utama ENSO (RONI + SOI)."""
    client = HttpClient(timeout=timeout, retries=retries)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_steps = 5 if include_soi else 4

    logging.info("[1/%d] Mengambil data RONI Real-Time terbaru (ERSSTv6)...", total_steps)
    roni_latest = parse_roni_realtime_latest(
        client.get_text(URLS["roni_realtime"]),
        window=latest_roni_window,
    )
    logging.info(
        "      OK: %d musim terbaru (%s s.d. %s = %+.2f degC, %s)",
        len(roni_latest),
        roni_latest[0]["season_label"],
        roni_latest[-1]["season_label"],
        roni_latest[-1]["roni_c"],
        roni_latest[-1]["strength_category"],
    )

    logging.info("[2/%d] Mengambil Official NOAA RONI Outlook (Prediksi 9 musim)...", total_steps)
    outlook_issued, outlook_records = parse_roni_outlook(client.get_text(URLS["outlook"]))
    logging.info(
        "      OK: Issued %s, %d musim (%s s.d. %s)",
        outlook_issued,
        len(outlook_records),
        outlook_records[0]["season_label"],
        outlook_records[-1]["season_label"],
    )

    logging.info("[3/%d] Mengambil Official NOAA CPC ENSO Probabilities...", total_steps)
    prob_issued, prob_records = parse_enso_probabilities(client.get_text(URLS["probabilities"]))
    logging.info("      OK: Issued %s, %d musim", prob_issued, len(prob_records))

    logging.info("[4/%d] Mengambil Official NOAA CPC ENSO Strength Probabilities...", total_steps)
    str_issued, str_records = parse_enso_strength_probabilities(client.get_text(URLS["strengths"]))
    logging.info("      OK: Issued %s, %d musim", str_issued, len(str_records))

    combined_records = combine_forecast_tables(outlook_records, prob_records, str_records)

    write_csv_atomic(output_dir / "enso_roni_realtime_latest.csv", roni_latest)
    write_csv_atomic(output_dir / "enso_forecast_combined.csv", combined_records)

    if include_soi:
        logging.info("[5/%d] Mengambil SOI Real-Time 30 hari terakhir (Long Paddock)...", total_steps)
        soi_records = parse_soi_last30(client.get_text(URLS["soi_last30"]))
        write_csv_atomic(output_dir / "enso_soi_realtime.csv", soi_records)
        latest_soi = soi_records[-1]
        logging.info(
            "      OK: %d hari (%s s.d. %s | 30d=%+.2f [%s], 90d=%+.2f [%s])",
            len(soi_records),
            soi_records[0]["date"],
            latest_soi["date"],
            latest_soi["soi_30day_avg"],
            latest_soi["soi_30day_phase"],
            latest_soi["soi_90day_avg"],
            latest_soi["soi_90day_phase"],
        )

    logging.info("Selesai! Seluruh file CSV utama ENSO berhasil disimpan ke: %s", output_dir)


# ==============================================================================
# CLI ENTRY POINT
# ==============================================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate 2 tabel CSV utama ENSO RONI (real-time terbaru & prediksi/probabilitas "
            "terpadu 9 musim) dari NOAA CPC."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Direktori output CSV (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--latest-roni-window",
        type=int,
        default=12,
        help="Jumlah musim 3-bulanan terbaru pada enso_roni_realtime_latest.csv (default: 12).",
    )
    parser.add_argument(
        "--no-soi",
        action="store_true",
        help="Lewati pengambilan SOI real-time dari Long Paddock Queensland.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=45,
        help="HTTP request timeout dalam detik (default: 45).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Jumlah percobaan ulang HTTP saat gagal (default: 3).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Tampilkan hanya peringatan dan error.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    try:
        run_pipeline(
            output_dir=args.output_dir,
            latest_roni_window=args.latest_roni_window,
            include_soi=not args.no_soi,
            timeout=args.timeout,
            retries=args.retries,
        )
        return 0
    except Exception as exc:
        logging.error("Pipeline ENSO gagal: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
