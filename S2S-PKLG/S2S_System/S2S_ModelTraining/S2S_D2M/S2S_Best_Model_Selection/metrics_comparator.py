"""
================================================================================
📊 S2S BEST MODEL SELECTION - METRICS COMPARATOR
================================================================================
Modul pembaca dan pembanding metrik evaluasi model deep learning SRDRN.
Mendukung pembacaan format Excel (.xlsx) dengan zero-dependency XML parsing
maupun format fallback CSV (metrics_continuous_*.csv & metrics_threshold_*.csv).
Melakukan evaluasi head-to-head multi-metrik secara komprehensif.
"""

import os
import zipfile
import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List, Union

import polars as pl
import numpy as np

try:
    from .config import (
        PRECIP_THRESHOLDS,
        METRIC_DIRECTIONS,
        METRIC_WEIGHTS,
        MIN_IMPROVEMENT_THRESHOLD,
    )
except (ImportError, ValueError):
    from config import (
        PRECIP_THRESHOLDS,
        METRIC_DIRECTIONS,
        METRIC_WEIGHTS,
        MIN_IMPROVEMENT_THRESHOLD,
    )


def read_xlsx_sheet_builtin(xlsx_path: Union[str, Path], sheet_name: str) -> Optional[List[List[str]]]:
    """
    Pembaca lembar kerja Excel (.xlsx) mandiri berbasis zipfile + XML ElementTree.
    Berfungsi tanpa memerlukan dependency eksternal seperti openpyxl atau fastexcel.
    """
    p = Path(xlsx_path)
    if not p.exists() or not p.is_file():
        return None

    try:
        with zipfile.ZipFile(p) as z:
            ns = {
                "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
                "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
            }
            if "xl/workbook.xml" not in z.namelist() or "xl/_rels/workbook.xml.rels" not in z.namelist():
                return None

            wb_xml = ET.fromstring(z.read("xl/workbook.xml"))
            rels_xml = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))

            rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels_xml}
            sheet_target = None
            for s in wb_xml.findall("main:sheets/main:sheet", ns):
                if s.attrib["name"] == sheet_name:
                    r_id = s.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
                    sheet_target = rel_map.get(r_id)
                    break

            if not sheet_target:
                return None

            shared_strings = []
            if "xl/sharedStrings.xml" in z.namelist():
                ss_xml = ET.fromstring(z.read("xl/sharedStrings.xml"))
                for si in ss_xml.findall("main:si", ns):
                    t = si.find("main:t", ns)
                    shared_strings.append(t.text if t is not None else "")

            sheet_path = "xl/" + sheet_target if not sheet_target.startswith("xl/") else sheet_target
            if sheet_path not in z.namelist():
                return None

            sheet_xml = ET.fromstring(z.read(sheet_path))
            rows = []
            for row in sheet_xml.findall("main:sheetData/main:row", ns):
                r_data = []
                for c in row.findall("main:c", ns):
                    v = c.find("main:v", ns)
                    val = v.text if v is not None else ""
                    c_type = c.attrib.get("t", "")
                    if c_type == "s" and val.isdigit() and int(val) < len(shared_strings):
                        val = shared_strings[int(val)]
                    r_data.append(val)
                if any(cell != "" for cell in r_data):
                    rows.append(r_data)
            return rows
    except Exception as e:
        logging.warning(f"Error parsing xlsx {xlsx_path} sheet {sheet_name}: {e}")
        return None


def parse_model_evaluation_metrics(
    model_folder: Union[str, Path],
    gcm_name: str,
    step: int,
) -> Optional[Dict[str, Any]]:
    """
    Membaca seluruh metrik evaluasi model (Continuous & Threshold) dari folder target.
    Mendukung file utama metrics_{GCM}_{STEP}.xlsx maupun CSV fallback.
    """
    folder = Path(model_folder)
    xlsx_file = folder / f"metrics_{gcm_name}_{step}.xlsx"
    cont_csv = folder / f"metrics_continuous_{gcm_name}_{step}.csv"
    thresh_csv = folder / f"metrics_threshold_{gcm_name}_{step}.csv"

    cont_metrics: Dict[str, float] = {}
    thresh_metrics: Dict[float, Dict[str, float]] = {}

    # 1. Coba baca dari Excel
    if xlsx_file.exists():
        # Continuous Sheet
        cont_rows = read_xlsx_sheet_builtin(xlsx_file, "Continuous Metrics")
        if cont_rows and len(cont_rows) > 1:
            for row in cont_rows[1:]:
                if len(row) >= 2 and row[0] and row[1]:
                    try:
                        cont_metrics[row[0].strip().upper()] = float(row[1])
                    except ValueError:
                        pass

        # Threshold Sheet
        thresh_rows = read_xlsx_sheet_builtin(xlsx_file, "Threshold-Dependent Metrics")
        if thresh_rows and len(thresh_rows) > 1:
            headers = [h.strip() for h in thresh_rows[0]]
            for row in thresh_rows[1:]:
                if len(row) >= len(headers) and row[0]:
                    try:
                        th_val = float(row[0])
                        th_dict = {}
                        for h_idx, h_name in enumerate(headers[1:], start=1):
                            if h_idx < len(row) and row[h_idx] != "" and row[h_idx].lower() != "nan":
                                try:
                                    th_dict[h_name] = float(row[h_idx])
                                except ValueError:
                                    pass
                        thresh_metrics[th_val] = th_dict
                    except ValueError:
                        pass

    # 2. Fallback baca dari CSV jika Excel tidak ada atau kosong
    if not cont_metrics and cont_csv.exists():
        try:
            df_cont = pl.read_csv(cont_csv)
            for r in df_cont.iter_rows(named=True):
                m_name = str(r.get("Metric", "")).strip().upper()
                m_val = float(r.get("Value", 0.0))
                cont_metrics[m_name] = m_val
        except Exception:
            pass

    if not thresh_metrics and thresh_csv.exists():
        try:
            df_th = pl.read_csv(thresh_csv)
            for r in df_th.iter_rows(named=True):
                th_col = [c for c in r.keys() if "Threshold" in c][0]
                th_val = float(r[th_col])
                th_dict = {}
                for k, v in r.items():
                    if k != th_col and v is not None:
                        try:
                            th_dict[k] = float(v)
                        except (ValueError, TypeError):
                            pass
                thresh_metrics[th_val] = th_dict
        except Exception:
            pass

    if not cont_metrics and not thresh_metrics:
        return None

    # Agregasi Ringkasan Kategorikal (Rata-rata CSI, ETS, POD, FAR di ambang 1.0, 2.5, 10.0, 20.0, 50.0 mm)
    cat_summary: Dict[str, float] = {}
    for metric_name in ["CSI", "ETS", "POD", "FAR", "Accuracy"]:
        vals = []
        for th, metrics in thresh_metrics.items():
            if th in PRECIP_THRESHOLDS and metric_name in metrics:
                vals.append(metrics[metric_name])
            elif metric_name in metrics:
                vals.append(metrics[metric_name])
        if vals:
            cat_summary[metric_name] = float(np.mean(vals))

    return {
        "gcm": gcm_name,
        "step": step,
        "continuous": cont_metrics,
        "threshold": thresh_metrics,
        "categorical_summary": cat_summary,
    }


class MetricsComparator:
    """
    Kelas pembanding evaluasi model antara versi Candidate (MODEL/) dan versi Operasional (S2S_Ops/).
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = weights or METRIC_WEIGHTS
        self.directions = METRIC_DIRECTIONS

    def compare_models(
        self,
        candidate_eval: Optional[Dict[str, Any]],
        ops_eval: Optional[Dict[str, Any]],
        gcm_name: str,
        step: int,
    ) -> Dict[str, Any]:
        """
        Membandingkan dua versi model (Candidate vs Operational Ops) untuk suatu GCM dan Step.
        Mengembalikan struktur perbandingan lengkap, delta metrik, skor komposit, dan pemenang.
        """
        # Kasus 1: Model Candidate tidak ditemukan
        if not candidate_eval:
            return {
                "gcm": gcm_name,
                "step": step,
                "status": "NO_CANDIDATE_MODEL",
                "winner": "CURRENT_OPS" if ops_eval else "NONE",
                "decision": "KEEP_CURRENT_OPS",
                "rationale": "Model kandidat baru belum dilatih atau file metrik tidak ditemukan.",
                "composite_score": 0.0,
                "metrics_delta": {},
            }

        # Kasus 2: Model Ops belum ada (Inisiasi model pertama)
        if not ops_eval:
            return {
                "gcm": gcm_name,
                "step": step,
                "status": "INITIAL_DEPLOYMENT",
                "winner": "NEW_VERSION",
                "decision": "PROMOTE_NEW_VERSION",
                "rationale": "Belum ada model operasional di S2S_Ops. Model baru langsung dipromosikan.",
                "composite_score": 1.0,
                "candidate_metrics": candidate_eval.get("continuous", {}),
                "metrics_delta": {},
            }

        cand_cont = candidate_eval.get("continuous", {})
        ops_cont = ops_eval.get("continuous", {})
        cand_cat = candidate_eval.get("categorical_summary", {})
        ops_cat = ops_eval.get("categorical_summary", {})

        metrics_delta: Dict[str, Dict[str, float]] = {}
        weighted_score_components: Dict[str, float] = {}
        wins_new = 0
        wins_ops = 0
        total_compared = 0

        # Evaluasi Continuous Metrics (RMSE, MAE, CC, R2, KGE)
        for m_name, higher_is_better in [
            ("RMSE", False),
            ("MAE", False),
            ("CC", True),
            ("R2", True),
            ("KGE", True),
        ]:
            if m_name in cand_cont and m_name in ops_cont:
                c_val = cand_cont[m_name]
                o_val = ops_cont[m_name]
                if c_val is None or o_val is None or np.isnan(c_val) or np.isnan(o_val):
                    continue

                # Hitung relative improvement
                if not higher_is_better:
                    # Lower is better (RMSE, MAE): delta = (ops - cand) / max(ops, 1e-6)
                    delta_rel = (o_val - c_val) / max(abs(o_val), 1e-6)
                    is_improvement = c_val < o_val
                else:
                    # Higher is better (CC, R2, KGE): delta = cand - ops
                    delta_rel = c_val - o_val
                    is_improvement = c_val > o_val

                metrics_delta[m_name] = {
                    "candidate": round(c_val, 4),
                    "operational": round(o_val, 4),
                    "delta_relative": round(delta_rel, 4),
                    "is_better": is_improvement,
                }

                w = self.weights.get(m_name, 0.1)
                weighted_score_components[m_name] = w * np.clip(delta_rel, -1.0, 1.0)

                if is_improvement:
                    wins_new += 1
                else:
                    wins_ops += 1
                total_compared += 1

        # Evaluasi Categorical Metrics (CSI, ETS, POD, FAR)
        for m_name, higher_is_better in [
            ("CSI", True),
            ("ETS", True),
            ("POD", True),
            ("FAR", False),
        ]:
            if m_name in cand_cat and m_name in ops_cat:
                c_val = cand_cat[m_name]
                o_val = ops_cat[m_name]
                if c_val is None or o_val is None or np.isnan(c_val) or np.isnan(o_val):
                    continue

                if not higher_is_better:
                    # Lower is better (FAR)
                    delta_rel = o_val - c_val
                    is_improvement = c_val < o_val
                else:
                    # Higher is better (CSI, ETS, POD)
                    delta_rel = c_val - o_val
                    is_improvement = c_val > o_val

                metrics_delta[m_name] = {
                    "candidate": round(c_val, 4),
                    "operational": round(o_val, 4),
                    "delta_relative": round(delta_rel, 4),
                    "is_better": is_improvement,
                }

                w = self.weights.get(m_name, 0.1)
                weighted_score_components[m_name] = w * np.clip(delta_rel, -1.0, 1.0)

                if is_improvement:
                    wins_new += 1
                else:
                    wins_ops += 1
                total_compared += 1

        valid_components = [v for v in weighted_score_components.values() if not np.isnan(v)]
        composite_score = float(sum(valid_components)) if valid_components else 0.0

        # Penentuan Pemenang Berdasarkan Skor Komposit & Mayoritas Metrik
        # Model baru menang jika composite score > threshold ATAU memenangkan mayoritas metrik kunci
        is_new_better = (composite_score > MIN_IMPROVEMENT_THRESHOLD) and (wins_new >= wins_ops)

        if is_new_better:
            winner = "NEW_VERSION"
            decision = "PROMOTE_NEW_VERSION"
            rationale = (
                f"Model Baru unggul dengan Composite Score = +{composite_score:.4f} "
                f"dan memenangkan {wins_new}/{total_compared} metrik."
            )
        else:
            winner = "CURRENT_OPS"
            decision = "KEEP_CURRENT_OPS"
            rationale = (
                f"Model Operasional Lama tetap lebih baik (Composite Score = {composite_score:.4f}, "
                f"Model Lama memenangkan {wins_ops}/{total_compared} metrik)."
            )

        return {
            "gcm": gcm_name,
            "step": step,
            "status": "COMPARED",
            "winner": winner,
            "decision": decision,
            "rationale": rationale,
            "composite_score": round(composite_score, 4),
            "wins_new": wins_new,
            "wins_ops": wins_ops,
            "total_metrics": total_compared,
            "metrics_delta": metrics_delta,
            "candidate_continuous": cand_cont,
            "ops_continuous": ops_cont,
        }
