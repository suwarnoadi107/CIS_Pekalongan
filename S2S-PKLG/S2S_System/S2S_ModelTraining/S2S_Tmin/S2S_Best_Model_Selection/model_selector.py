"""
================================================================================
🏆 S2S BEST MODEL SELECTION - MASTER SELECTION & PROMOTION ENGINE
================================================================================
Mesin utama orkestrasi pembanding model, penentu keputusan model terbaik,
manajemen backup versi lama ke MODEL/Last_Version/, dan promosi model baru ke
S2S_Ops/GCM_S2S_Downscale/ (Model/ & MeanStd/).
"""

import os
import shutil
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import polars as pl
import numpy as np

try:
    from .config import (
        MODEL_DIR,
        MEANSTD_DIR,
        VIZ_DIR,
        OPS_MODEL_DIR,
        OPS_MEANSTD_DIR,
        LAST_VERSION_MODEL_DIR,
        LAST_VERSION_MEANSTD_DIR,
        LAST_VERSION_DIR,
        DEFAULT_GCMS,
        DEFAULT_STEP_START,
        DEFAULT_STEP_END,
        PRIMARY_MEANSTD_PREFIX,
    )
    from .backup_manager import (
        backup_training_workspace,
        backup_ops_model_and_meanstd,
        get_file_timestamp,
    )
    from .metrics_comparator import (
        MetricsComparator,
        parse_model_evaluation_metrics,
    )
except (ImportError, ValueError):
    from config import (
        MODEL_DIR,
        MEANSTD_DIR,
        VIZ_DIR,
        OPS_MODEL_DIR,
        OPS_MEANSTD_DIR,
        LAST_VERSION_MODEL_DIR,
        LAST_VERSION_MEANSTD_DIR,
        LAST_VERSION_DIR,
        DEFAULT_GCMS,
        DEFAULT_STEP_START,
        DEFAULT_STEP_END,
        PRIMARY_MEANSTD_PREFIX,
    )
    from backup_manager import (
        backup_training_workspace,
        backup_ops_model_and_meanstd,
        get_file_timestamp,
    )
    from metrics_comparator import (
        MetricsComparator,
        parse_model_evaluation_metrics,
    )


class S2SBestModelSelector:
    """
    Kelas pengendali seleksi model terbaik dan promosi ke operasional S2S_Ops.
    """

    def __init__(
        self,
        gcms: Optional[List[str]] = None,
        step_range: Optional[Tuple[int, int]] = None,
        dry_run: bool = False,
        force_promote: bool = False,
    ):
        self.gcms = gcms or DEFAULT_GCMS
        self.step_start, self.step_end = step_range or (DEFAULT_STEP_START, DEFAULT_STEP_END)
        self.dry_run = dry_run
        self.force_promote = force_promote
        self.comparator = MetricsComparator()

    def run_selection_pipeline(self) -> Dict[str, Any]:
        """
        Menjalankan seluruh alur seleksi model terbaik:
        1. Memindai dan membandingkan seluruh model kandidat (MODEL/) vs operasional (S2S_Ops/).
        2. Menentukan pemenang per GCM dan Step.
        3. Mengeksekusi backup dan promosi file jika model baru menang.
        4. Menghasilkan laporan komparasi terperinci (.xlsx & .csv).
        """
        print("\n" + "=" * 80)
        print("🔍 S2S BEST MODEL SELECTION - EVALUASI & BENCHMARKING OPERASIONAL")
        print("=" * 80)
        print(f"Target GCMs    : {self.gcms}")
        print(f"Step Range     : Step {self.step_start} s.d. Step {self.step_end}")
        print(f"Mode Operasi   : {'[DRY RUN - Simulasi]' if self.dry_run else '[LIVE - Eksekusi & Promosi]'}")
        if self.force_promote:
            print("Force Promote  : AKTIF (Model kandidat akan langsung dipromosikan)")

        comparison_results: List[Dict[str, Any]] = []
        promoted_count = 0
        retained_count = 0
        skipped_count = 0

        for gcm in self.gcms:
            print(f"\n" + "-" * 80)
            print(f"📡 MEMBANDINGKAN MODEL GCM: {gcm}")
            print("-" * 80)

            for step in range(self.step_start, self.step_end + 1):
                # 1. Baca evaluasi dari MODEL/ (Candidate) dan S2S_Ops/ (Operational)
                cand_eval = parse_model_evaluation_metrics(MODEL_DIR, gcm, step)
                ops_eval = parse_model_evaluation_metrics(OPS_MODEL_DIR, gcm, step)

                if not cand_eval and not ops_eval:
                    skipped_count += 1
                    continue

                # 2. Bandingkan metrik
                res = self.comparator.compare_models(cand_eval, ops_eval, gcm, step)

                if self.force_promote and cand_eval:
                    res["winner"] = "NEW_VERSION"
                    res["decision"] = "PROMOTE_NEW_VERSION"
                    res["rationale"] = "Force Promote diaktifkan oleh pengguna."

                comparison_results.append(res)

                # 3. Tampilkan ringkasan singkat di console
                cand_rmse = cand_eval.get("continuous", {}).get("RMSE", "N/A") if cand_eval else "N/A"
                ops_rmse = ops_eval.get("continuous", {}).get("RMSE", "N/A") if ops_eval else "N/A"
                cand_cc = cand_eval.get("continuous", {}).get("CC", "N/A") if cand_eval else "N/A"
                ops_cc = ops_eval.get("continuous", {}).get("CC", "N/A") if ops_eval else "N/A"

                win_label = f"✨ [PROMOSI BARU]" if res["decision"] == "PROMOTE_NEW_VERSION" else f"🛡️ [PERTAHANKAN OPS]"
                print(
                    f"[{gcm} Step {step:02d}] {win_label} | "
                    f"RMSE (New/Ops): {cand_rmse} / {ops_rmse} | "
                    f"CC (New/Ops): {cand_cc} / {ops_cc} | "
                    f"Score: {res.get('composite_score', 0.0):+.4f}"
                )

        # 4. Eksekusi Promosi & Pencadangan
        print("\n" + "=" * 80)
        print("⚙️ MENGEKSEKUSI KEPUTUSAN PROMOSI & PENCADANGAN FILE")
        print("=" * 80)

        for res in comparison_results:
            gcm = res["gcm"]
            step = res["step"]
            decision = res["decision"]

            if decision == "PROMOTE_NEW_VERSION":
                promoted_count += 1
                if not self.dry_run:
                    self._promote_candidate_model(gcm, step)
                else:
                    print(f"  [Simulasi] Model {gcm} Step {step} akan dipromosikan ke S2S_Ops (Versi lama akan dicadangkan).")
            elif decision == "KEEP_CURRENT_OPS":
                retained_count += 1
                if not self.dry_run:
                    self._retain_current_ops_model(gcm, step)
                else:
                    print(f"  [Tetap] Model {gcm} Step {step} di S2S_Ops dipertahankan (Versi lama lebih unggul).")

        # 5. Buat Laporan Komparasi Terpadu
        report_files = self._generate_selection_reports(comparison_results)

        print("\n" + "=" * 80)
        print("📊 RINGKASAN SELEKSI BEST MODEL SELESAI")
        print("=" * 80)
        print(f"Total Model Dievaluasi : {len(comparison_results)}")
        print(f"Model Baru Dipromosikan: {promoted_count}")
        print(f"Model Lama Dipertahankan: {retained_count}")
        print(f"Laporan Komparasi Excel : {report_files.get('excel', 'N/A')}")
        print(f"Laporan Komparasi CSV   : {report_files.get('csv', 'N/A')}")

        return {
            "total_evaluated": len(comparison_results),
            "promoted_count": promoted_count,
            "retained_count": retained_count,
            "reports": report_files,
            "results": comparison_results,
        }

    def _promote_candidate_model(self, gcm_name: str, step: int) -> None:
        """
        Mempromosikan model baru pemenang:
        1. Mencadangkan file model dan mean/std lama dari S2S_Ops/ ke MODEL/Last_Version/.
        2. Menyalin file model baru dari MODEL/Model/ ke S2S_Ops/GCM_S2S_Downscale/Model/.
        3. Menyalin file mean/std baru dari MODEL/MeanStd/ ke S2S_Ops/GCM_S2S_Downscale/MeanStd/.
        """
        print(f"\n[*] Memproses Promosi: {gcm_name} Step {step}...")

        # 1. Backup file lama di S2S_Ops
        backup_summary = backup_ops_model_and_meanstd(gcm_name, step, verbose=True)

        # 2. Copy file model baru dari MODEL/Model/ ke S2S_Ops/GCM_S2S_Downscale/Model/
        model_files_to_copy = [
            f"srdrn_{gcm_name}_{step}.pth",
            f"metrics_{gcm_name}_{step}.xlsx",
            f"metrics_continuous_{gcm_name}_{step}.csv",
            f"metrics_threshold_{gcm_name}_{step}.csv",
            f"log_train_srdrn_{gcm_name}_{step}.csv",
            f"hist_train_srdrn_{gcm_name}_{step}.png",
        ]

        for fname in model_files_to_copy:
            src = MODEL_DIR / fname
            dst = OPS_MODEL_DIR / fname
            if src.exists() and src.is_file():
                if dst.is_symlink() or dst.exists():
                    try:
                        dst.unlink()
                    except Exception:
                        pass
                shutil.copy2(str(src), str(dst))
                print(f"  [✓] Salin Model ke Ops: {fname} -> S2S_Ops/.../Model/")

        # 3. Copy file mean/std baru dari MODEL/MeanStd/ ke S2S_Ops/GCM_S2S_Downscale/MeanStd/
        meanstd_files_to_copy = [
            f"NonPrecip_{gcm_name}_{step}.csv",
            f"{PRIMARY_MEANSTD_PREFIX}_{gcm_name}_{step}.csv",
            "normalization_registry.parquet",
        ]

        for fname in meanstd_files_to_copy:
            src = MEANSTD_DIR / fname
            dst = OPS_MEANSTD_DIR / fname
            if src.exists() and src.is_file():
                if dst.is_symlink() or dst.exists():
                    try:
                        dst.unlink()
                    except Exception:
                        pass
                shutil.copy2(str(src), str(dst))
                print(f"  [✓] Salin MeanStd ke Ops: {fname} -> S2S_Ops/.../MeanStd/")

    def _retain_current_ops_model(self, gcm_name: str, step: int) -> None:
        """
        Jika model operasional saat ini di S2S_Ops/ lebih unggul daripada kandidat baru di MODEL/:
        1. Arsipkan file kandidat baru di MODEL/ ke MODEL/Last_Version/ (jika bukan file yang sama).
        2. Sinkronkan file pemenang dari S2S_Ops/ kembali ke MODEL/ agar MODEL/Model/ dan S2S_Ops/
           selalu 100% seragam memegang bobot model terbaik.
        """
        print(f"  [Tetap] Model {gcm_name} Step {step} di S2S_Ops dipertahankan (Versi lama lebih unggul).")
        ops_pth = OPS_MODEL_DIR / f"srdrn_{gcm_name}_{step}.pth"
        cand_pth = MODEL_DIR / f"srdrn_{gcm_name}_{step}.pth"
        if not ops_pth.exists() or ops_pth.is_symlink():
            return
        try:
            if cand_pth.exists() and ops_pth.resolve() == cand_pth.resolve():
                return
        except Exception:
            pass

        model_files = [
            f"srdrn_{gcm_name}_{step}.pth",
            f"metrics_{gcm_name}_{step}.xlsx",
            f"metrics_continuous_{gcm_name}_{step}.csv",
            f"metrics_threshold_{gcm_name}_{step}.csv",
            f"log_train_srdrn_{gcm_name}_{step}.csv",
            f"hist_train_srdrn_{gcm_name}_{step}.png",
        ]
        for fname in model_files:
            src_ops = OPS_MODEL_DIR / fname
            dst_cand = MODEL_DIR / fname
            if src_ops.exists() and not src_ops.is_symlink():
                if dst_cand.exists() and not dst_cand.is_symlink():
                    ts = get_file_timestamp(dst_cand)
                    LAST_VERSION_MODEL_DIR.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(dst_cand), str(LAST_VERSION_MODEL_DIR / f"CANDIDATE_{ts}_{fname}"))
                shutil.copy2(str(src_ops), str(dst_cand))

        meanstd_files = [
            f"NonPrecip_{gcm_name}_{step}.csv",
            f"{PRIMARY_MEANSTD_PREFIX}_{gcm_name}_{step}.csv",
        ]
        for fname in meanstd_files:
            src_ops = OPS_MEANSTD_DIR / fname
            dst_cand = MEANSTD_DIR / fname
            if src_ops.exists() and not src_ops.is_symlink():
                if dst_cand.exists() and not dst_cand.is_symlink():
                    ts = get_file_timestamp(dst_cand)
                    LAST_VERSION_MEANSTD_DIR.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(dst_cand), str(LAST_VERSION_MEANSTD_DIR / f"CANDIDATE_{ts}_{fname}"))
                shutil.copy2(str(src_ops), str(dst_cand))

    def _generate_selection_reports(self, results: List[Dict[str, Any]]) -> Dict[str, Path]:
        """
        Menghasilkan tabel laporan komparasi model lengkap dalam format Excel dan CSV.
        """
        report_rows = []
        for r in results:
            gcm = r["gcm"]
            step = r["step"]
            winner = r["winner"]
            decision = r["decision"]
            score = r.get("composite_score", 0.0)

            c_cont = r.get("candidate_continuous", {})
            o_cont = r.get("ops_continuous", {})

            row = {
                "GCM": gcm,
                "Step": step,
                "Decision": decision,
                "Winner": winner,
                "Composite_Score": score,
                "Candidate_RMSE": c_cont.get("RMSE", None),
                "Ops_RMSE": o_cont.get("RMSE", None),
                "Candidate_MAE": c_cont.get("MAE", None),
                "Ops_MAE": o_cont.get("MAE", None),
                "Candidate_CC": c_cont.get("CC", None),
                "Ops_CC": o_cont.get("CC", None),
                "Candidate_R2": c_cont.get("R2", None),
                "Ops_R2": o_cont.get("R2", None),
                "Candidate_KGE": c_cont.get("KGE", None),
                "Ops_KGE": o_cont.get("KGE", None),
                "Rationale": r.get("rationale", ""),
            }
            report_rows.append(row)

        if not report_rows:
            return {}

        df_report = pl.DataFrame(report_rows)

        # Simpan CSV
        csv_path = Path(__file__).resolve().parent / "best_model_selection_report.csv"
        csv_model_root = MODEL_DIR.parent / "best_model_selection_report.csv"
        df_report.write_csv(csv_path)
        df_report.write_csv(csv_model_root)

        # Simpan Excel
        excel_path = Path(__file__).resolve().parent / "best_model_selection_report.xlsx"
        excel_model_root = MODEL_DIR.parent / "best_model_selection_report.xlsx"

        try:
            import xlsxwriter
            with xlsxwriter.Workbook(str(excel_path)) as wb:
                df_report.write_excel(workbook=wb, worksheet="Selection Report")
            with xlsxwriter.Workbook(str(excel_model_root)) as wb:
                df_report.write_excel(workbook=wb, worksheet="Selection Report")
        except Exception:
            pass

        return {
            "csv": csv_path,
            "excel": excel_path if excel_path.exists() else csv_path,
        }


def evaluate_and_promote_step(
    gcm: str,
    step: int,
    dry_run: bool = False,
    force_promote: bool = False,
) -> Dict[str, Any]:
    """Helper fungsi untuk mengevaluasi dan mempromosikan model step tertentu ke operasional."""
    selector = S2SBestModelSelector(
        gcms=[gcm],
        step_range=(step, step),
        dry_run=dry_run,
        force_promote=force_promote,
    )
    return selector.run_selection_pipeline()

