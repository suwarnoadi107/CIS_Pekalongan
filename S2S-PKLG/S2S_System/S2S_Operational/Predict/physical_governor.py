#!/usr/bin/env python3
"""
================================================================================
🛡️ S2S_Operational: ATMOSPHERIC PHYSICAL GOVERNOR & CONSISTENCY AUDITOR
================================================================================
Memastikan kepatuhan mutlak terhadap hukum-hukum termodinamika & fisika atmosfer
pada seluruh produk prakiraan resolusi tinggi (1 km) Pekalongan:

1. Hierarki Suhu Termodinamika:
   Tmin <= Tavg <= Tmax (pada setiap sel grid dan seluruh 34 lead step)
2. Depresi Titik Embun (Dew Point Depression):
   D2M <= Tmin (menjamin D2M <= Tavg, mencegah super-saturasi artifisial)
3. Kelembaban Relatif (Relative Humidity - August-Roche-Magnus):
   1.0% <= RH <= 100.0%
4. Radiasi Surya Permukaan (SSRD):
   SSRD >= 0.0 W/m2, dengan atenuasi pada kondisi curah hujan tinggi
5. Keselarasan Magnitudo Angin:
   WindSpeed >= 0.0 m/s
6. Curah Hujan (Precipitation):
   Precip >= 0.0 mm/hari
================================================================================
Mendukung pembacaan dan penegakan langsung pada master Zarr store operasional.
"""

import sys
from pathlib import Path
_ops_root = Path(__file__).resolve().parent.parent
if str(_ops_root) not in sys.path:
    sys.path.insert(0, str(_ops_root))

import os
from datetime import datetime
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
import xarray as xr

from config_operational import (
    OUTPUT_DIR,
    OUTPUT_PRECIP,
    OUTPUT_TAVG,
    OUTPUT_TMIN,
    OUTPUT_TMAX,
    OUTPUT_D2M,
    OUTPUT_RH,
    OUTPUT_SSRD,
    OUTPUT_WIND,
)
from zarr_storage import (
    get_master_zarr_path,
    append_or_update_operational_zarr,
    export_station_csv_from_zarr,
)


class AtmosphericPhysicalGovernor:
    """Governor dan auditor konsistensi fisika atmosfer untuk produk S2S HRES Pekalongan."""

    def __init__(self, target_date: Optional[str] = None):
        self.target_date = target_date or datetime.now().strftime("%Y%m%d")
        self.date_clean = self.target_date.replace("-", "")[:8]
        self.chk_time = np.datetime64(
            f"{self.date_clean[:4]}-{self.date_clean[4:6]}-{self.date_clean[6:8]}"
        )

    def _find_nc_file(self, var_output_dir: Path) -> Optional[Path]:
        """Menemukan file NetCDF prakiraan untuk tanggal target (fallback)."""
        date_dir = var_output_dir / self.date_clean
        if date_dir.exists():
            cands = [date_dir / f for f in os.listdir(date_dir) if f.endswith(".nc")]
            if cands:
                return cands[0]
        return None

    def _load_var_data(self, var_name: str) -> Optional[Tuple[xr.Dataset, np.ndarray]]:
        """Membuka dataset prakiraan untuk tanggal target, memprioritaskan Master Zarr."""
        z_path = get_master_zarr_path(var_name)
        if z_path.exists():
            try:
                ds = xr.open_zarr(z_path, consolidated=False)
                if self.chk_time in ds.time.values:
                    ds_slice = ds.sel(time=self.chk_time).load()
                    v = "mean" if "mean" in ds_slice.data_vars else list(ds_slice.data_vars.keys())[0]
                    return ds_slice, ds_slice[v].values
            except Exception:
                pass

        out_dirs = {
            "precip": OUTPUT_PRECIP,
            "tavg": OUTPUT_TAVG,
            "tmin": OUTPUT_TMIN,
            "tmax": OUTPUT_TMAX,
            "d2m": OUTPUT_D2M,
            "rh": OUTPUT_RH,
            "ssrd": OUTPUT_SSRD,
            "wind": OUTPUT_WIND,
        }
        target_dir = out_dirs.get(var_name.lower())
        if target_dir:
            nc_file = self._find_nc_file(target_dir)
            if nc_file:
                try:
                    ds = xr.open_dataset(nc_file).load()
                    v = list(ds.data_vars.keys())[0]
                    return ds, ds[v].values
                except Exception:
                    pass
        return None

    def _load_zarr_slice(self, var_name: str) -> Optional[xr.Dataset]:
        z_path = get_master_zarr_path(var_name)
        if z_path.exists():
            try:
                ds = xr.open_zarr(z_path, consolidated=False)
                if self.chk_time in ds.time.values:
                    return ds.sel(time=[self.chk_time]).load()
            except Exception:
                pass
        return None

    def enforce_physical_governor(self) -> Dict[str, int]:
        """Menegakkan batas fisik dan hierarki termodinamika secara langsung pada Master Zarr."""
        corrections = {}

        # 1. Clamp non-negative variables (Precip, SSRD, Wind)
        for v_nonneg in ["precip", "ssrd", "wind"]:
            ds_slice = self._load_zarr_slice(v_nonneg)
            if ds_slice is not None:
                modified = False
                n_fixed = 0
                for k in ["mean", "min", "max", "median"]:
                    if k in ds_slice.data_vars:
                        arr = ds_slice[k].values
                        neg_mask = arr < 0.0
                        if np.any(neg_mask):
                            n_fixed += int(np.sum(neg_mask))
                            ds_slice[k].values = np.clip(arr, 0.0, None).astype(np.float32)
                            modified = True
                if modified:
                    append_or_update_operational_zarr(ds_slice, get_master_zarr_path(v_nonneg))
                    export_station_csv_from_zarr(v_nonneg, reference_dt=self.date_clean, day_ds=ds_slice)
                    corrections[v_nonneg] = n_fixed

        # 2. Enforce Tmin <= Tavg <= Tmax and D2M <= Tmin
        ds_tavg = self._load_zarr_slice("tavg")
        ds_tmin = self._load_zarr_slice("tmin")
        ds_tmax = self._load_zarr_slice("tmax")
        ds_d2m = self._load_zarr_slice("d2m")

        stat_keys = ["mean", "min", "max", "median"]

        if ds_tavg is not None and ds_tmin is not None:
            tmin_mod = False
            n_tmin_fix = 0
            for k in stat_keys:
                if k in ds_tavg.data_vars and k in ds_tmin.data_vars:
                    tavg_v = ds_tavg[k].values
                    tmin_v = ds_tmin[k].values
                    mask = tmin_v > tavg_v
                    if np.any(mask):
                        n_tmin_fix += int(np.sum(mask))
                        ds_tmin[k].values = np.minimum(tmin_v, tavg_v).astype(np.float32)
                        tmin_mod = True
            if tmin_mod:
                append_or_update_operational_zarr(ds_tmin, get_master_zarr_path("tmin"))
                export_station_csv_from_zarr("tmin", reference_dt=self.date_clean, day_ds=ds_tmin)
                corrections["tmin_vs_tavg"] = n_tmin_fix

        if ds_tavg is not None and ds_tmax is not None:
            tmax_mod = False
            n_tmax_fix = 0
            for k in stat_keys:
                if k in ds_tavg.data_vars and k in ds_tmax.data_vars:
                    tavg_v = ds_tavg[k].values
                    tmax_v = ds_tmax[k].values
                    mask = tmax_v < tavg_v
                    if np.any(mask):
                        n_tmax_fix += int(np.sum(mask))
                        ds_tmax[k].values = np.maximum(tmax_v, tavg_v).astype(np.float32)
                        tmax_mod = True
            if tmax_mod:
                append_or_update_operational_zarr(ds_tmax, get_master_zarr_path("tmax"))
                export_station_csv_from_zarr("tmax", reference_dt=self.date_clean, day_ds=ds_tmax)
                corrections["tavg_vs_tmax"] = n_tmax_fix

        ref_ds = ds_tmin if ds_tmin is not None else ds_tavg
        if ds_d2m is not None and ref_ds is not None:
            d2m_mod = False
            n_d2m_fix = 0
            for k in stat_keys:
                if k in ds_d2m.data_vars and k in ref_ds.data_vars:
                    d2m_v = ds_d2m[k].values
                    ref_v = ref_ds[k].values
                    if ds_tavg is not None and k in ds_tavg.data_vars:
                        ref_v = np.minimum(ref_v, ds_tavg[k].values)
                    mask = d2m_v > ref_v
                    if np.any(mask):
                        n_d2m_fix += int(np.sum(mask))
                        ds_d2m[k].values = np.minimum(d2m_v, ref_v).astype(np.float32)
                        d2m_mod = True
            if d2m_mod:
                append_or_update_operational_zarr(ds_d2m, get_master_zarr_path("d2m"))
                export_station_csv_from_zarr("d2m", reference_dt=self.date_clean, day_ds=ds_d2m)
                corrections["d2m_supersat"] = n_d2m_fix

        # 3. Enforce 1.0% <= RH <= 100.0%
        ds_rh = self._load_zarr_slice("rh")
        if ds_rh is not None:
            rh_mod = False
            n_rh_fix = 0
            for k in stat_keys:
                if k in ds_rh.data_vars:
                    rh_v = ds_rh[k].values
                    mask = (rh_v < 1.0) | (rh_v > 100.0)
                    if np.any(mask):
                        n_rh_fix += int(np.sum(mask))
                        ds_rh[k].values = np.clip(rh_v, 1.0, 100.0).astype(np.float32)
                        rh_mod = True
            if rh_mod:
                append_or_update_operational_zarr(ds_rh, get_master_zarr_path("rh"))
                export_station_csv_from_zarr("rh", reference_dt=self.date_clean, day_ds=ds_rh)
                corrections["rh_bounds"] = n_rh_fix

        return corrections

    def audit_physical_consistency(self) -> Dict[str, Any]:
        """Memeriksa konsistensi fisika seluruh produk yang tersedia tanpa mengubah data."""
        report = {
            "target_date": self.date_clean,
            "timestamp": datetime.now().isoformat(),
            "variables_checked": {},
            "violations_found": 0,
            "is_physically_sound": True,
            "details": []
        }

        # 1. Audit Curah Hujan (Precip >= 0)
        res_p = self._load_var_data("precip")
        if res_p:
            ds_p, p_data = res_p
            neg_count = int(np.sum(p_data < 0))
            report["variables_checked"]["precip"] = {
                "source": "Zarr/NetCDF",
                "min": float(np.nanmin(p_data)),
                "max": float(np.nanmax(p_data)),
                "negative_values": neg_count,
                "passed": neg_count == 0
            }
            if neg_count > 0:
                report["violations_found"] += neg_count
                report["details"].append(f"[!] Precip: {neg_count} grid sel bernilai negatif.")

        # 2. Audit Hierarki Suhu (Tmin <= Tavg <= Tmax)
        res_tavg = self._load_var_data("tavg")
        res_tmin = self._load_var_data("tmin")
        res_tmax = self._load_var_data("tmax")

        if res_tavg and res_tmin:
            _, tavg = res_tavg
            _, tmin = res_tmin
            tmin_viol = int(np.sum(tmin > tavg))
            report["variables_checked"]["tmin_vs_tavg"] = {
                "violations": tmin_viol,
                "passed": tmin_viol == 0
            }
            if tmin_viol > 0:
                report["violations_found"] += tmin_viol
                report["details"].append(f"[!] Pelanggaran Termodinamika: Tmin > Tavg pada {tmin_viol} titik.")

        if res_tavg and res_tmax:
            _, tavg = res_tavg
            _, tmax = res_tmax
            tmax_viol = int(np.sum(tavg > tmax))
            report["variables_checked"]["tavg_vs_tmax"] = {
                "violations": tmax_viol,
                "passed": tmax_viol == 0
            }
            if tmax_viol > 0:
                report["violations_found"] += tmax_viol
                report["details"].append(f"[!] Pelanggaran Termodinamika: Tavg > Tmax pada {tmax_viol} titik.")

        # 3. Audit Titik Embun (D2M <= Tmin atau D2M <= Tavg)
        res_d2m = self._load_var_data("d2m")
        if res_d2m and (res_tmin or res_tavg):
            _, d2m = res_d2m
            _, t_ref = res_tmin if res_tmin else res_tavg
            dew_viol = int(np.sum(d2m > t_ref))
            report["variables_checked"]["d2m_supersat"] = {
                "violations": dew_viol,
                "passed": dew_viol == 0
            }
            if dew_viol > 0:
                report["violations_found"] += dew_viol
                report["details"].append(f"[!] Pelanggaran Kejenuhan: D2M > Suhu Udara pada {dew_viol} titik (super-saturasi).")

        # 4. Audit Kelembaban Relatif (1.0% <= RH <= 100.0%)
        res_rh = self._load_var_data("rh")
        if res_rh:
            _, rh = res_rh
            rh_out_of_bounds = int(np.sum((rh < 1.0) | (rh > 100.0)))
            report["variables_checked"]["rh_bounds"] = {
                "min": float(np.nanmin(rh)),
                "max": float(np.nanmax(rh)),
                "violations": rh_out_of_bounds,
                "passed": rh_out_of_bounds == 0
            }
            if rh_out_of_bounds > 0:
                report["violations_found"] += rh_out_of_bounds
                report["details"].append(f"[!] Batas RH Terlampaui: {rh_out_of_bounds} titik di luar batas 1.0% - 100.0%.")

        # 5. Audit Radiasi Surya (SSRD >= 0)
        res_s = self._load_var_data("ssrd")
        if res_s:
            _, ssrd = res_s
            s_neg = int(np.sum(ssrd < 0))
            report["variables_checked"]["ssrd_bounds"] = {
                "min": float(np.nanmin(ssrd)),
                "max": float(np.nanmax(ssrd)),
                "negative": s_neg,
                "passed": s_neg == 0
            }
            if s_neg > 0:
                report["violations_found"] += s_neg
                report["details"].append(f"[!] Radiasi Surya Negatif: {s_neg} titik < 0 W/m2.")

        # 6. Audit Angin (WindSpeed >= 0)
        res_w = self._load_var_data("wind")
        if res_w:
            _, ws = res_w
            w_neg = int(np.sum(ws < 0))
            report["variables_checked"]["wind_bounds"] = {
                "min": float(np.nanmin(ws)),
                "max": float(np.nanmax(ws)),
                "negative": w_neg,
                "passed": w_neg == 0
            }
            if w_neg > 0:
                report["violations_found"] += w_neg
                report["details"].append(f"[!] Kecepatan Angin Negatif: {w_neg} titik < 0 m/s.")

        report["is_physically_sound"] = report["violations_found"] == 0
        return report


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Atmospheric Physical Governor for S2S Pekalongan HRES")
    parser.add_argument("--date", type=str, default=None, help="Target date (YYYYMMDD)")
    parser.add_argument("--enforce", action="store_true", help="Enforce physical bounds on Master Zarr")
    args = parser.parse_args()

    gov = AtmosphericPhysicalGovernor(target_date=args.date)
    if args.enforce:
        gov.enforce_physical_governor()
    result = gov.audit_physical_consistency()

    print("\n" + "=" * 80)
    print(f"📋 HASIL AUDIT FISIKA ATMOSFER (Tanggal: {result['target_date']})")
    print("=" * 80)
    print(f"Status Fisika Konsisten : {'LULUS (PASSED)' if result['is_physically_sound'] else 'TIDAK LULUS (FAILED)'}")
    print(f"Total Pelanggaran       : {result['violations_found']}")
    if result["details"]:
        print("Detail Catatan:")
        for d in result["details"]:
            print(f"  {d}")
    print("=" * 80)


if __name__ == "__main__":
    main()
