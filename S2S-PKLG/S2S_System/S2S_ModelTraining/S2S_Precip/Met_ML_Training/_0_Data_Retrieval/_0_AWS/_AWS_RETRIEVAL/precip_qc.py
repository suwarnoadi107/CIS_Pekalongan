"""Precipitation Quality Control (Precip-QC) Module (Polars-based).

Specialized meteorological Quality Control pipeline designed to detect:
1. "Zero-Stuck / Broken Rain Gauge" Defect: Datalogger is alive and sending 0.0 mm,
   but tipping bucket mechanism is clogged, reed switch is broken, or sensor wire is disconnected.
2. Spatial Neighbor Inconsistency: Zero precipitation recorded while multiple nearby stations
   (< 35 km) record significant precipitation.
3. Reanalysis / Satellite Benchmark Inconsistency: Persistent 0.0 mm recorded while gridded
   satellites (CHIRPS) and reanalysis (MSWEP) observe heavy convective rainfall.
4. Climatological Excessive Consecutive Dry Days (CDD): Unrealistically long dry spells during
   the regional wet season (November to April in Java).
5. Internal Atmospheric Saturation Inconsistency: Deep atmospheric saturation (RH >= 95%,
   T - Tdew <= 1°C) without any registered rainfall.
"""

import os
import json
import logging
from datetime import datetime, date
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple, Union

import numpy as np
import polars as pl


def haversine_np(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorized Haversine distance calculation in kilometers."""
    R = 6371.0  # Earth's radius in km
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    )
    c = 2.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))
    return R * c


class PrecipitationQualityControl:
    """Meteorological Quality Control handler specialized for Precipitation data (Polars)."""

    def __init__(
        self,
        max_neighbor_dist_km: float = 35.0,
        min_neighbors: int = 2,
        min_neighbor_median_rain_mm: float = 12.0,
        min_neighbor_rain_fraction: float = 0.60,
        max_wet_season_cdd: int = 25,
        reanal_discrepancy_threshold_mm: float = 20.0,
        min_saturation_rh: float = 94.0,
        max_dew_depression: float = 1.0,
    ):
        """Initialize Precipitation Quality Control.

        Parameters:
            max_neighbor_dist_km: Radius to search for neighbor stations (km).
            min_neighbors: Minimum number of reporting neighbors within radius.
            min_neighbor_median_rain_mm: Minimum neighbor median rain to trigger spatial zero flag.
            min_neighbor_rain_fraction: Fraction of neighbors that must record rain.
            max_wet_season_cdd: Maximum realistic consecutive dry days in wet season (Nov-Apr).
            reanal_discrepancy_threshold_mm: Reanalysis rain threshold triggering zero flag.
            min_saturation_rh: Minimum relative humidity representing deep saturation (%).
            max_dew_depression: Maximum (T - Tdew) representing saturation (°C).
        """
        self.max_neighbor_dist_km = max_neighbor_dist_km
        self.min_neighbors = min_neighbors
        self.min_neighbor_median_rain_mm = min_neighbor_median_rain_mm
        self.min_neighbor_rain_fraction = min_neighbor_rain_fraction
        self.max_wet_season_cdd = max_wet_season_cdd
        self.reanal_discrepancy_threshold_mm = reanal_discrepancy_threshold_mm
        self.min_saturation_rh = min_saturation_rh
        self.max_dew_depression = max_dew_depression

        self.audit_report: Dict[str, Any] = {
            "total_records": 0,
            "spatial_zero_flags": 0,
            "reanal_zero_flags": 0,
            "cdd_excessive_flags": 0,
            "saturation_inconsistency_flags": 0,
            "flagged_stations": {},
        }

    # -------------------------------------------------------------------------
    # 1. Climatological Consecutive Dry Days (CDD) Check (Dual-Confirmation Aware)
    # -------------------------------------------------------------------------
    def apply_cdd_check(
        self,
        df: pl.DataFrame,
        station_col: str = "ID",
        date_col: str = "date",
        precip_col: str = "precip_acc_mm",
        reanal_cols: Optional[List[str]] = None,
        wet_season_months: Tuple[int, ...] = (11, 12, 1, 2, 3, 4),
    ) -> pl.DataFrame:
        """Flags continuous 0.0 mm streaks exceeding wet-season climatological limit,
        WITH DUAL-CONFIRMATION: If satellite/reanalysis also detects regional drought
        (e.g., during Super El Niño), the zeros are verified as TRUE DROUGHT and NOT flagged!
        """
        if df.is_empty() or precip_col not in df.columns or date_col not in df.columns:
            return df

        # Parse date and month
        df_work = df.with_columns([
            pl.col(date_col).cast(pl.Utf8).str.slice(0, 10).alias("_d_str")
        ])
        df_work = df_work.with_columns([
            pl.col("_d_str").str.to_date(strict=False).alias("_date_parsed")
        ])
        df_work = df_work.with_columns([
            pl.col("_date_parsed").dt.month().alias("_month")
        ])

        # Sort by station and date
        df_work = df_work.sort([station_col, "_d_str"])

        # Identify zero streaks during wet season
        is_zero_wet = (
            (pl.col(precip_col) == 0.0)
            & pl.col("_month").is_in(list(wet_season_months))
        )

        # Run-length encoding of consecutive zeros
        is_break = (~is_zero_wet) | (pl.col(station_col) != pl.col(station_col).shift(1))
        group_id = is_break.cum_sum()

        streak_len = pl.int_range(1, pl.len() + 1).over(group_id)

        # Dual-Confirmation: Check if reanalysis/satellite confirms rain occurred during the streak
        avail_reanal = [c for c in (reanal_cols or ["mswep_precip_mm", "chirps_precip_mm", "mswep_precip_3d_acc_mm", "chirps_precip_3d_acc_mm"]) if c in df_work.columns]

        if avail_reanal:
            # Calculate cumulative gridded precipitation over the zero streak
            gridded_rain_expr = pl.sum_horizontal([pl.col(c).fill_null(0.0) for c in avail_reanal[:2]]) / len(avail_reanal[:2])
            streak_gridded_cum = gridded_rain_expr.cum_sum().over(group_id)

            # FLAG ONLY IF: streak > max_cdd AND gridded product shows rain actually occurred (>= 15 mm)
            # If gridded product is also dry (< 15 mm), it is a REAL regional drought (Super El Nino), DO NOT FLAG!
            cdd_flag = is_zero_wet & (streak_len > self.max_wet_season_cdd) & (streak_gridded_cum >= 15.0)
        else:
            # Without reanalysis confirmation, we allow a higher dynamic ceiling (e.g. 45 days) to avoid false positives during El Nino
            cdd_flag = is_zero_wet & (streak_len > max(45, self.max_wet_season_cdd * 2))

        num_flagged = int(df_work.select(cdd_flag.sum()).item() or 0)
        self.audit_report["cdd_excessive_flags"] += num_flagged

        if num_flagged > 0:
            flagged_ids = (
                df_work.filter(cdd_flag)
                .select(station_col)
                .unique()[station_col]
                .to_list()
            )
            for sid in flagged_ids:
                self.audit_report["flagged_stations"].setdefault(sid, {})["excessive_cdd_wet_season"] = True

        # Mask flagged zeros to None
        df_clean = df_work.with_columns([
            pl.when(cdd_flag)
            .then(None)
            .otherwise(pl.col(precip_col))
            .alias(precip_col)
        ]).drop(["_d_str", "_date_parsed", "_month"])

        return df_clean

    # -------------------------------------------------------------------------
    # 2. Atmospheric Saturation Inconsistency Check (Single Station)
    # -------------------------------------------------------------------------
    def apply_saturation_inconsistency_check(
        self,
        df: pl.DataFrame,
        precip_col: str = "precip_acc_mm",
        rh_col: str = "rh_percent",
        temp_col: str = "temp_c",
        dew_col: str = "dew_point_temp_c",
    ) -> pl.DataFrame:
        """Flags zero precip when atmosphere has persistent deep saturation (RH >= 95%, T - Tdew <= 1°C)."""
        if df.is_empty() or precip_col not in df.columns:
            return df

        cols_present = all(c in df.columns for c in [rh_col, temp_col, dew_col])
        if not cols_present:
            return df

        # Saturated conditions: high RH and near-zero dewpoint depression
        dew_depression = (pl.col(temp_col) - pl.col(dew_col)).abs()
        is_saturated = (
            (pl.col(rh_col) >= self.min_saturation_rh)
            & (dew_depression <= self.max_dew_depression)
        )

        # If day is saturated and AWS reports exactly 0.0 mm
        sat_zero_flag = is_saturated & (pl.col(precip_col) == 0.0)

        num_flagged = int(df.select(sat_zero_flag.sum()).item() or 0)
        self.audit_report["saturation_inconsistency_flags"] += num_flagged

        return df

    # -------------------------------------------------------------------------
    # 3. Spatial Neighbor Cross-Check (Multi-Station)
    # -------------------------------------------------------------------------
    def apply_spatial_neighbor_check(
        self,
        df: pl.DataFrame,
        station_col: str = "ID",
        date_col: str = "date",
        lat_col: str = "lat",
        lon_col: str = "lon",
        precip_col: str = "precip_acc_mm",
    ) -> pl.DataFrame:
        """Flags station reporting 0.0 mm while reporting neighbors (< max_neighbor_dist_km) record heavy rainfall."""
        if df.is_empty() or precip_col not in df.columns or station_col not in df.columns:
            return df

        # 1. Build station coordinate table
        st_coords = (
            df.select([station_col, lat_col, lon_col])
            .drop_nulls()
            .unique(subset=[station_col])
            .to_dicts()
        )

        if len(st_coords) < 2:
            return df

        station_ids = [r[station_col] for r in st_coords]
        lats = np.array([r[lat_col] for r in st_coords], dtype=np.float64)
        lons = np.array([r[lon_col] for r in st_coords], dtype=np.float64)

        # 2. Calculate pairwise distance matrix (N x N)
        dist_matrix = haversine_np(
            lats[:, None], lons[:, None],
            lats[None, :], lons[None, :]
        )

        # Map each station to list of neighbor station IDs within radius
        neighbors_map: Dict[str, List[str]] = {}
        for i, sid in enumerate(station_ids):
            # Exclude self (dist > 0.01 km)
            neighbor_mask = (dist_matrix[i] <= self.max_neighbor_dist_km) & (dist_matrix[i] > 0.01)
            neighbor_indices = np.where(neighbor_mask)[0]
            neighbors_map[sid] = [station_ids[idx] for idx in neighbor_indices]

        # Stations with at least min_neighbors
        valid_stations = {sid for sid, n_list in neighbors_map.items() if len(n_list) >= self.min_neighbors}
        if not valid_stations:
            return df

        # 3. Fast dictionary lookup for (station, date) -> precip
        precip_lookup = {}
        for row in df.select([station_col, date_col, precip_col]).iter_rows(named=True):
            val = row[precip_col]
            if val is not None:
                precip_lookup[(str(row[station_col]), str(row[date_col])[:10])] = float(val)

        # Detect suspicious zeros
        flagged_keys = set()
        for sid in valid_stations:
            neighbor_ids = neighbors_map[sid]
            # Get all dates for target station where precip is 0.0
            st_records = df.filter(
                (pl.col(station_col) == sid) & (pl.col(precip_col) == 0.0)
            ).select([date_col]).to_series().to_list()

            for d in st_records:
                d_str = str(d)[:10]
                # Collect neighbor values on date d
                neighbor_vals = [
                    precip_lookup.get((n_id, d_str))
                    for n_id in neighbor_ids
                    if (n_id, d_str) in precip_lookup
                ]
                # Remove None
                neighbor_vals = [v for v in neighbor_vals if v is not None]

                if len(neighbor_vals) >= self.min_neighbors:
                    med_rain = float(np.median(neighbor_vals))
                    rain_count = sum(1 for v in neighbor_vals if v > 1.0)
                    rain_fraction = rain_count / len(neighbor_vals)

                    # Condition: Target is 0.0 mm, but neighbors report substantial rainfall
                    if (
                        med_rain >= self.min_neighbor_median_rain_mm
                        and rain_fraction >= self.min_neighbor_rain_fraction
                    ):
                        flagged_keys.add((sid, d_str))
                        self.audit_report["flagged_stations"].setdefault(sid, {}).setdefault(
                            "spatial_zero_dates", []
                        ).append({
                            "date": d_str,
                            "target_precip": 0.0,
                            "neighbor_median": round(med_rain, 2),
                            "neighbor_rain_fraction": round(rain_fraction, 2),
                            "num_neighbors": len(neighbor_vals),
                        })

        num_spatial_flags = len(flagged_keys)
        self.audit_report["spatial_zero_flags"] += num_spatial_flags

        if num_spatial_flags == 0:
            return df

        # Apply flags: convert (station, date) in flagged_keys to None
        df_out = df.with_columns([
            pl.when(
                pl.struct([station_col, pl.col(date_col).cast(pl.Utf8).str.slice(0, 10).alias("_d")])
                .map_elements(
                    lambda s: (str(s[station_col]), str(s["_d"])) in flagged_keys,
                    return_dtype=pl.Boolean
                )
            )
            .then(None)
            .otherwise(pl.col(precip_col))
            .alias(precip_col)
        ])

        return df_out

    # -------------------------------------------------------------------------
    # 4. Reanalysis / Satellite Benchmark Cross-Validation
    # -------------------------------------------------------------------------
    def apply_reanalysis_benchmark_check(
        self,
        df: pl.DataFrame,
        station_col: str = "ID",
        date_col: str = "date",
        precip_col: str = "precip_acc_mm",
        mswep_col: str = "mswep_precip_mm",
        chirps_col: str = "chirps_precip_mm",
        mswep_3d_col: str = "mswep_precip_3d_acc_mm",
        chirps_3d_col: str = "chirps_precip_3d_acc_mm",
    ) -> pl.DataFrame:
        """Flags AWS zero precip when both satellite and reanalysis detect significant rainfall."""
        if df.is_empty() or precip_col not in df.columns:
            return df

        # Check availability of reanalysis columns
        has_daily_reanal = (mswep_col in df.columns) and (chirps_col in df.columns)
        has_3d_reanal = (mswep_3d_col in df.columns) and (chirps_3d_col in df.columns)

        if not (has_daily_reanal or has_3d_reanal):
            return df

        if has_3d_reanal:
            # 3-day accumulated discrepancy check
            reanal_heavy = (
                (pl.col(mswep_3d_col) >= self.reanal_discrepancy_threshold_mm)
                & (pl.col(chirps_3d_col) >= self.reanal_discrepancy_threshold_mm)
            )
        else:
            # Daily consensus check
            reanal_heavy = (
                (pl.col(mswep_col) >= self.reanal_discrepancy_threshold_mm)
                & (pl.col(chirps_col) >= self.reanal_discrepancy_threshold_mm)
            )

        # Flag condition: AWS is zero while both independent gridded products detect heavy rain
        reanal_zero_flag = (pl.col(precip_col) == 0.0) & reanal_heavy

        num_flagged = int(df.select(reanal_zero_flag.sum()).item() or 0)
        self.audit_report["reanal_zero_flags"] += num_flagged

        if num_flagged > 0:
            flagged_rows = df.filter(reanal_zero_flag).select([station_col, date_col]).iter_rows(named=True)
            for r in flagged_rows:
                sid = str(r[station_col])
                d_str = str(r[date_col])[:10]
                self.audit_report["flagged_stations"].setdefault(sid, {}).setdefault(
                    "reanal_discrepancy_dates", []
                ).append(d_str)

        df_clean = df.with_columns([
            pl.when(reanal_zero_flag)
            .then(None)
            .otherwise(pl.col(precip_col))
            .alias(precip_col)
        ])

        return df_clean

    # -------------------------------------------------------------------------
    # Complete Precip-QC Pipeline
    # -------------------------------------------------------------------------
    def run_full_precip_qc(
        self,
        df: pl.DataFrame,
        station_col: str = "ID",
        date_col: str = "date",
        precip_col: str = "precip_acc_mm",
        lat_col: str = "lat",
        lon_col: str = "lon",
        export_report_path: Optional[Union[str, Path]] = None,
    ) -> pl.DataFrame:
        """Executes all precipitation quality control checks in sequence."""
        if df.is_empty():
            return df

        self.audit_report["total_records"] = len(df)
        print("=" * 80)
        print("🌧️  EXECUTING ADVANCED PRECIPITATION QUALITY CONTROL (PRECIP-QC)")
        print(f"[*] Input records to audit : {len(df):,} rows across {df[station_col].n_unique() if station_col in df.columns else 1} stations")
        print("=" * 80)

        # 1. Climatological Consecutive Dry Days (CDD) Check
        df_qc = self.apply_cdd_check(df, station_col=station_col, date_col=date_col, precip_col=precip_col)
        print(f"  [✓] 1. CDD Wet Season Test     : {self.audit_report['cdd_excessive_flags']} false-zero records flagged.")

        # 2. Internal Atmospheric Saturation Check
        df_qc = self.apply_saturation_inconsistency_check(df_qc, precip_col=precip_col)
        print(f"  [✓] 2. Saturation Inconsistency: {self.audit_report['saturation_inconsistency_flags']} suspicious records identified.")

        # 3. Spatial Neighbor Cross-Check
        if lat_col in df_qc.columns and lon_col in df_qc.columns:
            df_qc = self.apply_spatial_neighbor_check(
                df_qc, station_col=station_col, date_col=date_col,
                lat_col=lat_col, lon_col=lon_col, precip_col=precip_col
            )
            print(f"  [✓] 3. Spatial Neighbor Check  : {self.audit_report['spatial_zero_flags']} stuck-zero records masked to null.")

        # 4. Reanalysis / Satellite Benchmark Check
        df_qc = self.apply_reanalysis_benchmark_check(
            df_qc, station_col=station_col, date_col=date_col, precip_col=precip_col
        )
        print(f"  [✓] 4. Reanalysis Cross-Check  : {self.audit_report['reanal_zero_flags']} gridded conflict records masked to null.")

        total_neutralized = (
            self.audit_report["cdd_excessive_flags"]
            + self.audit_report["spatial_zero_flags"]
            + self.audit_report["reanal_zero_flags"]
        )
        print("-" * 80)
        print(f"🎉 PRECIP-QC SUMMARY: {total_neutralized} defective zero observations neutralized (converted to null).")
        print(f"[*] Flagged Stations Count     : {len(self.audit_report['flagged_stations'])}")
        print("=" * 80)

        # Export audit report if requested
        if export_report_path:
            out_p = Path(export_report_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(self.audit_report, f, indent=2)
            print(f"[✓] QC Audit Report exported to: {out_p}")

        return df_qc
