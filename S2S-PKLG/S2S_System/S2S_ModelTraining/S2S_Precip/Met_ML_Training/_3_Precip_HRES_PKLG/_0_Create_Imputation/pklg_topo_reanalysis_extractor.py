"""Pekalongan High-Resolution Topography & Reanalysis Feature Extraction Engine.

This module extracts:
1. Topographic features from SRTM DEM (elev, slope, aspect, relief_10km, dist_coast, daily hillshade)
   for all 2,500 Pekalongan grid points in `_PKLG_LONLAT.csv`.
2. Gridded Reanalysis features:
   - CHIRPS precipitation (daily mm & 3-day rolling accumulation)
   - MSWEP precipitation (daily mm & 3-day rolling accumulation)
   - MSWX relative humidity (daily %)
3. Merges and saves the consolidated dataset into `_DATASET_NEW/_PKLG_DATA/pklg_reanalysis_topo.csv`.
"""

import os
import sys
import argparse
import logging
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, Union, List, Tuple, Dict, Any

import numpy as np
import polars as pl
import xarray as xr
import rasterio
from rasterio.windows import Window
from rasterio.transform import rowcol
from pyproj import Transformer
from shapely.geometry import shape, Point
from shapely.ops import transform as shp_transform

# Try pvlib import with pure-numpy astronomical fallback
try:
    import pvlib
    PVLIB_AVAILABLE = True
except ImportError:
    PVLIB_AVAILABLE = False

try:
    import shapefile
    PYSHP_AVAILABLE = True
except ImportError:
    PYSHP_AVAILABLE = False

try:
    from .config import (
        PKLG_LONLAT_CSV,
        DEM_SRTM_FILE,
        COASTLINE_FILE,
        DATA_CHIRPS_DIR,
        DATA_MSWEP_DIR,
        DATA_MSWX_DIR,
        PKLG_DATA_DIR,
        PKLG_REANAL_TOPO_CSV,
        PKLG_INPUT_RH_CSV,
        V0_PKLG_DATA_CSV,
        START_DATE,
        END_DATE,
    )
except (ImportError, ValueError):
    current_dir = Path(__file__).resolve().parent
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    from config import (
        PKLG_LONLAT_CSV,
        DEM_SRTM_FILE,
        COASTLINE_FILE,
        DATA_CHIRPS_DIR,
        DATA_MSWEP_DIR,
        DATA_MSWX_DIR,
        PKLG_DATA_DIR,
        PKLG_REANAL_TOPO_CSV,
        PKLG_INPUT_RH_CSV,
        V0_PKLG_DATA_CSV,
        START_DATE,
        END_DATE,
    )


def calculate_solar_position_fallback(date_list: List[date], lat: float, lon: float, hour_wib: float = 13.0) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate solar altitude and azimuth using standard NOAA/NREL astronomical algorithms."""
    hour_utc = hour_wib - 7.0
    day_of_years = np.array([d.timetuple().tm_yday for d in date_list], dtype=np.float64)

    # Fractional year in radians
    gamma = 2.0 * np.pi / 365.0 * (day_of_years - 1.0 + (hour_utc - 12.0) / 24.0)

    # Equation of time in minutes
    eqtime = 229.18 * (
        0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma) - 0.040849 * np.sin(2.0 * gamma)
    )

    # Solar declination angle in radians
    decl = (
        0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma) + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma) + 0.00148 * np.sin(3.0 * gamma)
    )

    time_offset = eqtime + 4.0 * lon
    tst = hour_utc * 60.0 + time_offset
    solar_hour_angle = np.radians((tst / 4.0) - 180.0)
    lat_rad = np.radians(lat)

    cos_zenith = np.sin(lat_rad) * np.sin(decl) + np.cos(lat_rad) * np.cos(decl) * np.cos(solar_hour_angle)
    cos_zenith = np.clip(cos_zenith, -1.0, 1.0)
    zenith_rad = np.arccos(cos_zenith)
    altitude_deg = 90.0 - np.degrees(zenith_rad)

    cos_azimuth = (np.sin(decl) - np.sin(lat_rad) * cos_zenith) / (np.cos(lat_rad) * np.sin(zenith_rad) + 1e-7)
    cos_azimuth = np.clip(cos_azimuth, -1.0, 1.0)
    azimuth_rad = np.arccos(cos_azimuth)
    azimuth_deg = np.degrees(azimuth_rad)

    azimuth_deg = np.where(solar_hour_angle > 0, (360.0 - azimuth_deg) % 360.0, azimuth_deg)
    return np.maximum(altitude_deg, 0.0), azimuth_deg


class PklgTopoReanalysisExtractor:
    """Extractor for Topographic and Reanalysis features across high-resolution Pekalongan grid."""

    def __init__(
        self,
        pklg_lonlat_csv: Optional[Union[str, Path]] = None,
        dem_file: Optional[Union[str, Path]] = None,
        coastline_file: Optional[Union[str, Path]] = None,
        output_csv: Optional[Union[str, Path]] = None,
        input_rh_csv: Optional[Union[str, Path]] = None,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
    ):
        """Initialize Pekalongan Topo & Reanalysis Extractor."""
        self.pklg_lonlat_csv = Path(pklg_lonlat_csv or PKLG_LONLAT_CSV)
        self.dem_file = Path(dem_file or DEM_SRTM_FILE)
        self.coastline_file = Path(coastline_file or COASTLINE_FILE)
        self.output_csv = Path(output_csv or PKLG_REANAL_TOPO_CSV)
        self.input_rh_csv = Path(input_rh_csv or PKLG_INPUT_RH_CSV)

        self.start_date = self._parse_date(start_date) or START_DATE
        self.end_date = self._parse_date(end_date) or END_DATE

        os.makedirs(self.output_csv.parent, exist_ok=True)
        os.makedirs(self.input_rh_csv.parent, exist_ok=True)

        self.transformer_to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32749", always_xy=True)
        self.coastline_geoms = None
        self.tree = None

    @staticmethod
    def _parse_date(d: Any) -> Optional[date]:
        if d is None:
            return None
        if isinstance(d, datetime):
            return d.date()
        if isinstance(d, date):
            return d
        if isinstance(d, str):
            return datetime.strptime(d.strip()[:10], "%Y-%m-%d").date()
        return None

    def load_grid_points(self) -> pl.DataFrame:
        """Load 2,500 grid points from _PKLG_LONLAT.csv and format identifiers."""
        if not self.pklg_lonlat_csv.exists():
            raise FileNotFoundError(f"Pekalongan grid file not found at: {self.pklg_lonlat_csv}")

        df = pl.read_csv(self.pklg_lonlat_csv)
        
        # Ensure lon and lat columns
        lon_col = [c for c in df.columns if "lon" in c.lower()][0]
        lat_col = [c for c in df.columns if "lat" in c.lower()][0]

        df = df.select([
            pl.col(lon_col).cast(pl.Float64).alias("lon"),
            pl.col(lat_col).cast(pl.Float64).alias("lat"),
        ])

        # Add formatted identifiers
        n_pts = len(df)
        ids = [f"PKLG_{i:04d}" for i in range(n_pts)]
        longitudes = [f"{lon:.4f} °E" for lon in df["lon"].to_list()]
        latitudes = [f"{abs(lat):.4f} °{'S' if lat < 0 else 'N'}" for lat in df["lat"].to_list()]

        grid_df = df.with_columns([
            pl.Series("ID", ids, dtype=pl.Utf8),
            pl.Series("Longitude", longitudes, dtype=pl.Utf8),
            pl.Series("Latitude", latitudes, dtype=pl.Utf8),
        ])

        print(f"[✓] Loaded {len(grid_df)} Pekalongan grid points (Lon: {grid_df['lon'].min():.2f}-{grid_df['lon'].max():.2f}, Lat: {grid_df['lat'].min():.2f}-{grid_df['lat'].max():.2f})")
        return grid_df

    def load_coastline(self):
        """Load regional coastline polygons and build spatial STRtree index."""
        if self.coastline_geoms is not None:
            return

        if not self.coastline_file.exists():
            print(f"[!] Coastline shapefile not found at: {self.coastline_file}. Distance to coast will be NaN.")
            return

        java_bbox = (103.0, -10.0, 117.0, -4.0)
        self.coastline_geoms = []

        if PYSHP_AVAILABLE:
            try:
                sf = shapefile.Reader(str(self.coastline_file))
                for s in sf.shapes():
                    if not s.points:
                        continue
                    b = s.bbox
                    if not (b[2] < java_bbox[0] or b[0] > java_bbox[2] or b[3] < java_bbox[1] or b[1] > java_bbox[3]):
                        self.coastline_geoms.append(shape(s))
            except Exception as e:
                print(f"[!] Error loading coastline via pyshp: {e}")

        if self.coastline_geoms:
            from shapely.strtree import STRtree
            self.tree = STRtree(self.coastline_geoms)
            print(f"[+] Built coastline spatial index with {len(self.coastline_geoms)} regional segments.")

    def compute_distance_to_coast(self, lon: float, lat: float) -> Tuple[float, float]:
        """Compute distance from point to coastline in meters and kilometers."""
        if self.tree is None or not self.coastline_geoms:
            return float("nan"), float("nan")
        try:
            pt_wgs = Point(lon, lat)
            nearest_idx = self.tree.nearest(pt_wgs)
            nearest_geom = self.coastline_geoms[nearest_idx]

            pt_utm = shp_transform(self.transformer_to_utm.transform, pt_wgs)
            geom_utm = shp_transform(self.transformer_to_utm.transform, nearest_geom)
            dist_m = float(pt_utm.distance(geom_utm))
            return dist_m, dist_m / 1000.0
        except Exception:
            return float("nan"), float("nan")

    def extract_topo_features(self, grid_df: pl.DataFrame, date_list: List[date]) -> pl.DataFrame:
        """Extract DEM elevation, slope, aspect, relief_10km, dist_coast, and daily 13:00 WIB hillshade."""
        print("=" * 80)
        print("⛰️  EXTRACTING TOPOGRAPHIC FEATURES FOR PEKALONGAN GRID")
        print(f"[*] DEM GeoTIFF  : {self.dem_file.name}")
        print(f"[*] Total Points : {len(grid_df)}")
        print(f"[*] Date Range   : {date_list[0]} to {date_list[-1]} ({len(date_list)} days)")
        print("=" * 80)

        self.load_coastline()

        elevations = []
        slopes = []
        aspects = []
        reliefs_10km = []
        dists_m = []
        dists_km = []

        if not self.dem_file.exists():
            raise FileNotFoundError(f"DEM GeoTIFF file not found at: {self.dem_file}")

        with rasterio.open(self.dem_file) as src:
            for row in grid_df.iter_rows(named=True):
                lon, lat = row["lon"], row["lat"]
                r, c = rowcol(src.transform, lon, lat)

                dist_m, dist_km = self.compute_distance_to_coast(lon, lat)
                dists_m.append(dist_m)
                dists_km.append(dist_km)

                if not (0 <= r < src.height and 0 <= c < src.width):
                    elevations.append(0.0)
                    slopes.append(0.0)
                    aspects.append(0.0)
                    reliefs_10km.append(0.0)
                    continue

                # 1. Sample Elevation & local 3x3 slope/aspect
                win_3x3 = Window(max(0, c - 1), max(0, r - 1), 3, 3)
                arr_3x3 = src.read(1, window=win_3x3).astype(np.float64)

                center_val = arr_3x3[1, 1] if arr_3x3.shape == (3, 3) else src.read(1, window=Window(c, r, 1, 1))[0, 0]
                elevations.append(float(center_val))

                if arr_3x3.shape == (3, 3):
                    cell_size_m = 30.0
                    dz_dx = ((arr_3x3[0, 2] + 2 * arr_3x3[1, 2] + arr_3x3[2, 2]) -
                             (arr_3x3[0, 0] + 2 * arr_3x3[1, 0] + arr_3x3[2, 0])) / (8.0 * cell_size_m)
                    dz_dy = ((arr_3x3[2, 0] + 2 * arr_3x3[2, 1] + arr_3x3[2, 2]) -
                             (arr_3x3[0, 0] + 2 * arr_3x3[0, 1] + arr_3x3[0, 2])) / (8.0 * cell_size_m)
                    slope_rad = np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))
                    slopes.append(float(slope_rad))

                    aspect_rad = np.arctan2(dz_dy, -dz_dx)
                    if aspect_rad < 0:
                        aspect_rad += 2.0 * np.pi
                    aspects.append(float(aspect_rad))
                else:
                    slopes.append(0.0)
                    aspects.append(0.0)

                # 2. Local window of ~350x350 pixels (approx 10.5 km radius) for relief_10km
                win_size = 350
                half = win_size // 2
                r_start, c_start = max(0, r - half), max(0, c - half)
                r_end, c_end = min(src.height, r + half), min(src.width, c + half)
                win_10km = Window(c_start, r_start, c_end - c_start, r_end - r_start)
                arr_10km = src.read(1, window=win_10km)
                valid = arr_10km[arr_10km > -500]
                if len(valid) > 0:
                    reliefs_10km.append(float(valid.max() - valid.min()))
                else:
                    reliefs_10km.append(0.0)

        # Attach spatial static metrics to grid_df
        grid_static = grid_df.with_columns([
            pl.Series("elev", elevations, dtype=pl.Float64),
            pl.Series("Elevasi (m)", [int(round(e)) for e in elevations], dtype=pl.Int64),
            pl.Series("slope_rad", slopes, dtype=pl.Float64),
            pl.Series("aspect_rad", aspects, dtype=pl.Float64),
            pl.Series("relief_10km", reliefs_10km, dtype=pl.Float64),
            pl.Series("dist_coast_m", dists_m, dtype=pl.Float64),
            pl.Series("dist_coast_km", dists_km, dtype=pl.Float64),
        ])

        # 3. Expand across dynamic date list and compute daily 13:00 WIB solar hillshade
        date_strs = [d.strftime("%Y-%m-%d") for d in date_list]
        print(f"[+] Calculating daily 13:00 WIB solar position & hillshade across {len(date_list)} days...")

        expanded_records = []
        for row in grid_static.iter_rows(named=True):
            lat = row["lat"]
            lon = row["lon"]
            slope = row["slope_rad"]
            aspect = row["aspect_rad"]

            alt_deg, az_deg = calculate_solar_position_fallback(date_list, lat, lon, hour_wib=13.0)
            zenith_rad = np.radians(90.0 - alt_deg)
            azimuth_rad = np.radians(az_deg)

            # Standard Lambertian hillshade formula: cos(zenith)*cos(slope) + sin(zenith)*sin(slope)*cos(azimuth - aspect)
            cos_inc = np.cos(zenith_rad) * np.cos(slope) + np.sin(zenith_rad) * np.sin(slope) * np.cos(azimuth_rad - aspect)
            hillshades = np.clip(cos_inc, 0.0, 1.0)

            for d_str, hs in zip(date_strs, hillshades):
                expanded_records.append({
                    "ID": row["ID"],
                    "date": d_str,
                    "lat": lat,
                    "lon": lon,
                    "Longitude": row["Longitude"],
                    "Latitude": row["Latitude"],
                    "Elevasi (m)": row["Elevasi (m)"],
                    "elev": row["elev"],
                    "relief_10km": row["relief_10km"],
                    "dist_coast_m": row["dist_coast_m"],
                    "dist_coast_km": row["dist_coast_km"],
                    "hillshade": float(hs),
                })

        topo_df = pl.DataFrame(expanded_records)
        print(f"[✓] Topographic feature table created: {len(topo_df)} rows")
        return topo_df

    def extract_reanalysis_features(self, grid_df: pl.DataFrame, start_date: date, end_date: date) -> pl.DataFrame:
        """Extract CHIRPS, MSWEP, and MSWX gridded time series with 3-day rolling accumulation."""
        print("\n" + "=" * 80)
        print("🛰️  EXTRACTING CHIRPS, MSWEP, AND MSWX GRIDDED DATA (HIGH-PERFORMANCE)")
        print("=" * 80)

        lons = grid_df["lon"].to_numpy()
        lats = grid_df["lat"].to_numpy()
        ids = grid_df["ID"].to_list()
        n_pts = len(grid_df)

        lons_da = xr.DataArray(lons, dims="point")
        lats_da = xr.DataArray(lats, dims="point")

        # ---------------------------------------------------------------------
        # 1. CHIRPS Extraction
        # ---------------------------------------------------------------------
        chirps_records: List[Dict[str, Any]] = []
        chirps_files = sorted(list(DATA_CHIRPS_DIR.glob("*.nc")))
        if chirps_files:
            print(f"[*] Extracting from {len(chirps_files)} CHIRPS NetCDF file(s)...")
            try:
                try:
                    ds_chirps = xr.open_mfdataset(chirps_files, combine="by_coords")
                except Exception:
                    ds_chirps = xr.concat([xr.open_dataset(f) for f in chirps_files], dim="time")

                if "time" in ds_chirps.coords:
                    ds_chirps = ds_chirps.sortby("time")
                    _, time_idx = np.unique(ds_chirps["time"].values, return_index=True)
                    ds_chirps = ds_chirps.isel(time=time_idx)

                lat_k = "latitude" if "latitude" in ds_chirps.coords else "lat"
                lon_k = "longitude" if "longitude" in ds_chirps.coords else "lon"
                var_k = "precip" if "precip" in ds_chirps.data_vars else list(ds_chirps.data_vars.keys())[0]

                # Vectorized point extraction
                extracted = ds_chirps[var_k].sel({lat_k: lats_da, lon_k: lons_da}, method="nearest").values
                times = [str(t)[:10] for t in ds_chirps.time.values]

                for t_idx, t_str in enumerate(times):
                    val_slice = extracted[t_idx]
                    for pt_idx in range(n_pts):
                        val = float(val_slice[pt_idx])
                        chirps_records.append({
                            "ID": ids[pt_idx],
                            "date": t_str,
                            "chirps_precip_mm": val if not np.isnan(val) else None,
                        })
            except Exception as e:
                print(f"[!] CHIRPS extraction error: {e}")

        # ---------------------------------------------------------------------
        # 2. MSWEP Extraction
        # ---------------------------------------------------------------------
        mswep_records: List[Dict[str, Any]] = []
        mswep_files = sorted(list(DATA_MSWEP_DIR.glob("*.nc")))
        if mswep_files:
            print(f"[*] Extracting from {len(mswep_files)} MSWEP NetCDF file(s)...")
            try:
                try:
                    ds_mswep = xr.open_mfdataset(mswep_files, combine="by_coords")
                except Exception:
                    ds_mswep = xr.concat([xr.open_dataset(f) for f in mswep_files], dim="time")

                if "time" in ds_mswep.coords:
                    ds_mswep = ds_mswep.sortby("time")
                    _, time_idx = np.unique(ds_mswep["time"].values, return_index=True)
                    ds_mswep = ds_mswep.isel(time=time_idx)

                lat_k = "latitude" if "latitude" in ds_mswep.coords else "lat"
                lon_k = "longitude" if "longitude" in ds_mswep.coords else "lon"
                var_k = "precip" if "precip" in ds_mswep.data_vars else list(ds_mswep.data_vars.keys())[0]

                extracted = ds_mswep[var_k].sel({lat_k: lats_da, lon_k: lons_da}, method="nearest").values
                times = [str(t)[:10] for t in ds_mswep.time.values]

                for t_idx, t_str in enumerate(times):
                    val_slice = extracted[t_idx]
                    for pt_idx in range(n_pts):
                        val = float(val_slice[pt_idx])
                        mswep_records.append({
                            "ID": ids[pt_idx],
                            "date": t_str,
                            "mswep_precip_mm": val if not np.isnan(val) else None,
                        })
            except Exception as e:
                print(f"[!] MSWEP extraction error: {e}")

        # ---------------------------------------------------------------------
        # 3. MSWX Extraction
        # ---------------------------------------------------------------------
        mswx_records: List[Dict[str, Any]] = []
        mswx_files = sorted(list(DATA_MSWX_DIR.glob("*.nc")))
        if mswx_files:
            print(f"[*] Extracting from {len(mswx_files)} MSWX NetCDF file(s)...")
            try:
                try:
                    ds_mswx = xr.open_mfdataset(mswx_files, combine="by_coords")
                except Exception:
                    ds_mswx = xr.concat([xr.open_dataset(f) for f in mswx_files], dim="time")

                if "time" in ds_mswx.coords:
                    ds_mswx = ds_mswx.sortby("time")
                    _, time_idx = np.unique(ds_mswx["time"].values, return_index=True)
                    ds_mswx = ds_mswx.isel(time=time_idx)

                lat_k = "latitude" if "latitude" in ds_mswx.coords else "lat"
                lon_k = "longitude" if "longitude" in ds_mswx.coords else "lon"
                var_k = "relative_humidity" if "relative_humidity" in ds_mswx.data_vars else list(ds_mswx.data_vars.keys())[0]

                extracted = ds_mswx[var_k].sel({lat_k: lats_da, lon_k: lons_da}, method="nearest").values
                times = [str(t)[:10] for t in ds_mswx.time.values]

                for t_idx, t_str in enumerate(times):
                    val_slice = extracted[t_idx]
                    for pt_idx in range(n_pts):
                        val = float(val_slice[pt_idx])
                        mswx_records.append({
                            "ID": ids[pt_idx],
                            "date": t_str,
                            "mswx_relhum_pct": val if not np.isnan(val) else None,
                        })
            except Exception as e:
                print(f"[!] MSWX extraction error: {e}")


        # Build Polars tables & calculate 3-day rolling accumulation
        # CHIRPS
        if chirps_records:
            df_ch = pl.DataFrame(chirps_records).sort(["ID", "date"])
            try:
                df_ch = df_ch.with_columns(
                    pl.col("chirps_precip_mm").rolling_sum(window_size=3, min_samples=1).over("ID").alias("chirps_precip_3d_acc_mm")
                )
            except Exception:
                df_ch = df_ch.with_columns(
                    pl.col("chirps_precip_mm").rolling_sum(window_size=3, min_periods=1).over("ID").alias("chirps_precip_3d_acc_mm")
                )
        else:
            df_ch = pl.DataFrame(schema={"ID": pl.Utf8, "date": pl.Utf8, "chirps_precip_mm": pl.Float64, "chirps_precip_3d_acc_mm": pl.Float64})

        # MSWEP
        if mswep_records:
            df_ms = pl.DataFrame(mswep_records).sort(["ID", "date"])
            try:
                df_ms = df_ms.with_columns(
                    pl.col("mswep_precip_mm").rolling_sum(window_size=3, min_samples=1).over("ID").alias("mswep_precip_3d_acc_mm")
                )
            except Exception:
                df_ms = df_ms.with_columns(
                    pl.col("mswep_precip_mm").rolling_sum(window_size=3, min_periods=1).over("ID").alias("mswep_precip_3d_acc_mm")
                )
        else:
            df_ms = pl.DataFrame(schema={"ID": pl.Utf8, "date": pl.Utf8, "mswep_precip_mm": pl.Float64, "mswep_precip_3d_acc_mm": pl.Float64})

        # MSWX
        if mswx_records:
            df_wx = pl.DataFrame(mswx_records).sort(["ID", "date"])
        else:
            df_wx = pl.DataFrame(schema={"ID": pl.Utf8, "date": pl.Utf8, "mswx_relhum_pct": pl.Float64})

        # Join Reanalysis tables on ['ID', 'date']
        reanal_df = df_ch.join(df_ms, on=["ID", "date"], how="full", coalesce=True)
        reanal_df = reanal_df.join(df_wx, on=["ID", "date"], how="full", coalesce=True)

        print(f"[✓] Consolidated reanalysis grid table: {len(reanal_df)} records")
        return reanal_df

    def run_pipeline(
        self,
        start_date: Optional[Union[str, date]] = None,
        end_date: Optional[Union[str, date]] = None,
        output_csv: Optional[Union[str, Path]] = None,
    ) -> pl.DataFrame:
        """Run end-to-end Topography and Reanalysis extraction across the Pekalongan grid."""
        s_date = self._parse_date(start_date) or self.start_date
        e_date = self._parse_date(end_date) or self.end_date
        out_csv = Path(output_csv or self.output_csv)

        date_list = [s_date + timedelta(days=i) for i in range((e_date - s_date).days + 1)]

        print("=" * 80)
        print("🚀 STARTING PEKALONGAN HIGH-RESOLUTION GRID EXTRACTION")
        print(f"[*] Grid Source  : {self.pklg_lonlat_csv}")
        print(f"[*] Date Range   : {s_date} ---> {e_date} ({len(date_list)} days)")
        print(f"[*] Target CSV   : {out_csv}")
        print("=" * 80)

        # 1. Load Grid Points
        grid_df = self.load_grid_points()

        # 2. Extract Topography & Hillshade
        topo_df = self.extract_topo_features(grid_df, date_list)

        # 3. Extract Gridded Reanalysis (CHIRPS, MSWEP, MSWX + 3-day sums)
        reanal_df = self.extract_reanalysis_features(grid_df, s_date, e_date)

        # 4. Merge Topo with Reanalysis on ['ID', 'date']
        print("\n[*] Merging Topography with Reanalysis features...")
        merged_df = topo_df.join(
            reanal_df,
            on=["ID", "date"],
            how="left",
            coalesce=True,
        )

        # 5. Order columns
        target_cols = [
            "lon", "lat", "date", "hillshade", "ID", "Longitude", "Latitude",
            "Elevasi (m)", "elev", "relief_10km", "dist_coast_m", "dist_coast_km",
            "chirps_precip_mm", "chirps_precip_3d_acc_mm",
            "mswep_precip_mm", "mswep_precip_3d_acc_mm",
            "mswx_relhum_pct",
        ]

        exprs = []
        for col in target_cols:
            if col in merged_df.columns:
                exprs.append(pl.col(col))
            else:
                exprs.append(pl.lit(None, dtype=pl.Float64).alias(col))

        final_df = merged_df.select(exprs).sort(["ID", "date"])

        # 6. Save to CSV
        final_df.write_csv(out_csv)

        print("\n" + "=" * 80)
        print(f"🎉 PEKALONGAN HIGH-RES EXTRACTION COMPLETE: {out_csv}")
        print(f"[*] Total Rows    : {len(final_df)}")
        print(f"[*] Total Columns : {len(final_df.columns)}")
        print(f"[*] File Size     : {out_csv.stat().st_size / 1e6:.2f} MB")
        print(f"[*] Columns List  : {final_df.columns}")
        print("=" * 80)

        # 7. Automatically update & concat with cumulative pklg_input_rh.csv
        self.update_pklg_input_rh(final_df)

        return final_df

    @staticmethod
    def _standardize_schema(df: pl.DataFrame, target_cols: List[str]) -> pl.DataFrame:
        """Ensure all required target columns are present and correctly typed."""
        exprs = []
        for col in target_cols:
            if col in df.columns:
                if col in ["lon", "lat"]:
                    exprs.append(pl.col(col).cast(pl.Float64).round(4))
                elif col in [
                    "hillshade", "elev", "relief_10km", "dist_coast_m", "dist_coast_km",
                    "chirps_precip_mm", "chirps_precip_3d_acc_mm", "mswep_precip_mm", "mswep_precip_3d_acc_mm", "mswx_relhum_pct"
                ]:
                    exprs.append(pl.col(col).cast(pl.Float64))
                elif col in ["Elevasi (m)"]:
                    exprs.append(pl.col(col).cast(pl.Int64))
                elif col in ["date"]:
                    exprs.append(pl.col(col).cast(pl.Utf8).str.slice(0, 10))
                else:
                    exprs.append(pl.col(col).cast(pl.Utf8))
            else:
                exprs.append(pl.lit(None, dtype=pl.Float64).alias(col))
        return df.select(exprs)

    def _load_and_harmonize_v0(self, v0_path: Path, target_cols: List[str]) -> pl.DataFrame:
        """Load and harmonize baseline V0 _PKLG_DATA.csv to 17-column standard format."""
        df_v0 = pl.read_csv(v0_path)
        grid_df = self.load_grid_points()
        grid_map = grid_df.select(["lon", "lat", "ID", "Longitude", "Latitude"]).with_columns([
            pl.col("lon").round(4),
            pl.col("lat").round(4)
        ]).unique(subset=["lon", "lat"])

        transformed = df_v0.with_columns([
            pl.col("Date").cast(pl.Utf8).str.slice(0, 10).alias("date"),
            pl.col("elev").round(0).cast(pl.Int64).alias("Elevasi (m)"),
            pl.col("CHIRPS-V3").cast(pl.Float64).alias("chirps_precip_mm") if "CHIRPS-V3" in df_v0.columns else pl.lit(None, dtype=pl.Float64).alias("chirps_precip_mm"),
            pl.col("CHIRPSV3_sum3").cast(pl.Float64).alias("chirps_precip_3d_acc_mm") if "CHIRPSV3_sum3" in df_v0.columns else pl.lit(None, dtype=pl.Float64).alias("chirps_precip_3d_acc_mm"),
            pl.col("MSWEP").cast(pl.Float64).alias("mswep_precip_mm") if "MSWEP" in df_v0.columns else pl.lit(None, dtype=pl.Float64).alias("mswep_precip_mm"),
            pl.col("MSWEP_sum3").cast(pl.Float64).alias("mswep_precip_3d_acc_mm") if "MSWEP_sum3" in df_v0.columns else pl.lit(None, dtype=pl.Float64).alias("mswep_precip_3d_acc_mm"),
            pl.col("MSWX RH").cast(pl.Float64).alias("mswx_relhum_pct") if "MSWX RH" in df_v0.columns else pl.lit(None, dtype=pl.Float64).alias("mswx_relhum_pct"),
            pl.col("lon").cast(pl.Float64).round(4),
            pl.col("lat").cast(pl.Float64).round(4),
            pl.col("hillshade").cast(pl.Float64) if "hillshade" in df_v0.columns else pl.lit(None, dtype=pl.Float64).alias("hillshade"),
            pl.col("elev").cast(pl.Float64) if "elev" in df_v0.columns else pl.lit(None, dtype=pl.Float64).alias("elev"),
            pl.col("relief_10km").cast(pl.Float64) if "relief_10km" in df_v0.columns else pl.lit(None, dtype=pl.Float64).alias("relief_10km"),
            pl.col("dist_coast_m").cast(pl.Float64) if "dist_coast_m" in df_v0.columns else pl.lit(None, dtype=pl.Float64).alias("dist_coast_m"),
            pl.col("dist_coast_km").cast(pl.Float64) if "dist_coast_km" in df_v0.columns else pl.lit(None, dtype=pl.Float64).alias("dist_coast_km"),
        ])

        if "ID" not in transformed.columns or "Longitude" not in transformed.columns:
            transformed = transformed.join(grid_map, on=["lon", "lat"], how="left")

        return self._standardize_schema(transformed, target_cols)

    def update_pklg_input_rh(self, new_reanal_df: Optional[pl.DataFrame] = None) -> pl.DataFrame:
        """Concatenate newly updated pklg_reanalysis_topo.csv with cumulative pklg_input_rh.csv."""
        target_cols = [
            "lon", "lat", "date", "hillshade", "ID", "Longitude", "Latitude",
            "Elevasi (m)", "elev", "relief_10km", "dist_coast_m", "dist_coast_km",
            "chirps_precip_mm", "chirps_precip_3d_acc_mm",
            "mswep_precip_mm", "mswep_precip_3d_acc_mm",
            "mswx_relhum_pct",
        ]

        if new_reanal_df is None:
            if not self.output_csv.exists():
                raise FileNotFoundError(f"Source file {self.output_csv} not found.")
            new_reanal_df = pl.read_csv(self.output_csv)

        new_df = self._standardize_schema(new_reanal_df, target_cols)

        in_rh_path = self.input_rh_csv if self.input_rh_csv.exists() else self.input_rh_csv.with_suffix(".parquet")
        v0_path = V0_PKLG_DATA_CSV if V0_PKLG_DATA_CSV.exists() else V0_PKLG_DATA_CSV.with_suffix(".parquet")

        if in_rh_path.exists():
            print(f"[*] Loading existing pklg_input_rh from: {in_rh_path.name}")
            raw_existing = pl.read_parquet(in_rh_path) if in_rh_path.suffix == ".parquet" else pl.read_csv(in_rh_path)
            existing_df = self._standardize_schema(raw_existing, target_cols)
            combined_df = pl.concat([existing_df, new_df], how="vertical_relaxed")
        elif v0_path.exists():
            print(f"[*] Initializing pklg_input_rh from baseline V0 dataset: {v0_path.name}")
            v0_df = self._load_and_harmonize_v0(v0_path, target_cols)
            combined_df = pl.concat([v0_df, new_df], how="vertical_relaxed")
        else:
            print("[*] Initializing new pklg_input_rh from new extraction data.")
            combined_df = new_df

        # Deduplicate by ['lon', 'lat', 'date'] keeping latest update
        unique_df = combined_df.unique(subset=["lon", "lat", "date"], keep="last")

        # Sort deterministically
        final_df = unique_df.sort(["date", "lon", "lat"])

        # Save to Parquet format (and CSV if desired)
        os.makedirs(self.input_rh_csv.parent, exist_ok=True)
        parquet_path = self.input_rh_csv.with_suffix(".parquet")
        final_df.write_parquet(parquet_path, compression="zstd")

        print("\n" + "=" * 80)
        print(f"🎉 PKLG_INPUT_RH CONCATENATION & UPDATE COMPLETE: {parquet_path.name}")
        print(f"[*] Total Rows    : {len(final_df):,}")
        print(f"[*] Date Range    : {final_df['date'].min()} to {final_df['date'].max()}")
        print(f"[*] Parquet Size  : {parquet_path.stat().st_size / 1e6:.2f} MB")
        print("=" * 80)

        return final_df


def main():
    """CLI entry point for Pekalongan Topo & Reanalysis Extractor."""
    parser = argparse.ArgumentParser(description="Extract Topo & Reanalysis for Pekalongan Grid")
    parser.add_argument("--lonlat-file", type=str, default=None, help="Path to _PKLG_LONLAT.csv")
    parser.add_argument("--start-date", type=str, default=None, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="End date (YYYY-MM-DD)")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path in _PKLG_DATA")

    args = parser.parse_args()
    extractor = PklgTopoReanalysisExtractor(
        pklg_lonlat_csv=args.lonlat_file,
        start_date=args.start_date,
        end_date=args.end_date,
        output_csv=args.output,
    )
    extractor.run_pipeline()


if __name__ == "__main__":
    main()
