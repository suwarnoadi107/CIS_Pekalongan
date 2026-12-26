"""Topographic Feature Extraction and Solar Hillshade Calculation Engine (Pure Polars).

This module calculates geospatial and topographic metrics for active AWS/PWS weather stations:
1. Elevation (`elev`) and Local Relief (`relief_10km`) from 30m SRTM DEM.
2. Terrain Slope (`slope`) and Aspect Azimuth (`aspect`).
3. Distance to Coastline (`dist_coast_m` and `dist_coast_km`) using vector coastline shapefiles.
4. Daily 13:00 WIB Solar Position & Hillshade (`hillshade`) across dynamic date ranges.
5. Automated Loading and Concatenation with existing datasets in `_DATASET_NEW/_DATA_TOPO/` using Polars.
"""

import os
import sys
import logging
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, Union, List, Tuple, Dict, Any

import numpy as np
import polars as pl
import rasterio
from rasterio.windows import Window
from rasterio.transform import rowcol
from pyproj import Transformer
from shapely.geometry import shape, Point
from shapely.ops import transform as shp_transform

# Optional pvlib import with pure-numpy astronomical fallback
try:
    import pvlib
    PVLIB_AVAILABLE = True
except ImportError:
    PVLIB_AVAILABLE = False

# Optional geopandas import with pyshp/shapely fallback
try:
    import geopandas as gpd
    GEOPANDAS_AVAILABLE = True
except ImportError:
    GEOPANDAS_AVAILABLE = False

try:
    import shapefile
    PYSHP_AVAILABLE = True
except ImportError:
    PYSHP_AVAILABLE = False

try:
    from .config import (
        DEM_SRTM_FILE,
        ACTIVE_AWS_FILE,
        COASTLINE_FILE,
        DATA_TOPO_DIR,
        UPDATED_TOPO_FILE,
        START_DATE,
        END_DATE,
        LOGS_DIR,
    )
except (ImportError, ValueError):
    current_dir = Path(__file__).resolve().parent
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    from config import (
        DEM_SRTM_FILE,
        ACTIVE_AWS_FILE,
        COASTLINE_FILE,
        DATA_TOPO_DIR,
        UPDATED_TOPO_FILE,
        START_DATE,
        END_DATE,
        LOGS_DIR,
    )


def calculate_solar_position_fallback(date_list: List[date], lat: float, lon: float, hour_wib: float = 13.0) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate solar altitude (elevation angle) and azimuth using standard NOAA/NREL astronomical algorithms.

    Parameters:
        date_list: List of datetime.date objects.
        lat: Latitude in decimal degrees.
        lon: Longitude in decimal degrees.
        hour_wib: Observation hour in Western Indonesian Time (WIB = UTC+7). Defaults to 13.0 (13:00 WIB).

    Returns:
        tuple[np.ndarray, np.ndarray]: (altitude_deg, azimuth_deg)
    """
    # WIB is UTC+7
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

    # True solar time offset in minutes
    time_offset = eqtime + 4.0 * lon
    tst = hour_utc * 60.0 + time_offset
    solar_hour_angle = np.radians((tst / 4.0) - 180.0)

    lat_rad = np.radians(lat)

    # Solar zenith and altitude
    cos_zenith = np.sin(lat_rad) * np.sin(decl) + np.cos(lat_rad) * np.cos(decl) * np.cos(solar_hour_angle)
    zenith = np.arccos(np.clip(cos_zenith, -1.0, 1.0))
    altitude_deg = np.degrees(np.pi / 2.0 - zenith)

    # Solar azimuth
    cos_azimuth = (np.sin(decl) * np.cos(lat_rad) - np.cos(decl) * np.sin(lat_rad) * np.cos(solar_hour_angle)) / np.sin(zenith)
    azimuth_deg = np.degrees(np.arccos(np.clip(cos_azimuth, -1.0, 1.0)))
    azimuth_deg = np.where(solar_hour_angle > 0, 360.0 - azimuth_deg, azimuth_deg)

    return altitude_deg, azimuth_deg


class TopoExtraction:
    """Extracts topographic attributes and daily hillshade metrics for weather stations using Polars."""

    TARGET_COLUMNS = [
        "lon", "lat", "date", "hillshade", "ID",
        "Longitude", "Latitude", "Elevasi (m)", "elev",
        "relief_10km", "dist_coast_m", "dist_coast_km"
    ]

    def __init__(
        self,
        dem_srtm_file: Optional[Union[str, Path]] = None,
        path_output: Optional[Union[str, Path]] = None,
        aws_station_file: Optional[Union[str, Path]] = None,
        coastline_file: Optional[Union[str, Path]] = None,
        topo_file: Optional[Union[str, Path]] = None,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
    ):
        """Initialize the TopoExtraction processor.

        Parameters:
            dem_srtm_file: Path to 30m SRTM DEM GeoTIFF.
            path_output: Destination output directory.
            aws_station_file: CSV file containing active AWS stations.
            coastline_file: Vector shapefile for coastline distance.
            topo_file: Master accumulated `_DATA_TOPO.csv` file path.
            start_date: Start date for daily hillshade calculation.
            end_date: End date for daily hillshade calculation.
        """
        self.dem_srtm_file = Path(dem_srtm_file or DEM_SRTM_FILE)
        self.path_output = Path(path_output or DATA_TOPO_DIR)
        self.aws_station_file = Path(aws_station_file or ACTIVE_AWS_FILE)
        self.coastline_file = Path(coastline_file or COASTLINE_FILE)
        self.topo_file = Path(topo_file or UPDATED_TOPO_FILE)

        # Parse start_date and end_date
        self.start_date = self._parse_date(start_date or START_DATE)
        self.end_date = self._parse_date(end_date or END_DATE)

        # In-memory datasets
        self.aws_data: Optional[pl.DataFrame] = None
        self.coastline_geoms: Optional[List[Any]] = None
        self.tree: Optional[Any] = None
        self.transformer_to_utm: Optional[Transformer] = None

        os.makedirs(self.path_output, exist_ok=True)
        os.makedirs(LOGS_DIR, exist_ok=True)

    @staticmethod
    def _parse_date(d: Any) -> Optional[date]:
        if d is None:
            return None
        if isinstance(d, datetime):
            return d.date()
        if isinstance(d, date):
            return d
        try:
            return datetime.strptime(str(d).strip()[:10], "%Y-%m-%d").date()
        except Exception:
            return None

    def load_aws_stations(self) -> pl.DataFrame:
        """Load and clean target weather station metadata from CSV using Polars."""
        if not self.aws_station_file.exists():
            raise FileNotFoundError(f"AWS station file not found at: {self.aws_station_file}")

        df = pl.read_csv(self.aws_station_file)

        # Identify columns dynamically
        cols = df.columns
        id_col = next((c for c in ["station_id", "ID", "id"] if c in cols), cols[0])
        name_col = next((c for c in ["station_name", "NAME", "name", "neighborhood"] if c in cols), id_col)
        lat_col = next((c for c in ["latitude", "lat", "Lat"] if c in cols), None)
        lon_col = next((c for c in ["longitude", "lon", "Lon"] if c in cols), None)

        if not lat_col or not lon_col:
            raise ValueError(f"Latitude and Longitude columns not found in {self.aws_station_file}")

        # Filter valid numeric coordinates
        df = df.filter(pl.col(lat_col).is_not_null() & pl.col(lon_col).is_not_null())
        df = df.with_columns([
            pl.col(id_col).cast(pl.String).alias("ID"),
            pl.col(name_col).cast(pl.String).alias("NAME"),
            pl.col(lon_col).cast(pl.Float64).round(6).alias("lon"),
            pl.col(lat_col).cast(pl.Float64).round(6).alias("lat"),
        ])

        # Formatted string representations
        df = df.with_columns([
            pl.when(pl.col("lon") >= 0)
            .then(pl.col("lon").abs().round(2).cast(pl.String) + " °E")
            .otherwise(pl.col("lon").abs().round(2).cast(pl.String) + " °W")
            .alias("Longitude"),
            pl.when(pl.col("lat") >= 0)
            .then(pl.col("lat").abs().round(2).cast(pl.String) + " °N")
            .otherwise(pl.col("lat").abs().round(2).cast(pl.String) + " °S")
            .alias("Latitude"),
        ])

        # Check for recorded elevation
        elev_col = next((c for c in ["Elevasi (m)", "elevation", "elev", "altitude"] if c in cols), None)
        if elev_col:
            df = df.with_columns(pl.col(elev_col).fill_null(0).cast(pl.Int64).alias("Elevasi (m)"))
        else:
            df = df.with_columns(pl.lit(0).cast(pl.Int64).alias("Elevasi (m)"))

        # Deduplicate stations
        self.aws_data = df.unique(subset=["ID"], keep="first").sort("ID")
        print(f"[+] Loaded {len(self.aws_data)} unique weather stations from {self.aws_station_file.name}")
        return self.aws_data

    def load_coastline(self) -> None:
        """Load vector coastline shapefile with spatial bounding box filter and build index."""
        if not self.coastline_file.exists():
            print(f"[!] Warning: Coastline file {self.coastline_file} not found. Coastline distance will default to NaN.")
            self.coastline_geoms = None
            return

        print(f"[+] Loading coastline geometries from {self.coastline_file.name}...")
        self.transformer_to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32748", always_xy=True)
        java_bbox = (105.0, -9.5, 116.5, -5.5)  # [minx, miny, maxx, maxy]

        if GEOPANDAS_AVAILABLE:
            try:
                gdf = gpd.read_file(self.coastline_file, bbox=java_bbox)
                self.coastline_geoms = [g for g in gdf.geometry if g is not None and not g.is_empty]
            except Exception as e:
                print(f"[!] GeoPandas load failed: {e}. Falling back to pyshp...")
                self.coastline_geoms = None

        if self.coastline_geoms is None and PYSHP_AVAILABLE:
            try:
                sf = shapefile.Reader(str(self.coastline_file))
                self.coastline_geoms = []
                for s in sf.shapes():
                    if not s.points:
                        continue
                    b = s.bbox
                    if not (b[2] < java_bbox[0] or b[0] > java_bbox[2] or b[3] < java_bbox[1] or b[1] > java_bbox[3]):
                        self.coastline_geoms.append(shape(s))
            except Exception as e:
                print(f"[!] pyshp load failed: {e}")
                self.coastline_geoms = None

        if self.coastline_geoms:
            from shapely.strtree import STRtree
            self.tree = STRtree(self.coastline_geoms)
            print(f"[+] Built spatial STRtree index with {len(self.coastline_geoms)} regional coastline segments.")

    def compute_distance_to_coast(self, lon: float, lat: float) -> Tuple[float, float]:
        """Compute nearest distance to coastline in meters and kilometers."""
        if self.tree is None or not self.coastline_geoms:
            return float("nan"), float("nan")

        pt_wgs = Point(lon, lat)
        try:
            nearest_idx = self.tree.nearest(pt_wgs)
            nearest_geom = self.coastline_geoms[nearest_idx]

            pt_utm = shp_transform(self.transformer_to_utm.transform, pt_wgs)
            geom_utm = shp_transform(self.transformer_to_utm.transform, nearest_geom)
            dist_m = float(pt_utm.distance(geom_utm))
            return dist_m, dist_m / 1000.0
        except Exception:
            return float("nan"), float("nan")

    def extract_dem_raster(self) -> pl.DataFrame:
        """Extract elevation, slope, aspect, relief_10km, and distance to coast for all stations."""
        if self.aws_data is None:
            self.load_aws_stations()
        if self.coastline_geoms is None:
            self.load_coastline()

        if not self.dem_srtm_file.exists():
            raise FileNotFoundError(f"DEM GeoTIFF not found at: {self.dem_srtm_file}")

        print(f"[+] Extracting topographic features from DEM ({self.dem_srtm_file.name})...")

        elevations = []
        slopes = []
        aspects = []
        reliefs_10km = []
        dists_m = []
        dists_km = []

        with rasterio.open(self.dem_srtm_file) as src:
            for row in self.aws_data.iter_rows(named=True):
                lon, lat = row["lon"], row["lat"]
                r, c = rowcol(src.transform, lon, lat)

                # Check bounds
                if not (0 <= r < src.height and 0 <= c < src.width):
                    elevations.append(0.0)
                    slopes.append(0.0)
                    aspects.append(0.0)
                    reliefs_10km.append(0.0)
                    dist_m, dist_km = self.compute_distance_to_coast(lon, lat)
                    dists_m.append(dist_m)
                    dists_km.append(dist_km)
                    continue

                # Local window of ~350x350 pixels (approx 10.5 km radius) for fast relief calculation
                win_size = 350
                half = win_size // 2
                r_start, c_start = max(0, r - half), max(0, c - half)
                r_end, c_end = min(src.height, r + half), min(src.width, c + half)

                window = Window(c_start, r_start, c_end - c_start, r_end - r_start)
                patch = src.read(1, window=window).astype("float64")
                patch[patch == src.nodata] = np.nan

                # Exact elevation
                center_r, center_c = r - r_start, c - c_start
                val_elev = patch[center_r, center_c]
                val_elev = 0.0 if np.isnan(val_elev) or val_elev < 0 else float(val_elev)

                # Gradient / Slope / Aspect (30m resolution)
                res_m = 30.0
                gy, gx = np.gradient(patch, res_m, res_m)
                slope_deg = float(np.degrees(np.arctan(np.sqrt(gx**2 + gy**2)))[center_r, center_c])
                azimuth_deg = float((np.degrees(np.arctan2(gy, -gx)) % 360)[center_r, center_c])

                # 10km relief
                relief_val = float(np.nanmax(patch) - np.nanmin(patch)) if not np.all(np.isnan(patch)) else 0.0

                # Coastline distance
                dist_m, dist_km = self.compute_distance_to_coast(lon, lat)

                elevations.append(val_elev)
                slopes.append(slope_deg)
                aspects.append(azimuth_deg)
                reliefs_10km.append(relief_val)
                dists_m.append(dist_m)
                dists_km.append(dist_km)

        # Update Polars DataFrame
        self.aws_data = self.aws_data.with_columns([
            pl.Series("elev", elevations, dtype=pl.Float64),
            pl.Series("slope", slopes, dtype=pl.Float64),
            pl.Series("aspect", aspects, dtype=pl.Float64),
            pl.Series("relief_10km", reliefs_10km, dtype=pl.Float64),
            pl.Series("dist_coast_m", dists_m, dtype=pl.Float64),
            pl.Series("dist_coast_km", dists_km, dtype=pl.Float64),
        ])

        # If Elevasi (m) is 0, populate from elev
        self.aws_data = self.aws_data.with_columns(
            pl.when(pl.col("Elevasi (m)") > 0)
            .then(pl.col("Elevasi (m)"))
            .otherwise(pl.col("elev").round(0).cast(pl.Int64))
            .alias("Elevasi (m)")
        )

        print("[+] Topographic extraction completed successfully.")
        return self.aws_data

    def calculate_daily_hillshade(self) -> pl.DataFrame:
        """Calculate daily solar hillshade for each station across the configured date range."""
        if self.aws_data is None or "slope" not in self.aws_data.columns:
            self.extract_dem_raster()

        if self.start_date is None or self.end_date is None:
            raise ValueError("Start date and End date must be provided for hillshade calculation.")

        start_d = self.start_date
        end_d = self.end_date
        total_days = (end_d - start_d).days + 1
        date_list = [start_d + timedelta(days=i) for i in range(total_days)]
        dates_str = [d.strftime("%Y-%m-%d") for d in date_list]

        print(f"[+] Calculating 13:00 WIB daily hillshade from {dates_str[0]} to {dates_str[-1]} ({len(dates_str)} days)...")

        records: Dict[str, list] = {col: [] for col in self.TARGET_COLUMNS}

        for row in self.aws_data.iter_rows(named=True):
            lat = row["lat"]
            lon = row["lon"]
            slope_deg = row["slope"]
            aspect_deg = row["aspect"]

            if PVLIB_AVAILABLE:
                try:
                    import pandas as pd
                    times_pd = pd.date_range(dates_str[0], dates_str[-1], freq="D", tz="Asia/Jakarta") + pd.Timedelta(hours=13)
                    solpos = pvlib.solarposition.get_solarposition(times_pd, lat, lon)
                    altitude_deg = solpos["apparent_elevation"].values
                    azimuth_deg = solpos["azimuth"].values
                except Exception:
                    altitude_deg, azimuth_deg = calculate_solar_position_fallback(date_list, lat, lon, hour_wib=13.0)
            else:
                altitude_deg, azimuth_deg = calculate_solar_position_fallback(date_list, lat, lon, hour_wib=13.0)

            # Hillshade computation
            slope_rad = np.radians(slope_deg)
            aspect_rad = np.radians(aspect_deg)
            alt_rad = np.radians(altitude_deg)
            az_rad = np.radians(azimuth_deg)

            hs = (np.sin(alt_rad) * np.sin(slope_rad) +
                  np.cos(alt_rad) * np.cos(slope_rad) * np.cos(az_rad - aspect_rad))
            hs_clipped = np.clip(hs, 0.0, 1.0)

            n_dates = len(dates_str)
            records["lon"].extend([lon] * n_dates)
            records["lat"].extend([lat] * n_dates)
            records["date"].extend(dates_str)
            records["hillshade"].extend([float(v) for v in hs_clipped])
            records["ID"].extend([row["ID"]] * n_dates)
            records["Longitude"].extend([row["Longitude"]] * n_dates)
            records["Latitude"].extend([row["Latitude"]] * n_dates)
            records["Elevasi (m)"].extend([row["Elevasi (m)"]] * n_dates)
            records["elev"].extend([row["elev"]] * n_dates)
            records["relief_10km"].extend([row["relief_10km"]] * n_dates)
            records["dist_coast_m"].extend([row["dist_coast_m"]] * n_dates)
            records["dist_coast_km"].extend([row["dist_coast_km"]] * n_dates)

        new_topo_df = pl.DataFrame(records, schema={
            "lon": pl.Float64,
            "lat": pl.Float64,
            "date": pl.String,
            "hillshade": pl.Float64,
            "ID": pl.String,
            "Longitude": pl.String,
            "Latitude": pl.String,
            "Elevasi (m)": pl.Int64,
            "elev": pl.Float64,
            "relief_10km": pl.Float64,
            "dist_coast_m": pl.Float64,
            "dist_coast_km": pl.Float64,
        })

        print(f"[+] Computed {len(new_topo_df)} daily topographic records across {len(self.aws_data)} stations.")
        return new_topo_df

    def load_and_concat_existing_topo(self, new_topo_df: pl.DataFrame) -> pl.DataFrame:
        """Load existing master dataset from DATA_TOPO_DIR,

        concatenate with newly computed records along matching columns,
        deduplicate on (ID, date), and save back to disk using Polars.
        """
        target_path = self.topo_file
        if not target_path.exists():
            if target_path.with_suffix(".parquet").exists():
                target_path = target_path.with_suffix(".parquet")
            elif target_path.with_suffix(".csv").exists():
                target_path = target_path.with_suffix(".csv")

        print(f"[+] Loading and concatenating with master dataset at: {target_path}...")

        if target_path.exists():
            try:
                existing_df = pl.read_parquet(target_path) if target_path.suffix == ".parquet" else pl.read_csv(target_path)
                print(f"[*] Found existing master dataset with {len(existing_df)} rows and {len(existing_df.columns)} columns.")

                common_cols = [c for c in self.TARGET_COLUMNS if c in existing_df.columns and c in new_topo_df.columns]
                if not common_cols:
                    common_cols = [c for c in new_topo_df.columns if c in existing_df.columns]

                combined_df = pl.concat(
                    [existing_df.select(common_cols), new_topo_df.select(common_cols)],
                    how="vertical_relaxed"
                )
            except Exception as e:
                print(f"[!] Warning: Failed to read existing master dataset ({e}). Using new records only.")
                combined_df = new_topo_df.select(self.TARGET_COLUMNS)
        else:
            print("[*] No prior master dataset found. Creating new master file.")
            combined_df = new_topo_df.select(self.TARGET_COLUMNS)

        # Deduplicate by ID and date (or lon, lat, date), keeping the latest record
        dedup_keys = ["ID", "date"] if "ID" in combined_df.columns and "date" in combined_df.columns else ["lon", "lat", "date"]
        initial_len = len(combined_df)
        combined_df = combined_df.unique(subset=dedup_keys, keep="last")
        print(f"[*] Deduplication: {initial_len} -> {len(combined_df)} unique records.")

        # Sort chronologically and by ID
        sort_cols = [c for c in ["date", "ID"] if c in combined_df.columns]
        if sort_cols:
            combined_df = combined_df.sort(sort_cols)

        # Save to disk using Polars in Parquet format
        out_pq = self.topo_file.with_suffix(".parquet")
        os.makedirs(out_pq.parent, exist_ok=True)
        combined_df.write_parquet(out_pq, compression="zstd")
        print(f"[+] Master topographic dataset saved successfully to: {out_pq} ({out_pq.stat().st_size / 1e6:.2f} MB)")
        return combined_df

    def run_pipeline(self) -> pl.DataFrame:
        """Run the complete end-to-end topographic extraction and master concatenation pipeline."""
        print("=" * 65)
        print("⛰️  STARTING TOPOGRAPHIC EXTRACTION & CONCATENATION PIPELINE")
        print("=" * 65)
        self.load_aws_stations()
        self.load_coastline()
        self.extract_dem_raster()
        new_df = self.calculate_daily_hillshade()
        final_df = self.load_and_concat_existing_topo(new_df)
        print("=" * 65)
        print("✅ TOPOGRAPHIC PIPELINE EXECUTION FINISHED SUCCESSFULLY")
        print("=" * 65)
        return final_df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract Topographic Features and Concat with Master Dataset (Pure Polars)")
    parser.add_argument("--start-date", type=str, default=None, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="End date (YYYY-MM-DD)")
    parser.add_argument("--dem", type=str, default=None, help="Path to SRTM DEM GeoTIFF")
    parser.add_argument("--coastline", type=str, default=None, help="Path to coastline shapefile")
    parser.add_argument("--stations", type=str, default=None, help="Path to active stations CSV")
    parser.add_argument("--output", type=str, default=None, help="Path to master _DATA_TOPO.csv")

    args = parser.parse_args()

    extractor = TopoExtraction(
        dem_srtm_file=args.dem,
        coastline_file=args.coastline,
        aws_station_file=args.stations,
        topo_file=args.output,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    extractor.run_pipeline()
