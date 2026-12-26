"""CHIRPS Satellite & Reanalysis Precipitation Retrieval & Processing Engine (Resilient & Verified).

This module automates the retrieval, decompression, spatial subsetting, and NetCDF
formatting of Climate Hazards Group InfraRed Precipitation with Station data (CHIRPS):
1. Resilient multi-threaded downloading with HTTP Range resumption, exponential backoff,
   and retry mechanisms.
2. Definitive classification of retrieval outcomes:
   - SUCCESS: Data downloaded completely, verified with gzip & rasterio, and processed.
   - CACHED: Data already verified and present in local monthly NetCDF.
   - MISSING: Upstream file does not exist (HTTP 404 on both final & prelim archives).
   - FAILED: File exists or server reachable, but download/verification failed after all retries.
3. Slices rasters precisely to Central Java / Pekalongan domain.
4. Consolidates daily slices into clean monthly NetCDF datasets in `_DATASET_NEW/_DATA_CHIRPS/`.
5. Auto-cleans temporary raw files and partial fragments.
"""

import os
import sys
import gzip
import time
import shutil
import random
import logging
import subprocess
from enum import Enum
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional, Union, List, Tuple, Dict, Any

import requests
import threading
import numpy as np
import rasterio
import xarray as xr
import polars as pl

# Mutex to ensure thread-safe rasterio (GDAL) & NetCDF operations
_RASTER_LOCK = threading.Lock()

try:
    from .config import (
        CHIRPS_NEW_DIR,
        CHIRPS_RAW_DIR,
        CHIRPS_PROCESSED_DIR,
        CENTRAL_JAVA_EXTENT,
        CHIRP_V3_URL_TEMPLATE,
        CHIRPS_V2_URL_TEMPLATE,
        CHIRPS_V2_PRELIM_URL_TEMPLATE,
        START_DATE,
        END_DATE,
        LOGS_DIR,
    )
except (ImportError, ValueError):
    current_dir = Path(__file__).resolve().parent
    if str(current_dir) not in sys.path:
        sys.path.insert(0, str(current_dir))
    from config import (
        CHIRPS_NEW_DIR,
        CHIRPS_RAW_DIR,
        CHIRPS_PROCESSED_DIR,
        CENTRAL_JAVA_EXTENT,
        CHIRP_V3_URL_TEMPLATE,
        CHIRPS_V2_URL_TEMPLATE,
        CHIRPS_V2_PRELIM_URL_TEMPLATE,
        START_DATE,
        END_DATE,
        LOGS_DIR,
    )

try:
    from retrieval_history import RetrievalHistoryManager
except ImportError:
    for parent in Path(__file__).resolve().parents:
        if (parent / "retrieval_history.py").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            from retrieval_history import RetrievalHistoryManager
            break


class CHIRPSStatus(str, Enum):
    """Definitive classification of retrieval status."""
    SUCCESS = "SUCCESS"          # Downloaded, verified, and sliced to NetCDF
    CACHED = "CACHED"            # Already exists in consolidated NetCDF
    MISSING = "MISSING"          # Upstream 404 (not published by CHC)
    FAILED = "FAILED"            # Download / integrity error after all retries


@dataclass
class DateRetrievalReport:
    """Detailed diagnostic report for a single date retrieval."""
    target_date: date
    status: CHIRPSStatus
    message: str
    http_status: Optional[int] = None
    attempts: int = 0
    url_used: Optional[str] = None
    file_path: Optional[Path] = None
    file_size_bytes: int = 0
    elapsed_seconds: float = 0.0


class CHIRPSRetrieval:
    """High-performance, resilient downloader and preprocessor for CHIRPS precipitation datasets."""

    def __init__(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        extent: Optional[Tuple[float, float, float, float]] = None,
        product: str = "chirps-v2.0",
        max_workers: int = 1,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
        num_workers: Optional[int] = None,
        max_retries: int = 5,
        retry_delay: float = 3.0,
        chunk_timeout: int = 45,
        force_re_retrieve: bool = False,
    ):
        """Initialize CHIRPS Retrieval processor.

        Parameters:
            output_dir: Root directory for storing processed NetCDFs (defaults to _DATASET_NEW/_DATA_CHIRPS).
            extent: Bounding box tuple (lon_min, lat_min, lon_max, lat_max).
            product: Data product version ('chirps-v2.0' or 'chirp-v3.0').
            max_workers: Number of parallel download threads (defaults to 2).
            start_date: Optional start date override.
            end_date: Optional end date override.
            num_workers: Alias for max_workers.
            max_retries: Maximum download retry attempts per candidate URL (default: 5).
            retry_delay: Base delay in seconds for exponential backoff (default: 3.0).
            chunk_timeout: Socket read timeout per chunk in seconds (default: 45).
            force_re_retrieve: If True, ignores cached NetCDF data and re-downloads everything.
        """
        self.output_dir = Path(output_dir or CHIRPS_NEW_DIR)
        self.temp_raw_dir = self.output_dir / ".temp_raw"
        self.extent = extent or CENTRAL_JAVA_EXTENT
        self.product = product.lower()
        self.max_workers = num_workers if num_workers is not None else max_workers
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.chunk_timeout = chunk_timeout
        self.force_re_retrieve = force_re_retrieve

        self.start_date = self._parse_date(start_date) if start_date else START_DATE
        self.end_date = self._parse_date(end_date) if end_date else END_DATE

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.temp_raw_dir, exist_ok=True)
        os.makedirs(LOGS_DIR, exist_ok=True)

        # Summary registry
        self.summary: Dict[str, Any] = {}
        self.date_reports: Dict[date, DateRetrievalReport] = {}

        # History tracker
        try:
            self.history_mgr = RetrievalHistoryManager()
        except Exception:
            self.history_mgr = None

    @staticmethod
    def _parse_date(target: Union[str, date, datetime]) -> date:
        """Parse arbitrary date format into standard date object."""
        if isinstance(target, datetime):
            return target.date()
        if isinstance(target, date):
            return target
        clean_str = str(target).strip()[:10]
        return datetime.strptime(clean_str, "%Y-%m-%d").date()

    def _build_candidate_urls(self, d: date) -> List[Tuple[str, str]]:
        """Build priority URL candidates and labels for a given target date."""
        year, month, day = d.year, d.month, d.day
        if "v3" in self.product:
            return [
                (CHIRP_V3_URL_TEMPLATE.format(year=year, month=month, day=day), "CHIRP-v3.0 Final"),
            ]
        else:
            return [
                (CHIRPS_V2_URL_TEMPLATE.format(year=year, month=month, day=day), "CHIRPS-v2.0 Final"),
                (CHIRPS_V2_PRELIM_URL_TEMPLATE.format(year=year, month=month, day=day), "CHIRPS-v2.0 Preliminary"),
            ]

    def _download_resumable(
        self,
        url: str,
        part_path: Path,
        expected_size: Optional[int] = None,
    ) -> Tuple[bool, int, str]:
        """Download file to part_path with byte-range resumption and chunk timeouts."""
        existing_bytes = part_path.stat().st_size if part_path.exists() else 0
        headers = {
            "User-Agent": "S2S-Pekalongan-CHIRPS-Downloader/2.0",
        }

        if existing_bytes > 0:
            headers["Range"] = f"bytes={existing_bytes}-"

        try:
            with requests.get(url, headers=headers, stream=True, timeout=(15, self.chunk_timeout)) as resp:
                status_code = resp.status_code

                if status_code == 404 or status_code == 410:
                    return False, status_code, "HTTP 404/410 Not Found"

                if status_code not in (200, 206):
                    return False, status_code, f"Unexpected HTTP status {status_code}"

                mode = "ab" if status_code == 206 else "wb"
                if status_code == 200 and existing_bytes > 0:
                    existing_bytes = 0

                content_len = resp.headers.get("Content-Length")
                total_expected = (int(content_len) + existing_bytes) if (content_len and status_code == 206) else (int(content_len) if content_len else expected_size)

                with open(part_path, mode) as f:
                    for chunk in resp.iter_content(chunk_size=131072):
                        if chunk:
                            f.write(chunk)

                final_size = part_path.stat().st_size
                if total_expected and final_size < total_expected:
                    return False, status_code, f"Incomplete download: {final_size}/{total_expected} bytes"

                return True, status_code, "Download completed"

        except Exception as e:
            return False, 0, str(e)

    def _download_with_wget_fallback(self, url: str, target_gz: Path) -> bool:
        """Secondary fallback using system wget with resume if available."""
        if not shutil.which("wget"):
            return False
        try:
            cmd = [
                "wget",
                "-c",
                "-t", "2",
                "--timeout=30",
                "-q",
                "-O", str(target_gz),
                url,
            ]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
            return res.returncode == 0 and target_gz.exists() and target_gz.stat().st_size > 1024
        except Exception:
            return False

    def _verify_raster_integrity(self, tif_path: Path) -> bool:
        """Verify that GeoTIFF can be opened by rasterio and contains valid grid dimensions."""
        if not tif_path.exists() or tif_path.stat().st_size < 1024:
            return False
        try:
            with rasterio.open(tif_path) as src:
                h, w = src.shape
                if h <= 0 or w <= 0 or src.crs is None:
                    return False
            return True
        except Exception:
            return False

    def download_raw_raster(self, target_date: date) -> Tuple[CHIRPSStatus, Optional[Path], DateRetrievalReport]:
        """Download remote CHIRPS raster with strict criteria, retries, and integrity verification.

        Criteria:
        - MISSING: All candidate URLs returned HTTP 404 (Upstream not yet released).
        - SUCCESS: Data downloaded completely and verified with gzip & rasterio.
        - FAILED: File exists (or server unreachable), but all retry attempts failed.
        """
        t0 = time.time()
        year, month, day = target_date.year, target_date.month, target_date.day
        stem = f"chirps_{year}_{month:02d}_{day:02d}"
        local_tif = self.temp_raw_dir / f"{stem}.tif"
        local_gz = self.temp_raw_dir / f"{stem}.tif.gz"
        local_part = self.temp_raw_dir / f"{stem}.tif.gz.part"

        # Check existing valid GeoTIFF in temp
        if self._verify_raster_integrity(local_tif):
            report = DateRetrievalReport(
                target_date=target_date,
                status=CHIRPSStatus.SUCCESS,
                message="Loaded existing valid GeoTIFF from temporary cache",
                http_status=200,
                attempts=0,
                file_path=local_tif,
                file_size_bytes=local_tif.stat().st_size,
                elapsed_seconds=round(time.time() - t0, 2),
            )
            return CHIRPSStatus.SUCCESS, local_tif, report

        candidates = self._build_candidate_urls(target_date)
        all_404 = True
        last_error = ""
        total_attempts = 0

        for url, label in candidates:
            is_gz = url.endswith(".gz")
            part_file = local_part if is_gz else (self.temp_raw_dir / f"{stem}.tif.part")
            download_dest = local_gz if is_gz else local_tif

            for attempt in range(1, self.max_retries + 1):
                total_attempts += 1
                success, http_code, err_msg = self._download_resumable(url, part_file)

                if http_code in (404, 410):
                    # Definitive 404 for this candidate: do not retry this candidate!
                    break

                all_404 = False  # At least one candidate endpoint was not 404

                if success:
                    # Move part file to final download file
                    if part_file.exists():
                        shutil.move(str(part_file), str(download_dest))

                    # Decompress if GZIP
                    if is_gz:
                        try:
                            with gzip.open(download_dest, "rb") as gz_in, open(local_tif, "wb") as tif_out:
                                shutil.copyfileobj(gz_in, tif_out)
                        except Exception as gz_err:
                            last_error = f"Corrupted GZIP: {gz_err}"
                            if download_dest.exists():
                                download_dest.unlink()
                            if local_tif.exists():
                                local_tif.unlink()
                            time.sleep(self.retry_delay)
                            continue

                    # Verify raster integrity with rasterio
                    if self._verify_raster_integrity(local_tif):
                        # Success verified!
                        if is_gz and download_dest.exists():
                            download_dest.unlink()

                        report = DateRetrievalReport(
                            target_date=target_date,
                            status=CHIRPSStatus.SUCCESS,
                            message=f"Downloaded and verified via {label}",
                            http_status=http_code,
                            attempts=total_attempts,
                            url_used=url,
                            file_path=local_tif,
                            file_size_bytes=local_tif.stat().st_size,
                            elapsed_seconds=round(time.time() - t0, 2),
                        )
                        return CHIRPSStatus.SUCCESS, local_tif, report
                    else:
                        last_error = "GeoTIFF validation failed (corrupted raster)"
                        if local_tif.exists():
                            local_tif.unlink()
                else:
                    last_error = err_msg

                # Exponential backoff with small random jitter
                backoff = self.retry_delay * (1.5 ** (attempt - 1)) + random.uniform(0.5, 1.5)
                time.sleep(backoff)

            # If requests failed after max retries, try wget as secondary engine
            if not all_404 and is_gz and not local_tif.exists():
                if self._download_with_wget_fallback(url, download_dest):
                    try:
                        with gzip.open(download_dest, "rb") as gz_in, open(local_tif, "wb") as tif_out:
                            shutil.copyfileobj(gz_in, tif_out)
                        if self._verify_raster_integrity(local_tif):
                            if download_dest.exists():
                                download_dest.unlink()
                            report = DateRetrievalReport(
                                target_date=target_date,
                                status=CHIRPSStatus.SUCCESS,
                                message=f"Downloaded via wget fallback ({label})",
                                http_status=200,
                                attempts=total_attempts,
                                url_used=url,
                                file_path=local_tif,
                                file_size_bytes=local_tif.stat().st_size,
                                elapsed_seconds=round(time.time() - t0, 2),
                            )
                            return CHIRPSStatus.SUCCESS, local_tif, report
                    except Exception:
                        pass

            # Clean any remaining partial file for this candidate before trying next
            if part_file.exists():
                part_file.unlink()

        # Clean any remaining temp files
        for p in (local_part, local_gz, local_tif):
            if p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass

        # CRITERIA EVALUATION:
        if all_404:
            # Definitively missing on server
            report = DateRetrievalReport(
                target_date=target_date,
                status=CHIRPSStatus.MISSING,
                message="Data missing upstream: All candidate endpoints returned HTTP 404 (Not yet published by UCSB CHC)",
                http_status=404,
                attempts=total_attempts,
                url_used=candidates[0][0],
                elapsed_seconds=round(time.time() - t0, 2),
            )
            return CHIRPSStatus.MISSING, None, report
        else:
            # File exists or connection failed repeatedly
            report = DateRetrievalReport(
                target_date=target_date,
                status=CHIRPSStatus.FAILED,
                message=f"Download failed after {total_attempts} attempts: {last_error}",
                http_status=0,
                attempts=total_attempts,
                url_used=candidates[0][0],
                elapsed_seconds=round(time.time() - t0, 2),
            )
            return CHIRPSStatus.FAILED, None, report

    def process_date(self, target_date: Union[str, date, datetime]) -> Tuple[Optional[xr.Dataset], DateRetrievalReport]:
        """Download raster, subset to domain, return clean in-memory xr.Dataset, and record report."""
        d = self._parse_date(target_date)
        status, tif_path, report = self.download_raw_raster(d)

        self.date_reports[d] = report

        if status != CHIRPSStatus.SUCCESS or not tif_path or not tif_path.exists():
            return None, report

        try:
            year, month, day = d.year, d.month, d.day
            with _RASTER_LOCK:
                with rasterio.open(tif_path) as src:
                    raster_data = src.read(1).astype("float32")
                    nodata = src.nodata
                    if nodata is not None:
                        raster_data[raster_data == nodata] = np.nan
                    raster_data[raster_data < 0] = np.nan

                    transform = src.transform
                    crs = src.crs
                    height, width = raster_data.shape
                    lon = transform[2] + transform[0] * (np.arange(width) + 0.5)
                    lat = transform[5] + transform[4] * (np.arange(height) + 0.5)

            time_val = np.datetime64(f"{year}-{month:02d}-{day:02d}")

            da = xr.DataArray(
                raster_data,
                coords={"latitude": lat, "longitude": lon},
                dims=["latitude", "longitude"],
                name="precip",
                attrs={
                    "units": "mm/day",
                    "long_name": "Climate Hazards Group InfraRed Precipitation with Station data (CHIRPS)",
                    "crs": str(crs),
                },
            )

            # Spatial subsetting for Central Java / target extent
            lon_min, lon_max = self.extent[0], self.extent[2]
            lat_min, lat_max = min(self.extent[1], self.extent[3]), max(self.extent[1], self.extent[3])
            lat_slice = slice(lat_max, lat_min) if lat[0] > lat[-1] else slice(lat_min, lat_max)
            clipped_da = da.sel(longitude=slice(lon_min, lon_max), latitude=lat_slice)

            ds = clipped_da.expand_dims(time=[time_val]).to_dataset(name="precip")

            # Clean up temporary raw GeoTIFF immediately
            if tif_path.exists():
                tif_path.unlink()

            return ds, report

        except Exception as e:
            if tif_path.exists():
                tif_path.unlink()
            report.status = CHIRPSStatus.FAILED
            report.message = f"Raster processing error: {e}"
            return None, report

    def process_month(self, year: int, month: int, days_list: List[date]) -> Optional[Path]:
        """Process all days of a month concurrently and save a single consolidated monthly NetCDF."""
        month_nc = self.output_dir / f"chirps_{year}_{month:02d}.nc"
        temp_nc = self.output_dir / f"chirps_{year}_{month:02d}.nc.tmp"

        print(f"\n[+] Processing {year}-{month:02d} ({len(days_list)} days) with {self.max_workers} worker threads...")

        # Check existing dates in month_nc if not force_re_retrieve
        cached_datasets: List[xr.Dataset] = []
        days_to_download: List[date] = []

        if month_nc.exists() and not self.force_re_retrieve:
            try:
                with _RASTER_LOCK:
                    with xr.open_dataset(month_nc) as existing_ds:
                        existing_loaded = existing_ds.load()
                
                cached_dates = set()
                if "time" in existing_loaded.coords:
                    cached_dates = {datetime.fromisoformat(str(t)[:10]).date() for t in existing_loaded.time.values}

                for d in days_list:
                    if d in cached_dates:
                        # Extract cached slice
                        dt64 = np.datetime64(d.strftime("%Y-%m-%d"))
                        try:
                            day_slice = existing_loaded.sel(time=[dt64])
                            if not np.isnan(day_slice["precip"].values).all():
                                cached_datasets.append(day_slice)
                                self.date_reports[d] = DateRetrievalReport(
                                    target_date=d,
                                    status=CHIRPSStatus.CACHED,
                                    message="Verified existing record in monthly NetCDF",
                                    http_status=200,
                                )
                                if self.history_mgr:
                                    self.history_mgr.record_date(
                                        "chirps",
                                        d,
                                        status="SUCCESS",
                                        file_path=month_nc.name,
                                        details="Verified existing record in monthly NetCDF"
                                    )
                                print(f"  [~] CACHED : {d.strftime('%Y-%m-%d')} (Already in NetCDF)")
                                continue
                        except Exception:
                            pass
                    days_to_download.append(d)
            except Exception as e:
                print(f"  [*] Notice: Could not read existing {month_nc.name} ({e}), downloading all days.")
                days_to_download = list(days_list)
        else:
            days_to_download = list(days_list)

        # If all days are already cached, return immediately
        if not days_to_download and cached_datasets:
            print(f"[✓] CHIRPS {year}-{month:02d}: All {len(days_list)} days already retrieved and verified in {month_nc.name}. Skipping download.")
            if self.history_mgr:
                self.history_mgr.save()
            return month_nc

        daily_datasets: List[xr.Dataset] = list(cached_datasets)

        if days_to_download:
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_to_date = {executor.submit(self.process_date, d): d for d in days_to_download}
                for future in as_completed(future_to_date):
                    d = future_to_date[future]
                    try:
                        ds, report = future.result()
                        if ds is not None and report.status == CHIRPSStatus.SUCCESS:
                            daily_datasets.append(ds)
                            size_mb = report.file_size_bytes / 1e6
                            if self.history_mgr:
                                self.history_mgr.record_date(
                                    "chirps",
                                    d,
                                    status="SUCCESS",
                                    file_path=month_nc.name,
                                    details=report.message,
                                    size_bytes=report.file_size_bytes
                                )
                            print(f"  [✓] SUCCESS: {d.strftime('%Y-%m-%d')} (Attempt {report.attempts}, {size_mb:.2f} MB, {report.elapsed_seconds}s)")
                        elif report.status == CHIRPSStatus.MISSING:
                            if self.history_mgr:
                                self.history_mgr.record_date(
                                    "chirps",
                                    d,
                                    status="MISSING",
                                    file_path="",
                                    details=report.message
                                )
                            print(f"  [-] MISSING: {d.strftime('%Y-%m-%d')} ({report.message})")
                        else:
                            if self.history_mgr:
                                self.history_mgr.record_date(
                                    "chirps",
                                    d,
                                    status="FAILED",
                                    file_path="",
                                    details=report.message
                                )
                            print(f"  [!] FAILED : {d.strftime('%Y-%m-%d')} ({report.message})")
                    except Exception as e:
                        if self.history_mgr:
                            self.history_mgr.record_date(
                                "chirps",
                                d,
                                status="FAILED",
                                file_path="",
                                details=str(e)
                            )
                        print(f"  [!] ERROR  : {d.strftime('%Y-%m-%d')}: {e}")

        if not daily_datasets:
            print(f"[!] No daily data acquired for {year}-{month:02d}")
            return None

        # Sort datasets chronologically by time
        daily_datasets.sort(key=lambda d: d.time.values[0])

        # Concatenate along time dimension
        combined_ds = xr.concat(daily_datasets, dim="time")
        combined_ds = combined_ds.drop_duplicates(dim="time")
        combined_ds.attrs["title"] = "CHIRPS Monthly Consolidated Daily Precipitation (Central Java Subgrid)"
        combined_ds.attrs["source"] = "UCSB Climate Hazards Center (CHC)"
        combined_ds.attrs["history"] = f"Processed on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        combined_ds.attrs["spatial_extent"] = f"Lon: [{self.extent[0]}, {self.extent[2]}], Lat: [{self.extent[1]}, {self.extent[3]}]"

        # Atomic write to temporary file then replace
        try:
            with _RASTER_LOCK:
                combined_ds.to_netcdf(temp_nc)
                combined_ds.close()
            if temp_nc.exists():
                os.replace(temp_nc, month_nc)
        except Exception as e:
            if temp_nc.exists():
                temp_nc.unlink()
            raise IOError(f"Failed to write NetCDF {month_nc}: {e}")

        if self.history_mgr:
            self.history_mgr.save()

        file_size_kb = month_nc.stat().st_size / 1e3
        print(f"[✓] Saved consolidated NetCDF: {month_nc.name} ({file_size_kb:.1f} KB, {len(combined_ds.time)} steps)")
        return month_nc

    def process_date_range(
        self,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
    ) -> List[Path]:
        """Batch process CHIRPS rasters grouped by month with resilient retry and explicit reporting."""
        start_d = self._parse_date(start_date or self.start_date)
        end_d = self._parse_date(end_date or self.end_date)
        total_days = (end_d - start_d).days + 1

        print("=" * 80)
        print("🌧️  STARTING RESILIENT CHIRPS RETRIEVAL & PROCESSING PIPELINE")
        print(f"[*] Date Range     : {start_d}  --->  {end_d} ({total_days} total days)")
        print(f"[*] Destination    : {self.output_dir}")
        print(f"[*] Max Retries    : {self.max_retries} attempts per candidate URL (Range Resumption ON)")
        print(f"[*] Concurrency    : {self.max_workers} Worker Threads")
        print("=" * 80)

        # Group dates by (year, month)
        from collections import defaultdict
        month_groups: Dict[Tuple[int, int], List[date]] = defaultdict(list)
        all_dates = [start_d + timedelta(days=i) for i in range(total_days)]
        for d in all_dates:
            month_groups[(d.year, d.month)].append(d)

        # Smart history check: Check if all dates are already cached/completed
        if self.history_mgr and not self.force_re_retrieve:
            pending_dates, cached_dates = self.history_mgr.filter_pending_dates("chirps", all_dates)
            all_months_exist = all(
                (self.output_dir / f"chirps_{yr}_{mo:02d}.nc").exists()
                for yr, mo in month_groups.keys()
            )
            if not pending_dates and all_months_exist:
                print(f"  [✓] Checkpoint: All {total_days} requested dates in [{start_d} to {end_d}] already retrieved and verified in history & NetCDF archives.")
                print(f"  [*] Skipping CHIRPS network download completely.")
                results = [self.output_dir / f"chirps_{yr}_{mo:02d}.nc" for yr, mo in sorted(month_groups.keys())]
                self.summary = {
                    "status": "SUCCESS",
                    "netcdf_files": results,
                    "total_days": total_days,
                    "success_count": 0,
                    "cached_count": total_days,
                    "missing_count": 0,
                    "failed_count": 0,
                    "missing_dates": [],
                    "failed_dates": [],
                }
                print("=" * 80)
                print(f"✅ CHIRPS BATCH COMPLETED: {len(results)}/{len(month_groups)} monthly NetCDFs verified in {self.output_dir.name}")
                print("=" * 80)
                return results

        results: List[Path] = []
        for (yr, mo), days in sorted(month_groups.items()):
            nc_file = self.process_month(yr, mo, days)
            if nc_file:
                results.append(nc_file)

        # Remove temporary raw directory
        try:
            if self.temp_raw_dir.exists():
                shutil.rmtree(self.temp_raw_dir, ignore_errors=True)
        except Exception:
            pass

        # Compile final summary
        success_dates = [d for d, r in self.date_reports.items() if r.status == CHIRPSStatus.SUCCESS]
        cached_dates = [d for d, r in self.date_reports.items() if r.status == CHIRPSStatus.CACHED]
        missing_dates = [d for d, r in self.date_reports.items() if r.status == CHIRPSStatus.MISSING]
        failed_dates = [d for d, r in self.date_reports.items() if r.status == CHIRPSStatus.FAILED]

        self.summary = {
            "status": "FAILED" if failed_dates else ("PARTIAL_SUCCESS" if missing_dates else "SUCCESS"),
            "netcdf_files": results,
            "total_days": total_days,
            "success_count": len(success_dates),
            "cached_count": len(cached_dates),
            "missing_count": len(missing_dates),
            "failed_count": len(failed_dates),
            "missing_dates": [d.strftime("%Y-%m-%d") for d in sorted(missing_dates)],
            "failed_dates": [
                {
                    "date": d.strftime("%Y-%m-%d"),
                    "attempts": self.date_reports[d].attempts,
                    "reason": self.date_reports[d].message,
                }
                for d in sorted(failed_dates)
            ],
        }

        print("\n" + "=" * 80)
        print("📊 CHIRPS RETRIEVAL SUMMARY & AUDIT REPORT")
        print("=" * 80)
        print(f"Total Dates Requested       : {total_days}")
        print(f"[✓] Successfully Downloaded : {len(success_dates)} days")
        print(f"[~] Cached from NetCDF      : {len(cached_dates)} days")
        print(f"[-] Missing Upstream (404)  : {len(missing_dates)} days")
        print(f"[!] Failed to Download      : {len(failed_dates)} days")
        print(f"Consolidated NetCDF Files   : {len(results)} saved in {self.output_dir.name}")
        print("=" * 80)

        if missing_dates:
            print("\n[-] Missing Dates (Upstream Not Released Yet by UCSB CHC):")
            for d in sorted(missing_dates):
                print(f"    - {d.strftime('%Y-%m-%d')}: {self.date_reports[d].message}")

        if failed_dates:
            print("\n[!] Failed Dates (Download Error - Requires Network/Pipeline Attention):")
            for d in sorted(failed_dates):
                print(f"    - {d.strftime('%Y-%m-%d')}: {self.date_reports[d].message}")
            print("=" * 80)

        return results

    def download_range(
        self,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
    ) -> Dict[str, Any]:
        """Convenience method matching master orchestrator signature. Returns summary dict."""
        self.process_date_range(start_date or self.start_date, end_date or self.end_date)
        return self.summary

    def run(
        self,
        start_date: Optional[Union[str, date, datetime]] = None,
        end_date: Optional[Union[str, date, datetime]] = None,
    ) -> Dict[str, Any]:
        """Pipeline entry point alias. Returns summary dict."""
        return self.download_range(start_date, end_date)

    def get_summary(self) -> Dict[str, Any]:
        """Return the retrieval audit summary dictionary."""
        return self.summary


# Backwards compatibility alias
GetCHIRPS = CHIRPSRetrieval


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="CHIRPS Resilient Retrieval & NetCDF Processor")
    parser.add_argument("--date", type=str, default=None, help="Single target date (YYYY-MM-DD)")
    parser.add_argument("--start-date", type=str, default=None, help="Batch start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="Batch end date (YYYY-MM-DD)")
    parser.add_argument("--workers", type=int, default=2, help="Parallel download workers (default: 1)")
    parser.add_argument("--retries", type=int, default=5, help="Max retry attempts (default: 5)")
    parser.add_argument("--retry-delay", type=float, default=3.0, help="Retry base delay seconds (default: 3.0)")
    parser.add_argument("--force-re-retrieve", action="store_true", help="Force re-download even if NetCDF has data")
    parser.add_argument("--product", type=str, default="chirps-v2.0", choices=["chirps-v2.0", "chirp-v3.0"], help="CHIRPS product version")

    args = parser.parse_args()
    retriever = CHIRPSRetrieval(
        product=args.product,
        max_workers=args.workers,
        max_retries=args.retries,
        retry_delay=args.retry_delay,
        force_re_retrieve=args.force_re_retrieve,
    )

    if args.date:
        d = retriever._parse_date(args.date)
        retriever.process_month(d.year, d.month, [d])
    elif args.start_date and args.end_date:
        retriever.process_date_range(args.start_date, args.end_date)
    else:
        s_date = START_DATE or date(2025, 9, 30)
        e_date = END_DATE or date(2026, 7, 31)
        print(f"[*] No explicit dates specified. Using dynamic range: {s_date} to {e_date}")
        retriever.process_date_range(s_date, e_date)