"""Automated Data Retrieval Handler for Weather Underground (PWS/AWS) Stations.

This module downloads daily observation tables from Wunderground stations, extracts
only the specified target meteorological variables:
- Hour
- Temp (°F)
- Dew Point Temp (°F)
- RH (%)
- Precip Rate (in)
- Precip Acc (in)
- Date

Includes request retry logic, rate-limiting jitter, and file caching to prevent timeouts.
"""

import os
import sys
import time
import random
import requests
import polars as pl
from datetime import date, timedelta
from bs4 import BeautifulSoup
from typing import List, Optional, Union, Any
from pathlib import Path

# Resolve retrieval config if available
try:
    from ...config import AWS_RAW_DIR, START_DATE, END_DATE
except (ImportError, ValueError):
    try:
        # Fallback dynamic path lookup
        current_dir = Path(__file__).resolve().parent
        config_path = current_dir.parent.parent / "config.py"
        if config_path.exists():
            import importlib.util
            spec = importlib.util.spec_from_file_location("config", str(config_path))
            cfg = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cfg)
            AWS_RAW_DIR = cfg.AWS_RAW_DIR
            START_DATE = cfg.START_DATE
            END_DATE = cfg.END_DATE
        else:
            AWS_RAW_DIR = current_dir.parent.parent.parent / "_DATASET_NEW" / "_DATA_AWS" / "RAW"
            START_DATE = None
            END_DATE = None
    except Exception:
        AWS_RAW_DIR = Path("./_DATASET_NEW/_DATA_AWS/RAW")
        START_DATE = None
        END_DATE = None



class WunderMap_AWS_Retrieval:
    """Retrieval handler for Weather Underground station observations across date ranges.

    Filters and stores only 7 core meteorological variables:
    ['Hour', 'Temp (°F)', 'Dew Point Temp (°F)', 'RH (%)', 'Precip Rate (in)', 'Precip Acc (in)', 'Date']
    """

    DEFAULT_HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
    }

    TARGET_COLUMNS = [
        'Hour', 'Temp (°F)', 'Dew Point Temp (°F)',
        'RH (%)', 'Wind', 'Wind Speed (mph)', 'Precip Rate (in)', 'Precip Acc (in)', 'Date'
    ]

    @staticmethod
    def _load_api_keys() -> List[str]:
        for _p in [p / ".env" for p in Path(__file__).resolve().parents[:8]]:
            if _p.exists() and _p.is_file():
                try:
                    for _line in _p.read_text(encoding="utf-8").splitlines():
                        _line = _line.strip()
                        if _line and not _line.startswith("#") and "=" in _line:
                            _k, _v = _line.split("=", 1)
                            _k, _v = _k.strip(), _v.strip().strip("'\"")
                            if _k and _k not in os.environ:
                                os.environ[_k] = _v
                except Exception:
                    pass
        keys: List[str] = []
        primary = os.getenv("WUNDERGROUND_API_KEY", "").strip()
        if primary:
            keys.append(primary)
        for item in os.getenv("WUNDERGROUND_API_KEYS", "").split(","):
            k = item.strip()
            if k and k not in keys:
                keys.append(k)
        return keys

    API_KEYS = _load_api_keys.__func__()

    @staticmethod
    def format_hour_no_seconds(val: Any) -> str:
        """Format hour string strictly to 24-hour 'HH:MM' without seconds.
        
        Converts 12-hour notations (e.g., '12:04 AM' -> '00:04', '01:30 PM' -> '13:30')
        and 24-hour timestamps (e.g., '00:04:37' -> '00:04') into pure 24-hour HH:MM.
        """
        s = str(val).strip()
        if not s:
            return ""
        upper_s = s.upper()

        # Handle 12-hour AM/PM notation
        if "AM" in upper_s or "PM" in upper_s:
            is_pm = "PM" in upper_s
            clean_s = upper_s.replace("AM", "").replace("PM", "").strip()
            parts = clean_s.split(":")
            if len(parts) >= 2:
                try:
                    hh = int(parts[0])
                    mm = int(parts[1])
                    if is_pm and hh != 12:
                        hh += 12
                    elif not is_pm and hh == 12:
                        hh = 0
                    return f"{hh:02d}:{mm:02d}"
                except ValueError:
                    pass

        # Handle standard 24-hour notation
        parts = s.split(":")
        if len(parts) >= 2:
            try:
                hh = int(parts[0])
                mm = int(parts[1])
                return f"{hh:02d}:{mm:02d}"
            except ValueError:
                pass

        return s

    def __init__(
        self,
        aws_name: str,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        aws_path: Optional[Union[str, Path]] = None,
        max_retries: int = 3,
        request_timeout: int = 15,
        inter_request_sleep: float = 0.5
    ):
        """Initialize WunderMap_AWS_Retrieval instance.

        Parameters:
            aws_name (str): Wunderground Station ID (e.g. 'IPEKAL5').
            start_date (date, optional): Starting date. Defaults to START_DATE from config.
            end_date (date, optional): Ending date. Defaults to END_DATE from config.
            aws_path (str or Path, optional): Base directory to store raw CSVs. Defaults to AWS_RAW_DIR.
            max_retries (int, optional): Maximum HTTP retry attempts per date. Defaults to 3.
            request_timeout (int, optional): HTTP request timeout in seconds. Defaults to 15.
            inter_request_sleep (float, optional): Base sleep between requests in seconds. Defaults to 0.5.
        """
        self.aws_name = str(aws_name).strip()
        self.start_date = start_date or START_DATE
        self.end_date = end_date or END_DATE
        self.aws_path = Path(aws_path) if aws_path else Path(AWS_RAW_DIR)
        self.max_retries = max_retries
        self.request_timeout = request_timeout
        self.inter_request_sleep = inter_request_sleep

        self.date_list: List[date] = []
        self.df = pl.DataFrame()

        # Target station directory: <raw_dir>/<aws_name>/
        self.target_dir = self.aws_path / self.aws_name
        os.makedirs(self.target_dir, exist_ok=True)

        if self.start_date and self.end_date:
            self.date_range()

    def date_range(self, start_date: Optional[date] = None, end_date: Optional[date] = None) -> List[date]:
        """Generate a list of dates between start_date and end_date (inclusive)."""
        s_date = start_date or self.start_date
        e_date = end_date or self.end_date

        if not s_date or not e_date:
            return []

        self.date_list = []
        delta = e_date - s_date
        for i in range(delta.days + 1):
            self.date_list.append(s_date + timedelta(days=i))
        return self.date_list

    def get_data_api(self, obs_date: date) -> pl.DataFrame:
        """Fetch daily observations directly via Weather.com / Wunderground PWS History API."""
        d_compact = obs_date.strftime("%Y%m%d")
        date_str = obs_date.strftime("%Y-%m-%d")

        for key in self.API_KEYS:
            url = (
                f"https://api.weather.com/v2/pws/history/all"
                f"?stationId={self.aws_name}"
                f"&format=json"
                f"&units=e"
                f"&date={d_compact}"
                f"&apiKey={key}"
                f"&numericPrecision=decimal"
            )
            try:
                resp = requests.get(url, timeout=self.request_timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    obs_list = data.get("observations", [])
                    if not obs_list:
                        continue
                    records = []
                    for obs in obs_list:
                        imp = obs.get("imperial", {})
                        loc_time = obs.get("obsTimeLocal", "")
                        raw_hour = loc_time.split(" ")[1] if " " in loc_time else loc_time
                        hour_str = self.format_hour_no_seconds(raw_hour)

                        records.append({
                            "Hour": hour_str,
                            "Temp (°F)": f"{imp.get('tempAvg', '')} °F" if imp.get("tempAvg") is not None else "",
                            "Dew Point Temp (°F)": f"{imp.get('dewptAvg', '')} °F" if imp.get("dewptAvg") is not None else "",
                            "RH (%)": f"{obs.get('humidityAvg', '')} %" if obs.get("humidityAvg") is not None else "",
                            "Wind": str(obs.get("winddirAvg", "")) if obs.get("winddirAvg") is not None else "",
                            "Wind Speed (mph)": f"{imp.get('windspeedAvg', '')} mph" if imp.get("windspeedAvg") is not None else "",
                            "Precip Rate (in)": f"{imp.get('precipRate', 0.0)} in" if imp.get("precipRate") is not None else "0.0 in",
                            "Precip Acc (in)": f"{imp.get('precipTotal', 0.0)} in" if imp.get("precipTotal") is not None else "0.0 in",
                            "Date": date_str
                        })
                    if records:
                        self.df = pl.DataFrame(records).select(self.TARGET_COLUMNS)
                        return self.df
                elif resp.status_code == 429:
                    time.sleep(1.0)
                    continue
            except Exception:
                continue

        return pl.DataFrame()

    def get_data_wundermap(self, obs_date: date) -> pl.DataFrame:
        """Fetch daily observation table from Weather.com API (primary) or Wunderground HTML (fallback).

        Parameters:
            obs_date (date): The observation date.

        Returns:
            pl.DataFrame: DataFrame containing exactly the target columns.
        """
        # 1. Primary: Direct high-fidelity JSON API (bypasses empty HTML shell)
        df_api = self.get_data_api(obs_date)
        if df_api is not None and not df_api.is_empty():
            self.df = df_api
            return self.df

        # 2. Fallback: Traditional HTML table scraper
        date_str = obs_date.strftime('%Y-%m-%d')
        url = f'https://www.wunderground.com/dashboard/pws/{self.aws_name}/table/{date_str}/{date_str}/daily'

        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.get(url, headers=self.DEFAULT_HEADERS, timeout=self.request_timeout)

                if response.status_code != 200:
                    if response.status_code == 429:
                        wait_time = (2 ** attempt) + random.uniform(1.0, 3.0)
                        print(f"[WARN] HTTP 429 (Rate Limit) for {self.aws_name} on {date_str}. Backing off {wait_time:.1f}s...")
                        time.sleep(wait_time)
                        continue

                    print(f"[WARN] HTTP {response.status_code} for station {self.aws_name} on {date_str} (attempt {attempt}/{self.max_retries})")
                    self.df = pl.DataFrame()
                    return self.df

                soup = BeautifulSoup(response.text, 'html.parser')
                tables = soup.find_all('table')

                if not tables:
                    self.df = pl.DataFrame()
                    return self.df

                table = tables[3] if len(tables) >= 4 else tables[-1]

                raw_rows = []
                for tr in table.find_all('tr'):
                    tds = [td.text.strip() for td in tr.find_all('td')]
                    if tds:
                        raw_rows.append(tds)

                if not raw_rows:
                    self.df = pl.DataFrame()
                    return self.df

                # Extract target records directly into structured dicts
                records = []
                for row in raw_rows:
                    formatted_hour = self.format_hour_no_seconds(row[0])
                    if len(row) >= 10:
                        records.append({
                            'Hour': formatted_hour,
                            'Temp (°F)': row[1],
                            'Dew Point Temp (°F)': row[2],
                            'RH (%)': row[3],
                            'Wind': row[4],
                            'Wind Speed (mph)': row[5],
                            'Precip Rate (in)': row[8],
                            'Precip Acc (in)': row[9],
                            'Date': date_str
                        })
                    elif len(row) >= 6:
                        records.append({
                            'Hour': formatted_hour,
                            'Temp (°F)': row[1],
                            'Dew Point Temp (°F)': row[2] if len(row) > 2 else "",
                            'RH (%)': row[3] if len(row) > 3 else "",
                            'Wind': row[4] if len(row) > 4 else "",
                            'Wind Speed (mph)': row[5] if len(row) > 5 else "",
                            'Precip Rate (in)': row[6] if len(row) > 6 else "",
                            'Precip Acc (in)': row[7] if len(row) > 7 else "",
                            'Date': date_str
                        })

                if not records:
                    self.df = pl.DataFrame()
                    return self.df

                self.df = pl.DataFrame(records).select(self.TARGET_COLUMNS)
                return self.df

            except (requests.RequestException, Exception) as err:
                if attempt == self.max_retries:
                    print(f"[ERROR] Failed {self.aws_name} on {date_str} after {self.max_retries} attempts: {err}")
                    self.df = pl.DataFrame()
                    return self.df
                time.sleep(1.0 * attempt)

        self.df = pl.DataFrame()
        return self.df

    def download_daily_data_wundermap(self, skip_existing: bool = True) -> int:
        """Iterate across all dates in self.date_list, download observation tables,
        and save standardized CSV files containing only the 7 target columns.

        Parameters:
            skip_existing (bool, optional): Skip downloading if CSV already exists and is non-empty. Defaults to True.

        Returns:
            int: Number of successfully downloaded / existing valid date records.
        """
        if not self.date_list:
            self.date_range()

        total_downloaded = 0
        total_skipped = 0
        total_missing = 0
        total_dates = len(self.date_list)

        print(f"[+] Starting Wunderground retrieval for {self.aws_name} ({self.start_date} to {self.end_date}, total {total_dates} days)...")
        print(f"[+] Target RAW storage: {self.target_dir}")

        for idx, obs_date in enumerate(self.date_list, start=1):
            date_str = obs_date.strftime('%Y-%m-%d')
            file_path = self.target_dir / f"{date_str}.csv"

            # Check if already downloaded
            if skip_existing and file_path.exists() and file_path.stat().st_size > 100:
                total_skipped += 1
                continue

            self.get_data_wundermap(obs_date)

            if self.df is not None and not self.df.is_empty():
                self.df.write_csv(file_path)
                total_downloaded += 1
                if idx % 30 == 0 or idx == total_dates:
                    print(f"  [{idx}/{total_dates}] Progress for {self.aws_name}: saved {date_str}.csv")
            else:
                total_missing += 1

            # Sleep slightly with jitter to prevent rate limiting
            jitter = random.uniform(0.3, 0.8)
            time.sleep(self.inter_request_sleep + jitter)

        print(f"[✓] Retrieval complete for {self.aws_name}: {total_downloaded} new, {total_skipped} existing, {total_missing} missing (Total: {total_dates} days).")
        return total_downloaded + total_skipped