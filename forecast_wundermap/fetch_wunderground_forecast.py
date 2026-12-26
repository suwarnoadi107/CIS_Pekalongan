#!/usr/bin/env python3
"""
System to retrieve daily and all hourly weather forecast data from Weather Underground
for stations IPEKAL5, IPEKAL6, IPEKAL7, and IPEKAL8 (Banyumas / Pekalongan area, ID)
and export them into CSV format (both individual station CSVs and combined all-station CSVs).

Target URLs:
- Daily Forecast:  https://www.wunderground.com/forecast/id/banyumas/{STATION_ID}
- Hourly Forecast: https://www.wunderground.com/hourly/id/banyumas/{STATION_ID}
"""

import argparse
import csv
import json
import logging
import os
import re
import sys
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

DEFAULT_STATIONS = ["IPEKAL5", "IPEKAL6", "IPEKAL7", "IPEKAL8"]


def _load_env() -> None:
    """Load environment variables from local or root CIS_Pekalongan .env files."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cis_root = os.path.dirname(script_dir)
    for env_path in (
        os.path.join(script_dir, ".env"),
        os.path.join(cis_root, ".env"),
        os.path.join(os.getcwd(), ".env"),
    ):
        if os.path.isfile(env_path):
            try:
                with open(env_path, "r", encoding="utf-8") as fh:
                    for raw_line in fh:
                        line = raw_line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            k = k.strip()
                            v = v.strip().strip("'\"")
                            if k and k not in os.environ:
                                os.environ[k] = v
            except Exception:
                pass


_load_env()

# Fallback metadata if HTML scraping is bypassed or attributes change (loaded from .env)
FALLBACK_API_KEY = os.getenv(
    "WUNDERGROUND_FORECAST_API_KEY",
    os.getenv("WUNDERGROUND_API_KEY", ""),
)
FALLBACK_API_URL = os.getenv("WUNDERGROUND_BASE_URL", "https://api.weather.com")

FALLBACK_STATIONS_META: Dict[str, Dict[str, str]] = {
    "IPEKAL5": {
        "station_id": "IPEKAL5",
        "station_name": "Krapyak, ID",
        "place_id": "899624c22aa24eab65e598e8c21d45096a052c5205d6ff1c2abea99aa7efa8f1",
        "latitude": "-6.869",
        "longitude": "109.691",
        "elevation_m": "1",
    },
    "IPEKAL6": {
        "station_id": "IPEKAL6",
        "station_name": "Jeruksari, ID",
        "place_id": "c225b1602c3fc8e24ada97d35a64b6a6a00e219eb3617ab9ddb5c4485fd06cfa",
        "latitude": "-6.874",
        "longitude": "109.658",
        "elevation_m": "0",
    },
    "IPEKAL7": {
        "station_id": "IPEKAL7",
        "station_name": "Jolotigo, ID",
        "place_id": "988d8192f2611ed991f8d553a9ab8ab2ea952b11ba8b786dfa116d565a22de92",
        "latitude": "-7.077",
        "longitude": "109.743",
        "elevation_m": "236",
    },
    "IPEKAL8": {
        "station_id": "IPEKAL8",
        "station_name": "Simego, ID",
        "place_id": "44f2e7548253259016b7a71e67a8a3b61bd5ffb230cbd1c9de61b4fa6439edc3",
        "latitude": "-7.181",
        "longitude": "109.707",
        "elevation_m": "476",
    },
}

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/128.0.0.0 Safari/537.36"
)


def fetch_url_text(url: str, timeout: int = 20) -> str:
    """Fetch raw text content from a URL."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def fetch_json(url: str, timeout: int = 20) -> Dict[str, Any]:
    """Fetch and parse JSON from a URL."""
    raw = fetch_url_text(url, timeout=timeout)
    return json.loads(raw)


def extract_page_metadata(html: str, station_id: str = "IPEKAL8") -> Dict[str, str]:
    """
    Extract API_KEY, API_URL, placeId, stationId, stationName, elevation, and coordinates
    from a Weather Underground forecast or hourly HTML page.
    """
    st_upper = station_id.upper()
    fallback = FALLBACK_STATIONS_META.get(st_upper, FALLBACK_STATIONS_META["IPEKAL8"])

    meta = {
        "api_key": FALLBACK_API_KEY,
        "api_url": FALLBACK_API_URL,
        "place_id": fallback["place_id"],
        "station_id": fallback["station_id"],
        "station_name": fallback["station_name"],
        "latitude": fallback["latitude"],
        "longitude": fallback["longitude"],
        "elevation_m": fallback["elevation_m"],
        "units": "m",
        "language": "en-US",
    }

    if not html:
        return meta

    api_key_match = re.search(r'"API_KEY"\s*:\s*"([^"]+)"', html)
    if api_key_match:
        meta["api_key"] = api_key_match.group(1)

    api_url_match = re.search(r'"API_URL"\s*:\s*"([^"]+)"', html)
    if api_url_match:
        meta["api_url"] = api_url_match.group(1)

    place_id_match = re.search(r'data-place-?id="([a-f0-9]{32,})"', html)
    if not place_id_match:
        place_id_match = re.search(r'"placeId"\s*:\s*"([a-f0-9]{32,})"', html)
    if place_id_match:
        meta["place_id"] = place_id_match.group(1)

    pws_match = re.search(r'data-pwsid="([^"]+)"', html)
    if pws_match:
        meta["station_id"] = pws_match.group(1)

    name_match = re.search(r'data-name="([^"]+)"', html)
    if name_match:
        meta["station_name"] = name_match.group(1)

    coord_match = re.search(r'data-coordinate="([^",]+),([^"]+)"', html)
    if coord_match:
        meta["latitude"] = coord_match.group(1)
        meta["longitude"] = coord_match.group(2)

    elev_match = re.search(r"Elev\s*<strong>([^<]+)</strong>", html)
    if elev_match:
        meta["elevation_m"] = elev_match.group(1).strip()

    return meta


def format_time_12h(iso_time_str: Optional[str]) -> str:
    """Convert ISO local timestamp (e.g. 2026-11-09T23:00:00+0700) to '11:00 pm'."""
    if not iso_time_str or len(iso_time_str) < 16:
        return ""
    try:
        time_part = iso_time_str[11:16]
        hour_str, minute_str = time_part.split(":")
        hour = int(hour_str)
        am_pm = "pm" if hour >= 12 else "am"
        hour_12 = hour % 12
        if hour_12 == 0:
            hour_12 = 12
        return f"{hour_12}:{minute_str} {am_pm}"
    except Exception:
        return iso_time_str


def retrieve_daily_forecast(
    meta: Dict[str, str], day_period: str = "10day"
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Retrieve daily forecast data from the Weather.com v3 Daily Forecast API used by Wunderground.
    Returns:
      - daily_rows: 1 row per day (including both summary and day/night daypart columns)
      - daypart_rows: 1 row per half-day period (Day / Night)
    """
    params = urllib.parse.urlencode({
        "placeid": meta["place_id"],
        "units": meta["units"],
        "language": meta["language"],
        "format": "json",
        "apiKey": meta["api_key"],
    })
    url = f"{meta['api_url']}/v3/wx/forecast/daily/{day_period}?{params}"
    logger.info("[%s] Fetching daily forecast API (%s)...", meta["station_id"], day_period)
    data = fetch_json(url)

    valid_times = data.get("validTimeLocal", [])
    num_days = len(valid_times)
    daypart_obj = (data.get("daypart") or [{}])[0]

    def get_list_val(obj: Dict[str, Any], key: str, idx: int) -> Any:
        arr = obj.get(key)
        if isinstance(arr, list) and 0 <= idx < len(arr):
            return arr[idx]
        return None

    daily_rows: List[Dict[str, Any]] = []
    daypart_rows: List[Dict[str, Any]] = []

    for i in range(num_days):
        valid_local = get_list_val(data, "validTimeLocal", i) or ""
        date_str = valid_local[:10] if valid_local else ""
        day_idx = 2 * i
        night_idx = 2 * i + 1

        temp_max = get_list_val(data, "temperatureMax", i)
        cal_temp_max = get_list_val(data, "calendarDayTemperatureMax", i)
        temp_min = get_list_val(data, "temperatureMin", i)
        cal_temp_min = get_list_val(data, "calendarDayTemperatureMin", i)

        # Wunderground's TenDayView uses daypartDay(i)[0] or [1] for primary condition & icon
        day_phrase = get_list_val(daypart_obj, "wxPhraseLong", day_idx)
        night_phrase = get_list_val(daypart_obj, "wxPhraseLong", night_idx)
        primary_condition = day_phrase or night_phrase or ""

        day_precip_chance = get_list_val(daypart_obj, "precipChance", day_idx)
        night_precip_chance = get_list_val(daypart_obj, "precipChance", night_idx)
        primary_precip_chance = day_precip_chance if day_precip_chance is not None else night_precip_chance

        row = {
            "station_id": meta["station_id"],
            "station_name": meta["station_name"],
            "latitude": meta["latitude"],
            "longitude": meta["longitude"],
            "elevation_m": meta["elevation_m"],
            "date": date_str,
            "valid_time_local": valid_local,
            "valid_time_utc": get_list_val(data, "validTimeUtc", i),
            "day_of_week": get_list_val(data, "dayOfWeek", i),
            "temp_high_c": temp_max if temp_max is not None else cal_temp_max,
            "temp_low_c": temp_min if temp_min is not None else cal_temp_min,
            "temperature_max_c": temp_max,
            "temperature_min_c": temp_min,
            "calendar_day_temp_max_c": cal_temp_max,
            "calendar_day_temp_min_c": cal_temp_min,
            "conditions": primary_condition,
            "precip_chance_pct": primary_precip_chance,
            "qpf_mm": get_list_val(data, "qpf", i),
            "qpf_rain_mm": get_list_val(data, "qpfRain", i),
            "qpf_snow_cm": get_list_val(data, "qpfSnow", i),
            "qpf_ice_mm": get_list_val(data, "qpfIce", i),
            "narrative": get_list_val(data, "narrative", i),
            "sunrise_time_local": get_list_val(data, "sunriseTimeLocal", i),
            "sunset_time_local": get_list_val(data, "sunsetTimeLocal", i),
            "moonrise_time_local": get_list_val(data, "moonriseTimeLocal", i),
            "moonset_time_local": get_list_val(data, "moonsetTimeLocal", i),
            "moon_phase": get_list_val(data, "moonPhase", i),
            "moon_phase_code": get_list_val(data, "moonPhaseCode", i),
            "moon_phase_day": get_list_val(data, "moonPhaseDay", i),
            # Daytime daypart details
            "day_part_name": get_list_val(daypart_obj, "daypartName", day_idx),
            "day_wx_phrase": day_phrase,
            "day_temp_c": get_list_val(daypart_obj, "temperature", day_idx),
            "day_heat_index_c": get_list_val(daypart_obj, "temperatureHeatIndex", day_idx),
            "day_wind_chill_c": get_list_val(daypart_obj, "temperatureWindChill", day_idx),
            "day_precip_chance_pct": day_precip_chance,
            "day_precip_type": get_list_val(daypart_obj, "precipType", day_idx),
            "day_qpf_mm": get_list_val(daypart_obj, "qpf", day_idx),
            "day_relative_humidity_pct": get_list_val(daypart_obj, "relativeHumidity", day_idx),
            "day_cloud_cover_pct": get_list_val(daypart_obj, "cloudCover", day_idx),
            "day_wind_speed_kmh": get_list_val(daypart_obj, "windSpeed", day_idx),
            "day_wind_dir_deg": get_list_val(daypart_obj, "windDirection", day_idx),
            "day_wind_dir_cardinal": get_list_val(daypart_obj, "windDirectionCardinal", day_idx),
            "day_wind_phrase": get_list_val(daypart_obj, "windPhrase", day_idx),
            "day_uv_index": get_list_val(daypart_obj, "uvIndex", day_idx),
            "day_uv_description": get_list_val(daypart_obj, "uvDescription", day_idx),
            "day_thunder_category": get_list_val(daypart_obj, "thunderCategory", day_idx),
            "day_narrative": get_list_val(daypart_obj, "narrative", day_idx),
            # Nighttime daypart details
            "night_part_name": get_list_val(daypart_obj, "daypartName", night_idx),
            "night_wx_phrase": night_phrase,
            "night_temp_c": get_list_val(daypart_obj, "temperature", night_idx),
            "night_heat_index_c": get_list_val(daypart_obj, "temperatureHeatIndex", night_idx),
            "night_wind_chill_c": get_list_val(daypart_obj, "temperatureWindChill", night_idx),
            "night_precip_chance_pct": night_precip_chance,
            "night_precip_type": get_list_val(daypart_obj, "precipType", night_idx),
            "night_qpf_mm": get_list_val(daypart_obj, "qpf", night_idx),
            "night_relative_humidity_pct": get_list_val(daypart_obj, "relativeHumidity", night_idx),
            "night_cloud_cover_pct": get_list_val(daypart_obj, "cloudCover", night_idx),
            "night_wind_speed_kmh": get_list_val(daypart_obj, "windSpeed", night_idx),
            "night_wind_dir_deg": get_list_val(daypart_obj, "windDirection", night_idx),
            "night_wind_dir_cardinal": get_list_val(daypart_obj, "windDirectionCardinal", night_idx),
            "night_wind_phrase": get_list_val(daypart_obj, "windPhrase", night_idx),
            "night_uv_index": get_list_val(daypart_obj, "uvIndex", night_idx),
            "night_uv_description": get_list_val(daypart_obj, "uvDescription", night_idx),
            "night_thunder_category": get_list_val(daypart_obj, "thunderCategory", night_idx),
            "night_narrative": get_list_val(daypart_obj, "narrative", night_idx),
        }
        daily_rows.append(row)

        # Build daypart rows (Day and Night)
        for dp_idx in (day_idx, night_idx):
            dp_name = get_list_val(daypart_obj, "daypartName", dp_idx)
            if dp_name is None:
                continue
            daypart_rows.append({
                "station_id": meta["station_id"],
                "station_name": meta["station_name"],
                "latitude": meta["latitude"],
                "longitude": meta["longitude"],
                "elevation_m": meta["elevation_m"],
                "date": date_str,
                "day_of_week": get_list_val(data, "dayOfWeek", i),
                "daypart_name": dp_name,
                "day_or_night": get_list_val(daypart_obj, "dayOrNight", dp_idx),
                "wx_phrase_long": get_list_val(daypart_obj, "wxPhraseLong", dp_idx),
                "wx_phrase_short": get_list_val(daypart_obj, "wxPhraseShort", dp_idx),
                "temperature_c": get_list_val(daypart_obj, "temperature", dp_idx),
                "temperature_heat_index_c": get_list_val(daypart_obj, "temperatureHeatIndex", dp_idx),
                "temperature_wind_chill_c": get_list_val(daypart_obj, "temperatureWindChill", dp_idx),
                "precip_chance_pct": get_list_val(daypart_obj, "precipChance", dp_idx),
                "precip_type": get_list_val(daypart_obj, "precipType", dp_idx),
                "qpf_mm": get_list_val(daypart_obj, "qpf", dp_idx),
                "qpf_rain_mm": get_list_val(daypart_obj, "qpfRain", dp_idx),
                "qpf_snow_cm": get_list_val(daypart_obj, "qpfSnow", dp_idx),
                "relative_humidity_pct": get_list_val(daypart_obj, "relativeHumidity", dp_idx),
                "cloud_cover_pct": get_list_val(daypart_obj, "cloudCover", dp_idx),
                "wind_speed_kmh": get_list_val(daypart_obj, "windSpeed", dp_idx),
                "wind_direction_deg": get_list_val(daypart_obj, "windDirection", dp_idx),
                "wind_direction_cardinal": get_list_val(daypart_obj, "windDirectionCardinal", dp_idx),
                "wind_phrase": get_list_val(daypart_obj, "windPhrase", dp_idx),
                "uv_index": get_list_val(daypart_obj, "uvIndex", dp_idx),
                "uv_description": get_list_val(daypart_obj, "uvDescription", dp_idx),
                "thunder_category": get_list_val(daypart_obj, "thunderCategory", dp_idx),
                "thunder_index": get_list_val(daypart_obj, "thunderIndex", dp_idx),
                "qualifier_phrase": get_list_val(daypart_obj, "qualifierPhrase", dp_idx),
                "narrative": get_list_val(daypart_obj, "narrative", dp_idx),
            })

    return daily_rows, daypart_rows


def retrieve_hourly_forecast(meta: Dict[str, str], period: str = "10day") -> List[Dict[str, Any]]:
    """
    Retrieve all hourly forecast data from the Weather.com v3 Hourly Forecast API
    used by Wunderground's hourly view.
    """
    params = urllib.parse.urlencode({
        "placeid": meta["place_id"],
        "units": meta["units"],
        "language": meta["language"],
        "format": "json",
        "apiKey": meta["api_key"],
    })
    url = f"{meta['api_url']}/v3/wx/forecast/hourly/{period}?{params}"
    logger.info("[%s] Fetching hourly forecast API (%s)...", meta["station_id"], period)
    data = fetch_json(url)

    valid_times = data.get("validTimeLocal", [])
    num_hours = len(valid_times)

    def get_list_val(obj: Dict[str, Any], key: str, idx: int) -> Any:
        arr = obj.get(key)
        if isinstance(arr, list) and 0 <= idx < len(arr):
            return arr[idx]
        return None

    hourly_rows: List[Dict[str, Any]] = []
    for i in range(num_hours):
        valid_local = get_list_val(data, "validTimeLocal", i) or ""
        date_str = valid_local[:10] if len(valid_local) >= 10 else ""
        time_24h = valid_local[11:19] if len(valid_local) >= 19 else ""
        time_12h = format_time_12h(valid_local)

        temp = get_list_val(data, "temperature", i)
        feels_like = get_list_val(data, "temperatureFeelsLike", i)
        dew_point = get_list_val(data, "temperatureDewPoint", i)
        precip_chance = get_list_val(data, "precipChance", i)
        qpf = get_list_val(data, "qpf", i)
        cloud_cover = get_list_val(data, "cloudCover", i)
        humidity = get_list_val(data, "relativeHumidity", i)
        wind_speed = get_list_val(data, "windSpeed", i)
        wind_cardinal = get_list_val(data, "windDirectionCardinal", i) or ""
        pressure = get_list_val(data, "pressureMeanSeaLevel", i)
        wx_phrase = get_list_val(data, "wxPhraseLong", i) or ""

        row = {
            "station_id": meta["station_id"],
            "station_name": meta["station_name"],
            "latitude": meta["latitude"],
            "longitude": meta["longitude"],
            "elevation_m": meta["elevation_m"],
            "date": date_str,
            "time_24h": time_24h,
            "Time": time_12h,
            "Conditions": wx_phrase,
            "Temp_C": temp,
            "Feels_Like_C": feels_like,
            "Precip_Chance_Pct": precip_chance,
            "Precip_Amount_mm": qpf,
            "Cloud_Cover_Pct": cloud_cover,
            "Dew_Point_C": dew_point,
            "Humidity_Pct": humidity,
            "Wind": f"{wind_speed} km/h {wind_cardinal}".strip() if wind_speed is not None else "",
            "Wind_Speed_kmh": wind_speed,
            "Wind_Gust_kmh": get_list_val(data, "windGust", i),
            "Wind_Direction_Deg": get_list_val(data, "windDirection", i),
            "Wind_Direction_Cardinal": wind_cardinal,
            "Pressure_hPa": pressure,
            "Visibility_km": get_list_val(data, "visibility", i),
            "UV_Index": get_list_val(data, "uvIndex", i),
            "UV_Description": get_list_val(data, "uvDescription", i),
            "Precip_Type": get_list_val(data, "precipType", i),
            "QPF_Rain_mm": get_list_val(data, "qpfRain", i),
            "QPF_Snow_cm": get_list_val(data, "qpfSnow", i),
            "QPF_Ice_mm": get_list_val(data, "qpfIce", i),
            "Heat_Index_C": get_list_val(data, "temperatureHeatIndex", i),
            "Wind_Chill_C": get_list_val(data, "temperatureWindChill", i),
            "Day_Of_Week": get_list_val(data, "dayOfWeek", i),
            "Day_Or_Night": get_list_val(data, "dayOrNight", i),
            "Wx_Phrase_Short": get_list_val(data, "wxPhraseShort", i),
            "Wx_Severity": get_list_val(data, "wxSeverity", i),
            "Icon_Code": get_list_val(data, "iconCode", i),
            "Valid_Time_Local": valid_local,
            "Valid_Time_Utc": get_list_val(data, "validTimeUtc", i),
        }
        hourly_rows.append(row)

    return hourly_rows


def write_csv(filepath: str, rows: List[Dict[str, Any]]) -> None:
    """Write a list of dictionary rows to a CSV file."""
    if not rows:
        logger.warning("No rows to write for %s", filepath)
        return
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Saved %d rows to %s", len(rows), filepath)


def process_station(
    station_id: str,
    forecast_dir: str,
    nowcast_dir: str,
    units: str = "m",
    period: str = "10day",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Fetch metadata, daily forecast, and hourly forecast for a single station and write CSVs."""
    st_upper = station_id.strip().upper()
    forecast_url = f"https://www.wunderground.com/forecast/id/banyumas/{st_upper}"
    logger.info("Fetching station metadata from %s ...", forecast_url)
    try:
        html = fetch_url_text(forecast_url)
        meta = extract_page_metadata(html, station_id=st_upper)
    except Exception as exc:
        logger.warning("[%s] Could not fetch forecast HTML directly (%s). Using fallback metadata.", st_upper, exc)
        meta = extract_page_metadata("", station_id=st_upper)

    meta["units"] = units
    station_slug = meta["station_id"].lower()
    logger.info(
        "Station resolved: %s (%s) | Elev: %sm | Coords: %s, %s | PlaceID: %s...",
        meta["station_id"],
        meta["station_name"],
        meta["elevation_m"],
        meta["latitude"],
        meta["longitude"],
        meta["place_id"][:16],
    )

    # 1. Retrieve & save Daily Forecast CSV -> Weather_Forecast
    os.makedirs(forecast_dir, exist_ok=True)
    daily_rows, daypart_rows = retrieve_daily_forecast(meta, day_period=period)
    daily_csv_path = os.path.join(forecast_dir, f"daily_forecast_{station_slug}.csv")
    daypart_csv_path = os.path.join(forecast_dir, f"daily_daypart_forecast_{station_slug}.csv")
    write_csv(daily_csv_path, daily_rows)
    write_csv(daypart_csv_path, daypart_rows)

    # 2. Retrieve & save Hourly Forecast CSV -> Weather_Nowcast
    os.makedirs(nowcast_dir, exist_ok=True)
    hourly_rows = retrieve_hourly_forecast(meta, period=period)
    hourly_csv_path = os.path.join(nowcast_dir, f"hourly_forecast_{station_slug}.csv")
    write_csv(hourly_csv_path, hourly_rows)

    return daily_rows, daypart_rows, hourly_rows


def main() -> int:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cis_root = os.path.dirname(script_dir)
    default_nowcast_dir = os.path.join(cis_root, "Output", "Weather_Nowcast")
    default_forecast_dir = os.path.join(cis_root, "Output", "Weather_Forecast")

    parser = argparse.ArgumentParser(
        description="Retrieve Daily (Weather_Forecast) and Hourly (Weather_Nowcast) Weather Forecast from Weather Underground in CSV format for IPEKAL5/6/7/8."
    )
    parser.add_argument(
        "--stations",
        nargs="+",
        default=DEFAULT_STATIONS,
        help=f"List of station IDs to retrieve (default: {' '.join(DEFAULT_STATIONS)})",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional single directory override for all CSV outputs (if set, overrides --nowcast-dir and --forecast-dir)",
    )
    parser.add_argument(
        "--nowcast-dir",
        default=default_nowcast_dir,
        help=f"Directory to save hourly forecast CSVs (default: {default_nowcast_dir})",
    )
    parser.add_argument(
        "--forecast-dir",
        default=default_forecast_dir,
        help=f"Directory to save daily & daypart forecast CSVs (default: {default_forecast_dir})",
    )
    parser.add_argument(
        "--units",
        choices=["m", "e", "h"],
        default="m",
        help="Units system: 'm' (Metric/Celsius, default), 'e' (Imperial/Fahrenheit), 'h' (Hybrid)",
    )
    parser.add_argument(
        "--period",
        choices=["10day", "15day"],
        default="10day",
        help="Forecast period to retrieve from API (default: 10day, which is Wunderground's standard 10-day forecast)",
    )
    args = parser.parse_args()

    nowcast_dir = args.output_dir if args.output_dir else args.nowcast_dir
    forecast_dir = args.output_dir if args.output_dir else args.forecast_dir
    os.makedirs(nowcast_dir, exist_ok=True)
    os.makedirs(forecast_dir, exist_ok=True)

    all_daily_rows: List[Dict[str, Any]] = []
    all_daypart_rows: List[Dict[str, Any]] = []
    all_hourly_rows: List[Dict[str, Any]] = []

    for st in args.stations:
        daily_rows, daypart_rows, hourly_rows = process_station(
            station_id=st,
            forecast_dir=forecast_dir,
            nowcast_dir=nowcast_dir,
            units=args.units,
            period=args.period,
        )
        all_daily_rows.extend(daily_rows)
        all_daypart_rows.extend(daypart_rows)
        all_hourly_rows.extend(hourly_rows)

    if len(args.stations) > 1:
        write_csv(os.path.join(forecast_dir, "daily_forecast_all_stations.csv"), all_daily_rows)
        write_csv(os.path.join(forecast_dir, "daily_daypart_forecast_all_stations.csv"), all_daypart_rows)
        write_csv(os.path.join(nowcast_dir, "hourly_forecast_all_stations.csv"), all_hourly_rows)

    logger.info(
        "All forecast data for %s exported to Weather_Nowcast (%s) and Weather_Forecast (%s).",
        ", ".join(args.stations),
        nowcast_dir,
        forecast_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
