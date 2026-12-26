import os
import sys
import re
import csv
import json
import ssl
import urllib.request
import urllib.parse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

# Load environment variables from local, S2S_System, or root CIS_Pekalongan .env
try:
    from ...env_loader import load_dotenv
    load_dotenv()
except Exception:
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


def _load_wu_api_keys() -> List[str]:
    keys: List[str] = []
    primary = os.getenv("WUNDERGROUND_API_KEY", "").strip()
    if primary:
        keys.append(primary)
    for item in os.getenv("WUNDERGROUND_API_KEYS", "").split(","):
        k = item.strip()
        if k and k not in keys:
            keys.append(k)
    return keys


# API Configuration (100% dynamically loaded from .env)
API_KEYS = _load_wu_api_keys()
DEFAULT_API_KEY = API_KEYS[0] if API_KEYS else ""
CURRENT_ACTIVE_KEY = DEFAULT_API_KEY
BASE_URL = os.getenv("WUNDERGROUND_BASE_URL", "https://api.weather.com")


# Setup SSL context (bypassing strict verify for raw HTTP clients if needed)
ssl_ctx = ssl.create_default_context()
ssl_ctx.check_hostname = False
ssl_ctx.verify_mode = ssl.CERT_NONE

def parse_wundermap_url(url: str) -> Dict[str, Any]:
    """
    Parses a Wundermap URL and extracts parameters like lat, lon, zoom, etc.
    """
    parsed = urllib.parse.urlparse(url)
    params = urllib.parse.parse_qs(parsed.query)
    
    lat = float(params.get("lat", [-6.92])[0])
    lon = float(params.get("lon", [107.61])[0])
    zoom = int(params.get("zoom", [8])[0])
    
    return {
        "lat": lat,
        "lon": lon,
        "zoom": zoom,
        "raw_params": params
    }

def fetch_nearby_stations(lat: float, lon: float, product: str = "pws", api_key: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Fetches nearby weather stations from Weather Underground API with automatic key rotation on 401.
    product can be 'pws' (Personal Weather Stations) or 'observation' (AWS/Synoptic/METAR).
    """
    global CURRENT_ACTIVE_KEY
    keys_to_try = [api_key] if api_key else [CURRENT_ACTIVE_KEY] + [k for k in API_KEYS if k != CURRENT_ACTIVE_KEY]

    for key in keys_to_try:
        url = f"{BASE_URL}/v3/location/near?geocode={lat},{lon}&product={product}&format=json&apiKey={key}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
        
        try:
            with urllib.request.urlopen(req, context=ssl_ctx, timeout=8) as response:
                data = json.loads(response.read().decode("utf-8"))
                loc = data.get("location", {})
                
                stations = []
                station_ids = loc.get("stationId", [])
                station_names = loc.get("stationName", [])
                lats = loc.get("latitude", [])
                lons = loc.get("longitude", [])
                distances = loc.get("distanceKm", [])
                obs_types = loc.get("obsType", [product.upper()] * len(station_ids)) if product == "observation" else ["PWS"] * len(station_ids)
                
                for i in range(len(station_ids)):
                    stations.append({
                        "station_id": station_ids[i],
                        "station_name": station_names[i] if i < len(station_names) else "",
                        "type": obs_types[i] if i < len(obs_types) else product.upper(),
                        "latitude": lats[i] if i < len(lats) else None,
                        "longitude": lons[i] if i < len(lons) else None,
                        "distance_km": distances[i] if i < len(distances) else None,
                        "product": product
                    })
                CURRENT_ACTIVE_KEY = key
                return stations
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                # Rotate key on Unauthorized
                continue
            print(f"[ERROR] Failed to fetch {product} stations for geocode ({lat},{lon}): {e}")
            return []
        except Exception as e:
            print(f"[ERROR] Failed to fetch {product} stations for geocode ({lat},{lon}): {e}")
            return []

    print(f"[ERROR] Failed to fetch {product} stations for geocode ({lat},{lon}): All API keys unauthorized.")
    return []

def get_pws_active_status_and_obs(station_id: str, api_key: Optional[str] = None) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """
    Checks if a PWS station is ACTIVE by calling the current observations API with key rotation.
    HTTP 200 -> Active with live data
    HTTP 204 -> Inactive / Offline
    """
    global CURRENT_ACTIVE_KEY
    keys_to_try = [api_key] if api_key else [CURRENT_ACTIVE_KEY] + [k for k in API_KEYS if k != CURRENT_ACTIVE_KEY]

    for key in keys_to_try:
        url = f"{BASE_URL}/v2/pws/observations/current?apiKey={key}&stationId={station_id}&format=json&units=m"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
        
        try:
            with urllib.request.urlopen(req, context=ssl_ctx, timeout=8) as resp:
                if resp.status == 200:
                    body = resp.read().decode("utf-8")
                    if not body:
                        return False, None
                    data = json.loads(body)
                    obs_list = data.get("observations", [])
                    if obs_list:
                        CURRENT_ACTIVE_KEY = key
                        return True, obs_list[0]
                return False, None
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                continue
            if e.code == 204:
                return False, None
            return False, None
        except Exception:
            return False, None

    return False, None

from typing import List, Dict, Any, Optional, Tuple, Union

def inspect_and_export_stations(urls: Union[str, List[str]], output_csv: str = "active_weather_stations.csv", min_zoom: int = 0, max_zoom: int = 20):
    """
    Main function to parse Wundermap URL(s), loop zoom from min_zoom (0) to max_zoom (20),
    detect active AWS & PWS stations across all URLs and zoom levels, and export to 1 single CSV file.
    """
    if isinstance(urls, str):
        urls = [urls]
        
    urls = [u.strip() for u in urls if u.strip()]
    print(f"[+] Starting Wundermap inspection loop for {len(urls)} URL(s) across Zoom levels {min_zoom} to {max_zoom}")
    
    unique_stations: Dict[str, Dict[str, Any]] = {}
    pws_cache: Dict[str, Tuple[bool, Optional[Dict[str, Any]]]] = {}
    
    for url_idx, url in enumerate(urls, start=1):
        info = parse_wundermap_url(url)
        lat, lon = info["lat"], info["lon"]
        print(f"\n=======================================================")
        print(f"[+] [URL {url_idx}/{len(urls)}] Location Lat: {lat}, Lon: {lon}")
        print(f"=======================================================")
        
        for zoom in range(min_zoom, max_zoom + 1):
            print(f"\n--- [URL {url_idx}/{len(urls)}] [Zoom Level {zoom}/{max_zoom}] (Lat: {lat}, Lon: {lon}) ---")
            pws_stations = fetch_nearby_stations(lat, lon, product="pws")
            aws_stations = fetch_nearby_stations(lat, lon, product="observation")
            
            print(f"  [+] Found {len(pws_stations)} PWS and {len(aws_stations)} AWS/Synoptic stations at zoom {zoom}.")
            
            # Process PWS Stations
            for stn in pws_stations:
                stn_id = stn["station_id"]
                if stn_id not in pws_cache:
                    pws_cache[stn_id] = get_pws_active_status_and_obs(stn_id)
                
                is_active, obs = pws_cache[stn_id]
                
                if stn_id not in unique_stations:
                    stn["is_active"] = "Active" if is_active else "Inactive"
                    stn["zoom_levels"] = [zoom]
                    if obs:
                        metric = obs.get("metric", {})
                        stn["neighborhood"] = obs.get("neighborhood", stn["station_name"])
                        stn["last_update"] = obs.get("obsTimeLocal", "")
                        stn["temp_c"] = metric.get("temp")
                        stn["humidity"] = obs.get("humidity")
                        stn["pressure_hpa"] = metric.get("pressure")
                        stn["wind_speed_kmh"] = metric.get("windSpeed")
                        stn["solar_radiation"] = obs.get("solarRadiation")
                        stn["uv_index"] = obs.get("uv")
                        stn["qc_status"] = obs.get("qcStatus")
                    else:
                        stn["neighborhood"] = stn["station_name"]
                        stn["last_update"] = "N/A"
                        stn["temp_c"] = "N/A"
                        stn["humidity"] = "N/A"
                        stn["pressure_hpa"] = "N/A"
                        stn["wind_speed_kmh"] = "N/A"
                        stn["solar_radiation"] = "N/A"
                        stn["uv_index"] = "N/A"
                        stn["qc_status"] = "N/A"
                    unique_stations[stn_id] = stn
                    print(f"    - Added PWS {stn_id} ({stn['neighborhood']}): {stn['is_active']}")
                else:
                    if zoom not in unique_stations[stn_id]["zoom_levels"]:
                        unique_stations[stn_id]["zoom_levels"].append(zoom)
                    print(f"    - Existing PWS {stn_id} updated/seen at zoom {zoom}")
                    
            # Process Official AWS/Synoptic/METAR Stations
            for stn in aws_stations:
                stn_id = stn["station_id"]
                if stn_id not in unique_stations:
                    stn["is_active"] = "Active"
                    stn["neighborhood"] = stn["station_name"]
                    stn["last_update"] = "Live"
                    stn["temp_c"] = "N/A"
                    stn["humidity"] = "N/A"
                    stn["pressure_hpa"] = "N/A"
                    stn["wind_speed_kmh"] = "N/A"
                    stn["solar_radiation"] = "N/A"
                    stn["uv_index"] = "N/A"
                    stn["qc_status"] = "1"
                    stn["zoom_levels"] = [zoom]
                    unique_stations[stn_id] = stn
                    print(f"    - Added AWS {stn_id} ({stn['station_name']}): Active [{stn['type']}]")
                else:
                    if zoom not in unique_stations[stn_id]["zoom_levels"]:
                        unique_stations[stn_id]["zoom_levels"].append(zoom)
                    print(f"    - Existing AWS {stn_id} updated/seen at zoom {zoom}")

    # Export all aggregated unique results to 1 CSV file (filtered by longitude range 107.70 - 111.22)
    filtered_results = []
    for r in list(unique_stations.values()):
        stn_lon = r.get("longitude")
        if stn_lon is not None:
            try:
                lon_val = float(stn_lon)
                if 107.70 <= lon_val <= 111.22:
                    filtered_results.append(r)
            except (ValueError, TypeError):
                pass

    all_results = filtered_results
    
    csv_fields = [
        "station_id", "station_name", "neighborhood", "type", "is_active",
        "latitude", "longitude", "distance_km", "temp_c", "humidity",
        "pressure_hpa", "wind_speed_kmh", "solar_radiation", "uv_index", "zoom", "last_update"
    ]
    
    output_csv = os.path.abspath(output_csv)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    if not all_results and os.path.exists(output_csv) and os.path.getsize(output_csv) > 500:
        print(f"\n[!] Warning: Live scan found 0 stations. Preserving existing '{output_csv}' to prevent data wipe.")
        return []

    with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in all_results:
            zoom_list = sorted(r.get("zoom_levels", [0]))
            zoom_str = f"{min(zoom_list)}-{max(zoom_list)}" if len(zoom_list) > 1 else str(zoom_list[0])
            row = {k: r.get(k, "") for k in csv_fields}
            row["zoom"] = zoom_str
            writer.writerow(row)
            
    print(f"\n[✓] Finished processing {len(urls)} URL(s) across zoom levels {min_zoom} to {max_zoom}.")
    print(f"[✓] Successfully exported {len(all_results)} total unique stations (filtered for longitude 107.70 to 111.22) to single CSV file: '{output_csv}'")

    # Automatically trigger / sync orchestrator queue
    try:
        try:
            from .._AWS_RETRIEVAL.batch_aws_orchestrator import AWSBatchOrchestrator
        except (ImportError, ValueError):
            retrieval_dir = Path(output_csv).resolve().parent.parent / "_AWS_RETRIEVAL"
            if str(retrieval_dir) not in sys.path:
                sys.path.append(str(retrieval_dir))
            from batch_aws_orchestrator import AWSBatchOrchestrator

        orchestrator = AWSBatchOrchestrator(stations_csv=output_csv)
        queued = orchestrator.sync_stations_queue()
        print(f"[✓] Automatically synchronized AWS batch orchestrator queue ({len(queued)} active stations ready).")
    except Exception as e:
        print(f"[INFO] Batch orchestrator sync skipped: {e}")

    return all_results



if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    link_file = os.path.join(script_dir, "link.txt")
    output_csv_path = os.path.join(script_dir, "active_weather_stations.csv")
    
    urls = []
    try:
        with open(link_file, "r") as f:
            urls = [line.strip() for line in f if line.strip()]
    except Exception:
        urls = ["https://www.wunderground.com/wundermap/?renderer=2&Units=english&zoom=8&lat=-7.05&lon=109.68&wxstn=1"]

    if not urls:
        urls = ["https://www.wunderground.com/wundermap/?renderer=2&Units=english&zoom=8&lat=-7.05&lon=109.68&wxstn=1"]

    print(f"[+] Loaded {len(urls)} Wundermap URL(s) from {link_file}")
    inspect_and_export_stations(urls, output_csv=output_csv_path, min_zoom=0, max_zoom=20)

