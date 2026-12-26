#!/usr/bin/env python3
"""
Module: retrieve_realtime_zcra.py
---------------------------------
Sistem Akuisisi Data Observasi Real-Time ZCRA (AWS1-AWS4 & AWQ1-AWQ3)
dengan Resolusi Waktu Asli Sensor (Per 5 Menit / "5 Minutes").

Fitur Utama:
1. Mengunduh data observasi langsung dari portal ZCRA (https://zcra.cwssibu.org/data)
   menggunakan resolusi waktu asli sensor (`temporal_level = "5 Minutes"`).
2. Selalu mengambil jendela waktu 24 jam terakhir (Rolling 24-Hour Window = 288 baris @ 5 menit).
3. Menyimpan dan MENIMPA (overwrite) file yang sama secara terpusat di CIS_Pekalongan/Output/:
   - Output/Weather_RealTime/: AWS1.csv, AWS2.csv, AWS3.csv, AWS4.csv, realtime_status.json
   - Output/WaterQuality_RealTime/: AWQ1.csv, AWQ2.csv, AWQ3.csv, realtime_status.json
4. Mendukung eksekusi sekali jalan (cocok untuk Cron tiap 5 menit) maupun mode
   daemon berkelanjutan (`--daemon --interval 300`).
"""

import os
import io
import sys
import time
import json
import argparse
import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_DIR = Path(__file__).resolve().parent
CIS_ROOT = BASE_DIR.parent
WEATHER_REALTIME_DIR = CIS_ROOT / "Output" / "Weather_RealTime"
WATERQUALITY_REALTIME_DIR = CIS_ROOT / "Output" / "WaterQuality_RealTime"
WEATHER_REALTIME_DIR.mkdir(parents=True, exist_ok=True)
WATERQUALITY_REALTIME_DIR.mkdir(parents=True, exist_ok=True)

STATION_NAME_MAP = {
    "AWS1": "AWS ZCRA-1 - Kelurahan Krapyak, Pekalongan",
    "AWS2": "AWS ZCRA-2 - B. Desa Jeruksari, Pekalongan",
    "AWS3": "AWS ZCRA-3 - B. Desa Jolotigo, Pekalongan",
    "AWS4": "AWS ZCRA-4 - B. Desa Simego, Pekalongan",
    "AWQ1": "AWQ ZCRA-1 - Kualitas Air Jeruksari Utara, Pekalongan",
    "AWQ2": "AWQ ZCRA-2 - Kualitas Air Jeruksari Selatan, Pekalongan",
    "AWQ3": "AWQ ZCRA-3 - Kualitas Air Degayu, Pekalongan",
}

AWS_COLUMNS = [
    "Waktu (WIB)",
    "Intensitas Hujan (mm/jam)",
    "Suhu Udara (°C)",
    "Suhu Titik Embun (°C)",
    "Kelembapan Udara (%)",
    "Radiasi Matahari (W/m²)",
    "Lama Penyinaran (Jam)",
    "Kecepatan Angin (m/s)",
    "Arah Angin (°)",
    "Tekanan Udara (hPa)",
    "Suhu Udara Minimum (°C)",
    "Suhu Udara Maksimum (°C)",
    "Kelembapan Udara Minimum (%)",
    "Kelembapan Udara Maksimum (%)",
    "Kecepatan Angin Minimum (m/s)",
    "Kecepatan Angin Maksimum (m/s)",
]

AWQ_COLUMNS = [
    "Waktu (WIB)",
    "Pasang Surut (cm)",
    "Suhu Air (°C)",
    "pH",
    "DO (mg/L)",
    "BOD1 (mg/L)",
    "BOD5 (mg/L)",
    "COD (mg/L)",
    "TDS (ppm)",
    "EC (µS/cm)",
    "Salinitas (ppt)",
    "Turbidity (NTU)",
]


def load_env_config() -> Dict[str, str]:
    """Memuat konfigurasi dari file .env di folder OBS_REALTIME atau root CIS_Pekalongan."""
    cfg = {
        "ZCRA_URL": os.getenv("ZCRA_URL", "https://zcra.cwssibu.org/data"),
        "ZCRA_EMAIL": os.getenv("ZCRA_EMAIL", ""),
        "TEMPORAL_LEVEL": os.getenv("TEMPORAL_LEVEL", "5 Minutes"),
        "WINDOW_HOURS": os.getenv("WINDOW_HOURS", "24"),
    }
    for env_path in (CIS_ROOT / ".env", BASE_DIR / ".env"):
        if env_path.exists():
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k and v:
                        cfg[k] = v
    if not cfg.get("ZCRA_EMAIL"):
        raise ValueError(
            "ZCRA_EMAIL belum dikonfigurasi. Atur ZCRA_EMAIL di OBS_REALTIME/.env atau CIS_Pekalongan/.env."
        )
    return cfg


def extract_csrf_and_station_meta(session: requests.Session, url: str) -> Tuple[Optional[str], Dict[str, Dict[str, Any]]]:
    """
    Mengambil CSRF token dan metadata `station_options` (termasuk `date_max` tiap stasiun)
    dari atribut `data-page` Inertia di halaman ZCRA.
    """
    resp = session.get(url, timeout=30)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    app_div = soup.find("div", id="app")

    csrf_token = None
    station_meta: Dict[str, Dict[str, Any]] = {}

    if app_div and "data-page" in app_div.attrs:
        try:
            data_page = json.loads(app_div["data-page"])
            props = data_page.get("props", {})
            csrf_token = props.get("csrf_token")
            for item in props.get("station_options", []):
                val_name = item.get("value")
                if val_name:
                    station_meta[val_name] = item
        except Exception:
            pass

    if not csrf_token:
        meta_csrf = soup.find("meta", {"name": "csrf-token"})
        if meta_csrf and "content" in meta_csrf.attrs:
            csrf_token = meta_csrf["content"]

    return csrf_token, station_meta


def standardize_5min_24h_csv(
    raw_bytes: bytes,
    station_code: str,
    window_hours: int = 24,
    reference_end_dt: Optional[datetime.datetime] = None,
) -> pd.DataFrame:
    """
    Memproses byte CSV hasil unduhan ZCRA (resolusi 5 menit) dan memotongnya
    tepat pada jendela 24 jam terakhir hingga waktu berjalan (atau timestamp terakhir yang tersedia).
    """
    target_cols = AWS_COLUMNS if station_code.startswith("AWS") else AWQ_COLUMNS

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception:
        return pd.DataFrame(columns=target_cols)

    # Normalisasi nama kolom waktu
    if "Waktu (WIB)" not in df.columns:
        for cand in ["Time", "Waktu", "Timestamp", "Date", "datetime"]:
            if cand in df.columns:
                df = df.rename(columns={cand: "Waktu (WIB)"})
                break

    if "Waktu (WIB)" not in df.columns or df.empty:
        return pd.DataFrame(columns=target_cols)

    df["Waktu (WIB)"] = pd.to_datetime(df["Waktu (WIB)"], errors="coerce")
    df = df.dropna(subset=["Waktu (WIB)"]).sort_values("Waktu (WIB)")
    df = df[~df["Waktu (WIB)"].duplicated(keep="last")]

    now_floor = reference_end_dt or datetime.datetime.now()
    # Bulatkan ke kelipatan 5 menit terdekat ke bawah
    now_floor = now_floor.replace(
        minute=(now_floor.minute // 5) * 5, second=0, microsecond=0
    )

    # Filter baris masa depan yang melebihi waktu sekarang
    df_valid_time = df[df["Waktu (WIB)"] <= now_floor]
    if not df_valid_time.empty:
        df = df_valid_time

    # Cek timestamp terakhir yang benar-benar memiliki pembacaan sensor (bukan NaN semua)
    value_cols = [c for c in df.columns if c != "Waktu (WIB)"]
    non_empty_rows = df.dropna(subset=value_cols, how="all") if value_cols else df

    if not non_empty_rows.empty:
        end_cutoff = non_empty_rows["Waktu (WIB)"].max()
    elif not df.empty:
        end_cutoff = min(df["Waktu (WIB)"].max(), pd.Timestamp(now_floor))
    else:
        end_cutoff = pd.Timestamp(now_floor)

    start_cutoff = end_cutoff - pd.Timedelta(hours=window_hours)

    # Ambil tepat jendela 24 jam terakhir (Misal: 288 titik untuk interval 5 menit)
    df_24h = df[(df["Waktu (WIB)"] > start_cutoff) & (df["Waktu (WIB)"] <= end_cutoff)].copy()

    # Deteksi interval asli data (5 menit atau 10 menit)
    if len(df_24h) >= 2:
        diffs = df_24h["Waktu (WIB)"].diff().dropna().dt.total_seconds() / 60.0
        median_step = int(round(diffs.median())) if not diffs.empty else 5
        freq_str = "10min" if median_step == 10 else "5min"
    else:
        freq_str = "5min"

    expected_idx = pd.date_range(
        start=start_cutoff + pd.Timedelta(minutes=5 if freq_str == "5min" else 10),
        end=end_cutoff,
        freq=freq_str,
    )
    df_24h = df_24h.set_index("Waktu (WIB)").reindex(expected_idx)
    df_24h.index.name = "Waktu (WIB)"
    df_24h = df_24h.reset_index()
    df_24h["Waktu (WIB)"] = df_24h["Waktu (WIB)"].dt.strftime("%Y-%m-%d %H:%M:%S")

    # Pertahankan tepat kolom asli dari ZCRA pada resolusi 5 menit dengan Waktu (WIB) di kolom pertama
    native_cols = ["Waktu (WIB)"] + [c for c in df.columns if c != "Waktu (WIB)" and c in df_24h.columns]
    return df_24h[native_cols]


def retrieve_24h_realtime_all_stations(
    stations: Optional[list] = None,
    window_hours: int = 24,
    temporal_level: str = "5 Minutes",
) -> Dict[str, Any]:
    """
    Mengunduh data 24 jam terakhir dengan resolusi asli (5 menit) untuk seluruh stasiun
    dan menimpa file AWS1..AWS4.csv serta AWQ1..AWQ3.csv di folder OBS_REALTIME.
    """
    cfg = load_env_config()
    url = cfg["ZCRA_URL"]
    email = cfg["ZCRA_EMAIL"]
    temporal_level = temporal_level or cfg.get("TEMPORAL_LEVEL", "5 Minutes")
    window_hours = int(window_hours or cfg.get("WINDOW_HOURS", 24))

    target_stations = stations or list(STATION_NAME_MAP.keys())
    session = requests.Session()

    print("=" * 80)
    print("📡 OBS_REALTIME - ZCRA NATIVE HIGH-RESOLUTION (5-MIN) 24H RETRIEVAL")
    print(f"[*] Waktu Eksekusi : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} WIB")
    print(f"[*] Sumber Portal  : {url}")
    print(f"[*] Resolusi Data  : {temporal_level} (Asli Sensor)")
    print(f"[*] Jendela Waktu  : {window_hours} Jam Terakhir (Overwrite File Stasiun)")
    print("=" * 80)

    csrf_token, station_meta = extract_csrf_and_station_meta(session, url)
    if not csrf_token:
        raise RuntimeError("Gagal mengambil CSRF token dari portal ZCRA.")

    now_dt = datetime.datetime.now()
    today_date = now_dt.date()

    status_manifest: Dict[str, Any] = {
        "last_ retrieved_at": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "temporal_resolution": temporal_level,
        "rolling_window_hours": window_hours,
        "stations": {},
    }

    for stn_code in target_stations:
        param_value = STATION_NAME_MAP.get(stn_code, stn_code)
        meta = station_meta.get(param_value, {})
        date_max_str = meta.get("date_max")

        # Tentukan end_date dan start_date (2 hari terakhir agar mencakup penuh 24 jam lintas tengah malam)
        if date_max_str:
            try:
                stn_max_date = datetime.datetime.strptime(date_max_str, "%Y-%m-%d").date()
                end_date = min(today_date, stn_max_date)
            except Exception:
                end_date = today_date
        else:
            end_date = today_date

        start_date = end_date - datetime.timedelta(days=2)
        start_str = start_date.strftime("%Y-%m-%d")
        end_str = end_date.strftime("%Y-%m-%d")

        download_headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "application/json, text/plain, */*",
            "Referer": url,
            "Origin": "https://zcra.cwssibu.org",
            "X-CSRF-TOKEN": csrf_token,
        }

        payload = {
            "_token": csrf_token,
            "email": email,
            "job_category": "Student",
            "data_purpose": "Meteorological Services",
            "temporal_level": temporal_level,
            "parameters": param_value,
            "format_file": "CSV",
            "start_date": start_str,
            "end_date": end_str,
        }

        target_dir = WEATHER_REALTIME_DIR if stn_code.startswith("AWS") else WATERQUALITY_REALTIME_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        out_csv_path = target_dir / f"{stn_code}.csv"
        temp_csv_path = target_dir / f".{stn_code}.csv.tmp"

        try:
            print(f"  -> Mengunduh [{stn_code}] ({param_value}) | {temporal_level} | {start_str} s.d. {end_str}...")
            resp = session.post(
                url,
                json=payload,
                headers=download_headers,
                timeout=45,
                allow_redirects=False,
            )

            if resp.status_code == 200 and "text/html" not in resp.headers.get("Content-Type", ""):
                ref_dt = now_dt if end_date == today_date else datetime.datetime.combine(end_date, datetime.time(23, 55))
                df_24h = standardize_5min_24h_csv(
                    resp.content,
                    station_code=stn_code,
                    window_hours=window_hours,
                    reference_end_dt=ref_dt,
                )

                # Atomic write + overwrite file stasiun yang sama
                df_24h.to_csv(temp_csv_path, index=False)
                os.replace(temp_csv_path, out_csv_path)

                val_cols = [c for c in df_24h.columns if c != "Waktu (WIB)"]
                valid_rows = int(df_24h.dropna(subset=val_cols, how="all").shape[0])
                first_ts = str(df_24h["Waktu (WIB)"].iloc[0]) if not df_24h.empty else None
                last_ts = str(df_24h["Waktu (WIB)"].iloc[-1]) if not df_24h.empty else None

                print(
                    f"     [✓] Tersimpan (Overwrite): {out_csv_path.name} "
                    f"({len(df_24h)} baris @ 5-menit | {valid_rows} baris aktif | {first_ts} -> {last_ts})"
                )

                status_manifest["stations"][stn_code] = {
                    "station_name": param_value,
                    "file": out_csv_path.name,
                    "status": "OK",
                    "total_rows_24h": int(len(df_24h)),
                    "active_sensor_rows": valid_rows,
                    "window_start_wib": first_ts,
                    "window_end_wib": last_ts,
                }
            else:
                print(f"     [!] Gagal mengunduh {stn_code}: HTTP {resp.status_code}")
                status_manifest["stations"][stn_code] = {
                    "station_name": param_value,
                    "file": out_csv_path.name,
                    "status": f"HTTP_{resp.status_code}",
                }

        except Exception as e:
            if temp_csv_path.exists():
                try:
                    temp_csv_path.unlink()
                except Exception:
                    pass
            print(f"     [!] Error pada {stn_code}: {e}")
            status_manifest["stations"][stn_code] = {
                "station_name": param_value,
                "file": out_csv_path.name,
                "status": f"ERROR: {e}",
            }

    weather_manifest = {
        **{k: v for k, v in status_manifest.items() if k != "stations"},
        "domain": "Weather_RealTime",
        "stations": {k: v for k, v in status_manifest["stations"].items() if k.startswith("AWS")},
    }
    wq_manifest = {
        **{k: v for k, v in status_manifest.items() if k != "stations"},
        "domain": "WaterQuality_RealTime",
        "stations": {k: v for k, v in status_manifest["stations"].items() if k.startswith("AWQ")},
    }
    with open(WEATHER_REALTIME_DIR / "realtime_status.json", "w", encoding="utf-8") as jf:
        json.dump(weather_manifest, jf, indent=2, ensure_ascii=False)
    with open(WATERQUALITY_REALTIME_DIR / "realtime_status.json", "w", encoding="utf-8") as jf:
        json.dump(wq_manifest, jf, indent=2, ensure_ascii=False)

    print("=" * 80)
    print(f"[✓] Selesai! Observasi cuaca real-time diperbarui di      : {WEATHER_REALTIME_DIR}")
    print(f"[✓] Selesai! Observasi kualitas air real-time diperbarui di: {WATERQUALITY_REALTIME_DIR}")
    print("=" * 80)
    return status_manifest


def main():
    parser = argparse.ArgumentParser(
        description="OBS_REALTIME: Penarik Data Observasi ZCRA Resolusi Asli (5 Menit) 24 Jam Terakhir"
    )
    parser.add_argument(
        "--stations",
        nargs="+",
        default=None,
        help="Daftar stasiun spesifik (default: AWS1 AWS2 AWS3 AWS4 AWQ1 AWQ2 AWQ3)",
    )
    parser.add_argument(
        "--hours",
        type=int,
        default=24,
        help="Jendela waktu jam terakhir yang disimpan (default: 24 jam)",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Jalankan terus-menerus di latar belakang (loop otomatis setiap --interval detik)",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=300,
        help="Interval penarikan otomatis dalam detik saat mode --daemon aktif (default: 300 detik = 5 menit)",
    )

    args = parser.parse_args()

    if args.daemon:
        print(f"[*] Memulai mode DAEMON OBS_REALTIME (Update otomatis setiap {args.interval} detik)...")
        while True:
            try:
                retrieve_24h_realtime_all_stations(stations=args.stations, window_hours=args.hours)
            except Exception as e:
                print(f"[!] Error pada siklus daemon: {e}")
            time.sleep(max(30, args.interval))
    else:
        retrieve_24h_realtime_all_stations(stations=args.stations, window_hours=args.hours)


if __name__ == "__main__":
    main()
