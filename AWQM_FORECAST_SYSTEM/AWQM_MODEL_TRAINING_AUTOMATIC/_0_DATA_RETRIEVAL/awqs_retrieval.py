"""
Data retrieval module for AWS and AWQ monitoring stations from the ZCRA system.

This module handles session management, CSRF token extraction, standardizing raw CSV payloads,
downloading meteorological and water quality monitoring data from the web interface,
and cleaning up outdated observation files.
"""

import datetime
import json
import os
import time
import io
import pandas as pd
import numpy as np
from bs4 import BeautifulSoup
import requests

# Full parameter query strings mapping for ZCRA system
STATION_NAME_MAP = {
    "AWS1": "AWS ZCRA-1 - Kelurahan Krapyak, Pekalongan",
    "AWS2": "AWS ZCRA-2 - B. Desa Jeruksari, Pekalongan",
    "AWS3": "AWS ZCRA-3 - B. Desa Jolotigo, Pekalongan",
    "AWS4": "AWS ZCRA-4 - B. Desa Simego, Pekalongan",
    "AWQ1": "AWQ ZCRA-1 - Kualitas Air Jeruksari Utara, Pekalongan",
    "AWQ2": "AWQ ZCRA-2 - Kualitas Air Jeruksari Selatan, Pekalongan",
    "AWQ3": "AWQ ZCRA-3 - Kualitas Air Degayu, Pekalongan",
}

# Standard daily column schemas
AWS_COLUMNS = [
    "Time", "Curah Hujan (mm/hari)", "Suhu Udara (C)", "Kelembapan (%)", 
    "Radiasi Matahari (MJ/m2/day)", "Suhu Titik Embun (C)", "Tekanan Udara (hPa)", 
    "Kecepatan Angin (m/s)", "Arah Angin (degree)", "Suhu Udara Minimum (C)", 
    "Suhu Udara Maksimum (C)", "Kelembapan Minimum (%)", "Kelembapan Maksimum (%)", 
    "Kecepatan Angin Minimum (m/s)", "Kecepatan Angin Maksimum (m/s)"
]

AWQ_COLUMNS = [
    "Time", "Pasang Surut (cm)", "Suhu Air (C)", "pH", "DO (mg/L)", 
    "BOD1 (mg/L)", "BOD5 (mg/L)", "COD (mg/L)", "TDS (ppm)", "EC (µS/cm)", 
    "Salinitas (ppt)", "Turbidity (NTU)"
]

DAILY_COLUMN_RENAMES = {
    "Tanggal (WIB)": "Time",
    "Waktu (WIB)": "Time",
    "waktu": "Time",
    "timestamp": "Time",
    "datetime": "Time",
    "Intensitas Hujan (mm/jam)": "Curah Hujan (mm/hari)",
    "Curah Hujan (mm/jam)": "Curah Hujan (mm/hari)",
    "Suhu Udara (°C)": "Suhu Udara (C)",
    "Kelembapan Udara (%)": "Kelembapan (%)",
    "Kelembaban (%)": "Kelembapan (%)",
    "Radiasi Matahari (W/m²)": "Radiasi Matahari (MJ/m2/day)",
    "Radiasi Matahari (W/m2)": "Radiasi Matahari (MJ/m2/day)",
    "Suhu Titik Embun (°C)": "Suhu Titik Embun (C)",
    "Arah Angin (°)": "Arah Angin (degree)",
    "Suhu Udara Minimum (°C)": "Suhu Udara Minimum (C)",
    "Suhu Udara Maksimum (°C)": "Suhu Udara Maksimum (C)",
    "Kelembapan Udara Minimum (%)": "Kelembapan Minimum (%)",
    "Kelembapan Udara Maksimum (%)": "Kelembapan Maksimum (%)",
    "Kecepatan Angin (m/s)": "Kecepatan Angin (m/s)",
    "Kecapatan Angin (m/s)": "Kecepatan Angin (m/s)",
    "Kecepatan Angin Minimum (m/s)": "Kecepatan Angin Minimum (m/s)",
    "Kecapatan Angin Minimum (m/s)": "Kecepatan Angin Minimum (m/s)",
    "Kecepatan Angin Maksimum (m/s)": "Kecepatan Angin Maksimum (m/s)",
    "Kecapatan Angin Maksimum (m/s)": "Kecepatan Angin Maksimum (m/s)",
    "Suhu Air (°C)": "Suhu Air (C)",
}


def standardize_csv(content, awsq_name, start_date_str, end_date_str, max_cutoff=None):
    """
    Standardize downloaded CSV raw byte content to a uniform daily datetime index schema,
    cutting off timestamps past max_cutoff (default: today).

    Args:
        content (bytes): Raw CSV response content from HTTP POST.
        awsq_name (str): Identifier of the station (e.g., 'AWS1', 'AWQ1').
        start_date_str (str): Start date formatted as 'YYYY-MM-DD'.
        end_date_str (str): End date formatted as 'YYYY-MM-DD'.
        max_cutoff (datetime.date or datetime.datetime or str, optional): Maximum date cutoff.
            Defaults to current date.

    Returns:
        pd.DataFrame: Standardized DataFrame with contiguous daily entries up to max_cutoff.
    """
    target_cols = AWS_COLUMNS if awsq_name.startswith('AWS') else AWQ_COLUMNS

    if max_cutoff is None:
        max_cutoff = pd.to_datetime(datetime.date.today())
    elif isinstance(max_cutoff, (datetime.date, datetime.datetime)):
        max_cutoff = pd.to_datetime(max_cutoff).floor('D')
    elif isinstance(max_cutoff, str):
        max_cutoff = pd.to_datetime(max_cutoff).floor('D')
    
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception:
        df = pd.DataFrame(columns=target_cols)

    # Standardize column names
    df = df.rename(columns=DAILY_COLUMN_RENAMES)

    # Replace invalid placeholder values (-9999) with NaN
    df = df.replace([-9999, -9999.0, "-9999", "-9999.0"], np.nan)

    if "Time" not in df.columns:
        df["Time"] = pd.NaT

    df["Time"] = pd.to_datetime(df["Time"], errors='coerce').dt.floor('D')
    df = df.dropna(subset=["Time"])
    df = df[df["Time"] <= max_cutoff]
    df = df.set_index("Time")
    
    expected_index = pd.date_range(start=start_date_str, end=max_cutoff, freq='D')
    df = df[~df.index.duplicated(keep='last')]
    df = df.reindex(expected_index)
    
    df.index.name = "Time"
    df = df.reset_index()
    
    # Format Time as YYYY-MM-DD string
    df["Time"] = df["Time"].dt.strftime("%Y-%m-%d")

    # Add any missing target columns
    for col in target_cols:
        if col not in df.columns:
            df[col] = np.nan

    df = df.reindex(columns=target_cols)
    return df


def retrieve_data(url, email, awsq_list, awsq_name_list, folder_path=None, start_date=None, end_date=None):
    """
    Scrape CSRF tokens and download station observation data for specified AWS/AWQ parameters.

    Args:
        url (str): Target web URL for data retrieval / authentication.
        email (str): Registered user email for payload authentication.
        awsq_list (list of str): List of parameter query strings for target stations.
        awsq_name_list (list of str): List of short station names (e.g., ['AWS1', 'AWQ1']).
        folder_path (str, optional): Target folder directory to save CSV files.
        start_date (datetime.date or str, optional): Start date ('YYYY-MM-DD' or date object). Defaults to 3 months prior to end_date.
        end_date (datetime.date or str, optional): End date ('YYYY-MM-DD' or date object). Defaults to today.
    """
    if end_date is None:
        end_date = datetime.date.today()
    elif isinstance(end_date, str):
        end_date = datetime.datetime.strptime(end_date, "%Y-%m-%d").date()

    if start_date is None:
        start_date = end_date - datetime.timedelta(days=90)
    elif isinstance(start_date, str):
        start_date = datetime.datetime.strptime(start_date, "%Y-%m-%d").date()

    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if folder_path is None:
        folder_name = f"DATASET_{start_str}_{end_str}"
        raw_dir = os.path.join(script_dir, folder_name)
    elif os.path.isabs(folder_path):
        raw_dir = folder_path
    else:
        raw_dir = os.path.join(script_dir, folder_path)
        
    os.makedirs(raw_dir, exist_ok=True)
    
    max_cutoff = datetime.date.today()

    session = requests.Session()
    successful_downloads = 0

    for awsq, awsq_name in zip(awsq_list, awsq_name_list):
        data_path = os.path.join(raw_dir, f"{awsq_name}.csv")
        param_value = STATION_NAME_MAP.get(awsq, awsq)

        try:
            print(f"Fetching CSRF token from ZCRA server for {awsq_name} ({param_value})...")
            get_response = session.get(url, timeout=30)
            
            if get_response.status_code != 200:
                print(f"Failed to access page {url}. Status: {get_response.status_code}")
                continue

            soup = BeautifulSoup(get_response.text, 'html.parser')
            app_div = soup.find('div', id='app')
            
            csrf_token = None
            if app_div and 'data-page' in app_div.attrs:
                try:
                    data_page = json.loads(app_div['data-page'])
                    csrf_token = data_page.get('props', {}).get('csrf_token')
                except Exception:
                    pass

            if not csrf_token:
                meta_csrf = soup.find('meta', {'name': 'csrf-token'})
                if meta_csrf and 'content' in meta_csrf.attrs:
                    csrf_token = meta_csrf['content']

            if not csrf_token:
                print(f"Warning: Could not extract CSRF token from page HTML for {awsq_name}.")

            download_headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "application/json, text/plain, */*",
                "Referer": url,
                "Origin": "https://zcra.cwssibu.org",
            }
            if csrf_token:
                download_headers["X-CSRF-TOKEN"] = csrf_token

            payload = {
                "_token": csrf_token or "",
                "email": email,
                "job_category": "Student",
                "data_purpose": "Meteorological Services",
                "temporal_level": "Daily",
                "parameters": param_value,
                "format_file": "CSV",
                "start_date": start_str,
                "end_date": end_str,
            }

            print(f"Requesting data for {awsq_name} from {start_str} to {end_str}...")
            response = session.post(url, json=payload, headers=download_headers, timeout=30, allow_redirects=False)
            
            if response.status_code == 200:
                content_type = response.headers.get("Content-Type", "")
                if "application/json" not in content_type and "text/html" not in content_type:
                    filename = data_path
                    std_df = standardize_csv(response.content, awsq_name, start_str, end_str, max_cutoff=max_cutoff)
                    std_df.to_csv(filename, index=False)
                    print(f"Success! Data saved to {filename}")
                    successful_downloads += 1
                else:
                    print(f"Response did not contain file data for {awsq_name}. Preview:", response.text[:500])
            elif response.status_code == 422:
                print(f"[Notice] ZCRA Server 422 Unprocessable Entity for {awsq_name}:")
                try:
                    res_json = response.json()
                    msg = res_json.get("message", response.text)
                    print(f"  Message: {msg}")
                except Exception:
                    print(f"  Raw response: {response.text[:300]}")
            else:
                print(f"Unexpected response status for {awsq_name}: {response.status_code}")

        except requests.exceptions.RequestException as e:
            print(f"An error occurred for {awsq_name}: {e}")

    # If no files were successfully downloaded, clean up empty output directory
    if successful_downloads == 0:
        if os.path.exists(raw_dir) and len(os.listdir(raw_dir)) == 0:
            os.rmdir(raw_dir)
            print(f"\n[CLEANUP] Removed empty directory: {raw_dir}")
        print("\n" + "!" * 75)
        print(" [IMPORTANT NOTICE] NO DATA WAS DOWNLOADED FROM THE ZCRA SERVER")
        print(" Reason: The email address configured in .env is not registered on ZCRA.")
        print(f" Current Email: {email}")
        print(" Action Needed: Open your .env file and set DEFAULT_EMAIL to your registered email:")
        print("                DEFAULT_EMAIL=your_registered_email@domain.com")
        print("!" * 75 + "\n")
        raise RuntimeError("Data retrieval failed: Email address is not registered in the ZCRA system.")


def cleanup_old_files(folder_path, hours_old=6):
    """
    Delete files within a directory older than a specified threshold in hours.
    """
    if not os.path.exists(folder_path):
        return
        
    print(f"\n--- Membersihkan file yang lebih dari {hours_old} jam di {folder_path} ---")
    current_time = time.time()
    deleted_count = 0
    
    for filename in os.listdir(folder_path):
        if filename.endswith(".csv"):
            filepath = os.path.join(folder_path, filename)
            file_mtime = os.path.getmtime(filepath)
            
            if (current_time - file_mtime) > (hours_old * 3600):
                try:
                    os.remove(filepath)
                    print(f"Dihapus (Lebih dari {hours_old} jam): {filename}")
                    deleted_count += 1
                except Exception as e:
                    print(f"Gagal menghapus {filename}: {e}")
                    
    if deleted_count == 0:
        print("Tidak ada file lama yang dihapus.")
