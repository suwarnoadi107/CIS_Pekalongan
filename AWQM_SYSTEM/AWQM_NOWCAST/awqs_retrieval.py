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
from bs4 import BeautifulSoup
import requests

AWS_COLUMNS = [
    "Waktu (WIB)", "Intensitas Hujan (mm/jam)", "Suhu Udara (°C)", "Suhu Titik Embun (°C)",
    "Kelembapan Udara (%)", "Radiasi Matahari (W/m²)", "Lama Penyinaran (Jam)", 
    "Kecepatan Angin (m/s)", "Arah Angin (°)", "Tekanan Udara (hPa)", 
    "Suhu Udara Minimum (°C)", "Suhu Udara Maksimum (°C)", "Kelembapan Udara Minimum (%)", 
    "Kelembapan Udara Maksimum (%)", "Kecepatan Angin Minimum (m/s)", "Kecepatan Angin Maksimum (m/s)"
]
"""list of str: Standard column names for Automatic Weather Station (AWS) raw data payloads."""

AWQ_COLUMNS = [
    "Waktu (WIB)", "Pasang Surut (cm)", "Suhu Air (°C)", "pH", "DO (mg/L)", 
    "BOD1 (mg/L)", "BOD5 (mg/L)", "COD (mg/L)", "TDS (ppm)", "EC (µS/cm)", "Salinitas (ppt)", "Turbidity (NTU)"
]
"""list of str: Standard column names for Automated Water Quality (AWQ) monitoring raw data payloads."""

def standardize_csv(content, awsq_name, start_date_str, end_date_str, max_cutoff=None):
    """
    Standardize downloaded CSV raw byte content to a uniform hourly datetime index schema,
    cutting off timestamps past the latest hour floor of the retrieval time.

    This function parses raw HTTP response byte content into a DataFrame, formats the timestamp column,
    discards rows exceeding max_cutoff, deduplicates timestamps, and reindexes to guarantee a complete
    hourly sequence across the requested date range.

    Args:
        content (bytes): Raw CSV response content received from HTTP POST request.
        awsq_name (str): Identifier of the monitoring station (e.g., 'AWS1', 'AWQ1').
        start_date_str (str): Start date string formatted as 'YYYY-MM-DD'.
        end_date_str (str): End date string formatted as 'YYYY-MM-DD'.
        max_cutoff (datetime.datetime or str, optional): Upper bound timestamp cutoff floored to the hour.
            If None, defaults to current execution time floored to the nearest hour.

    Returns:
        pd.DataFrame: Standardized DataFrame with contiguous hourly timestamp entries up to max_cutoff
            and standard column schema matching target station type.

    Raises:
        ValueError: If datetime conversion fails unexpectedly on non-standard date formats.
    """
    target_cols = AWS_COLUMNS if awsq_name.startswith('AWS') else AWQ_COLUMNS

    if max_cutoff is None:
        max_cutoff = datetime.datetime.now().replace(minute=0, second=0, microsecond=0)
    elif isinstance(max_cutoff, str):
        max_cutoff = pd.to_datetime(max_cutoff)
    
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception:
        df = pd.DataFrame(columns=target_cols)

    if "Waktu (WIB)" not in df.columns:
        df["Waktu (WIB)"] = pd.NaT

    df["Waktu (WIB)"] = pd.to_datetime(df["Waktu (WIB)"], errors='coerce')
    df = df.dropna(subset=["Waktu (WIB)"])
    df = df[df["Waktu (WIB)"] <= max_cutoff]
    df = df.set_index("Waktu (WIB)")
    
    expected_index = pd.date_range(start=start_date_str, end=max_cutoff, freq='h')
    df = df[~df.index.duplicated(keep='last')]
    df = df.reindex(expected_index)
    
    df.index.name = "Waktu (WIB)"
    df = df.reset_index()
    
    df = df.reindex(columns=target_cols)
    return df


def retrieve_data(url, email, awsq_list, awsq_name_list, folder_path=None):
    """
    Scrape CSRF tokens and download station observation data for specified AWS/AWQ parameters.

    Iterates over station parameter queries, sends initial GET requests to extract CSRF tokens from
    Inertia framework application data payloads, sends POST form submissions to request hourly CSV data,
    standardizes timestamps via `standardize_csv`, and writes CSV records to disk.

    Args:
        url (str): Target web URL portal for data retrieval (e.g., ZCRA system URL).
        email (str): Registered user email address used in download request payloads.
        awsq_list (list of str): List of parameter query strings for target stations.
        awsq_name_list (list of str): List of short station names (e.g., ['AWS1', 'AWQ1']).
        folder_path (str, optional): Destination folder directory relative to script path where CSV
            files will be saved.

    Returns:
        None: Downloaded files are saved directly to disk in `folder_path`.

    Raises:
        requests.exceptions.RequestException: Logged when network or HTTP error occurs during data retrieval.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    raw_dir = os.path.join(script_dir, folder_path)
    os.makedirs(raw_dir, exist_ok=True)
    
    end_date = datetime.date.today()
    start_date = end_date - datetime.timedelta(days=2)
    
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")
    
    # Cut timestamp to current hour floor (e.g. 07.30 -> 07.00, 13.50 -> 13.00)
    now_dt = datetime.datetime.now()
    max_cutoff = now_dt.replace(minute=0, second=0, microsecond=0)
    timestamp_now = now_dt.strftime("%Y%m%d_%H")

    session = requests.Session()

    for awsq, awsq_name in zip(awsq_list, awsq_name_list):
        # Format nama file: AWS1_2026-07-09_to_2026-07-11_20260711_1500.csv
        data_path = os.path.join(raw_dir, f"{awsq_name}_{timestamp_now}.csv")

        try:
            print(f"Fetching CSRF token for {awsq_name}...")
            get_response = session.get(url, timeout=30)
            
            if get_response.status_code != 200:
                print(f"Failed to access the page. Status: {get_response.status_code}")
                continue

            # Look for the Inertia data-page attribute
            soup = BeautifulSoup(get_response.text, 'html.parser')
            app_div = soup.find('div', id='app')
            
            csrf_token = None
            if app_div and 'data-page' in app_div.attrs:
                data_page = json.loads(app_div['data-page'])
                csrf_token = data_page.get('props', {}).get('csrf_token')

            if not csrf_token:
                print("Could not extract CSRF token from the page configuration.")
                continue

            print(f"CSRF Token successfully retrieved for {awsq_name}.")

            # 3. Headers - Crucial for framework forms
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "X-CSRF-TOKEN": csrf_token,
                "Referer": url,
                "Origin": "https://zcra.cwssibu.org",
                "Accept": "application/json, text/plain, */*",
                "X-Inertia": "true",
                "X-Requested-With": "XMLHttpRequest",
            }

            # 4. Form payload parameters
            payload = {
                "_token": csrf_token,
                "email": email,
                "job_category": "Student",
                "data_purpose": "Meteorological Services",
                "temporal_level": "Hourly",
                "parameters": awsq,
                "format_file": "CSV",
                "start_date": start_str,
                "end_date": end_str,
            }

            print(f"Requesting data for {awsq_name} from {start_str} to {end_str} (cutoff at {max_cutoff.strftime('%Y-%m-%d %H:%M')})...")

            # Send the request without Inertia headers to trigger a direct file download
            download_headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                "Accept": "application/json, text/plain, */*",
                "Referer": url,
            }

            response = session.post(url, json=payload, headers=download_headers, timeout=30, allow_redirects=False)
            
            if response.status_code == 200:
                content_type = response.headers.get("Content-Type", "")
                if "application/json" not in content_type and "text/html" not in content_type:
                    filename = data_path
                    std_df = standardize_csv(response.content, awsq_name, start_str, end_str, max_cutoff=max_cutoff)
                    std_df.to_csv(filename, index=False)
                    print(f"Success! Data saved to {filename}")
                else:
                    print(f"Response did not contain file data for {awsq_name}. Preview:", response.text[:500])
            elif response.status_code == 422:
                print(f"Validation error for {awsq_name} (422 Unprocessable Entity):")
                print(response.text)
            else:
                print(f"Unexpected response status for {awsq_name}: {response.status_code}")

        except requests.exceptions.RequestException as e:
            print(f"An error occurred for {awsq_name}: {e}")

def cleanup_old_files(folder_path, hours_old=6):
    """
    Delete files within a directory older than a specified threshold in hours.

    Scans the specified target directory for `.csv` files and compares their last modification time (`mtime`)
    against the current system time. Any file exceeding `hours_old` is removed from disk.

    Args:
        folder_path (str): Absolute or relative path to the target directory containing CSV files.
        hours_old (int, optional): Age threshold window in hours. Files modified prior to this limit
            are deleted. Defaults to 6.

    Returns:
        None: Deletes matching files directly from disk.

    Raises:
        OSError: Logged when file removal encounters permission or file system errors.
    """
    if not os.path.exists(folder_path):
        return
        
    print(f"\n--- Membersihkan file yang lebih dari {hours_old} jam di {folder_path} ---")
    current_time = time.time()
    deleted_count = 0
    
    for filename in os.listdir(folder_path):
        if filename.endswith(".csv"):
            filepath = os.path.join(folder_path, filename)
            # Cek waktu modifikasi file
            file_mtime = os.path.getmtime(filepath)
            
            # Jika selisih waktu saat ini dan waktu file lebih besar dari (hours_old * 3600 detik)
            if (current_time - file_mtime) > (hours_old * 3600):
                try:
                    os.remove(filepath)
                    print(f"Dihapus (Lebih dari {hours_old} jam): {filename}")
                    deleted_count += 1
                except Exception as e:
                    print(f"Gagal menghapus {filename}: {e}")
                    
    if deleted_count == 0:
        print("Tidak ada file lama yang dihapus.")

