# Rekomendasi Arsitektur & Implementasi Sistem Realtime Weather Forecast (`IPEKAL5` – `IPEKAL8`)

Dokumen ini berisi panduan dan rekomendasi teknis untuk mengembangkan sistem pengambil data cuaca Weather Underground ([`fetch_wunderground_forecast.py`](./fetch_wunderground_forecast.py)) pada stasiun **`IPEKAL5` (Krapyak)**, **`IPEKAL6` (Jeruksari)**, **`IPEKAL7` (Jolotigo)**, dan **`IPEKAL8` (Simego)** agar dapat **berjalan otomatis secara terus-menerus (24/7)** dan **menyampaikan data secara realtime** ke pengguna maupun sistem hilir (dashboard, database, atau kanal peringatan dini).

---

## 1. Karakteristik Pembaruan Data Weather Underground
Sebelum menentukan jadwal eksekusi, penting untuk memahami siklus pembaruan data dari hulu (Weather Underground / Weather.com API):
1. **Data Observasi Aktual PWS (Personal Weather Station):** Diperbarui setiap **1–5 menit** langsung dari sensor fisik di lapangan (`Krapyak`, `Jeruksari`, `Jolotigo`, `Simego`).
2. **Data Hourly Forecast (240 Jam):** Diperbarui setiap **15–60 menit** seiring pembaruan asimilasi radar/satelit pendek.
3. **Data Daily Forecast (10–15 Hari):** Diperbarui setiap **1–6 jam** mengikuti siklus model numerik cuaca global.

> **Rekomendasi Interval Pengambilan (Polling):**
> - **Forecast (Hourly & Daily):** Setiap **15 atau 30 menit**.
> - **Current Observation (jika ditambahkan):** Setiap **5 menit**.

---

## 2. Arsitektur Sistem Realtime (End-to-End)

```mermaid
flowchart LR
    subgraph Sumber Data
        WU["Weather Underground API\n(IPEKAL5, 6, 7, 8)"]
    end

    subgraph Ingestion & Scheduler
        WORKER["Python Collector Service\n(Systemd / Docker / Cron)"]
    end

    subgraph Storage & State
        CSV["File CSV Terbaru & Arsip Historis"]
        DB[("Database Time-Series\nPostgreSQL / TimescaleDB / SQLite")]
    end

    subgraph Distribusi & Penyampaian Realtime
        API["FastAPI + WebSocket / SSE\n(REST & Live Stream)"]
        BOT["Notifikasi Push\n(Telegram / WhatsApp / Webhook)"]
        DASH["Dashboard Visualisasi\n(Grafana / Streamlit / WebGIS)"]
    end

    WU -->|Fetch tiap 15 menit| WORKER
    WORKER -->|Simpan File| CSV
    WORKER -->|Upsert Data| DB
    WORKER -->|Deteksi Cuaca Ekstrem| BOT
    DB --> API
    DB --> DASH
    API -->|Realtime Push| DASH
```

---

## 3. Opsi Menjalankan Sistem Secara Otomatis (24/7)

Pilih salah satu metode di bawah ini sesuai dengan lingkungan server/komputer yang digunakan:

### Opsi A: Menggunakan `Cron` atau `Systemd Timer` (Linux / WSL) — *Paling Ringan*
Cocok jika Anda hanya ingin file CSV selalu diperbarui secara berkala di latar belakang.

**Contoh Konfigurasi `crontab -e` (eksekusi setiap 15 menit):**
```cron
*/15 * * * * /usr/bin/python3 /mnt/c/Users/adwar/Downloads/forecast_wundermap/fetch_wunderground_forecast.py --output-dir /mnt/c/Users/adwar/Downloads/forecast_wundermap >> /mnt/c/Users/adwar/Downloads/forecast_wundermap/collector.log 2>&1
```

### Opsi B: Menggunakan `Systemd Service` (Daemon Berjalan Terus-menerus) — *Direkomendasikan untuk Produksi*
Dengan menambahkan mode loop/daemon atau menggunakan library `APScheduler` di Python, proses berjalan sebagai layanan sistem yang otomatis menyala saat server reboot dan otomatis *restart* jika terjadi gangguan jaringan.

**Contoh file `/etc/systemd/system/wunderground-forecast.service`:**
```ini
[Unit]
Description=Wunderground Realtime Forecast Collector (IPEKAL5-8)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=suwarnoadi
WorkingDirectory=/mnt/c/Users/adwar/Downloads/forecast_wundermap
ExecStart=/usr/bin/python3 /mnt/c/Users/adwar/Downloads/forecast_wundermap/fetch_wunderground_forecast.py
Restart=on-failure
RestartSec=30

[Install]
WantedBy=multi-user.target
```

### Opsi C: Menggunakan Windows Task Scheduler (Jika Dijalankan Langsung dari Windows)
Jika host utama adalah Windows (tanpa harus membuka terminal WSL secara manual):
1. Buka **Task Scheduler** -> **Create Basic Task**.
2. Atur **Trigger**: *Daily*, lalu pada pengaturan lanjutan centang **Repeat task every: 15 minutes** dengan durasi **Indefinitely**.
3. Atur **Action**: *Start a program*:
   - Program/script: `wsl.exe`
   - Arguments: `python3 /mnt/c/Users/adwar/Downloads/forecast_wundermap/fetch_wunderground_forecast.py`

### Opsi D: Menggunakan `Docker Compose` — *Paling Mudah Dipindahkan ke Cloud/VPS*
Membungkus aplikasi Python, database, dan dashboard ke dalam container sehingga dapat langsung dijalankan di VPS (AWS, GCP, DigitalOcean, atau server lokal) cukup dengan `docker compose up -d`.

---

## 4. Strategi Penyampaian Data Secara Realtime (Delivery Layer)

Agar data tidak hanya tersimpan pasif di dalam folder sebagai file CSV, berikut adalah 4 mekanisme penyampaian data realtime yang direkomendasikan:

### 1. REST API & Server-Sent Events (SSE) / WebSocket menggunakan `FastAPI`
Buat layanan API ringan dengan **FastAPI** di atas data yang diambil:
- **Endpoint `/api/forecast/daily` & `/api/forecast/hourly`**: Mengembalikan data JSON/CSV terbaru untuk `IPEKAL5`–`IPEKAL8` kapan saja diakses oleh aplikasi lain.
- **Endpoint `/api/stream` (WebSocket / SSE)**: Mendorong (*push*) pembaruan data secara langsung ke browser/dashboard begitu penarikan data baru selesai tanpa perlu me-*refresh* halaman.

### 2. Sistem Peringatan Dini (Realtime Alerting via Telegram / WhatsApp / Webhook)
Karena keempat stasiun berada di profil elevasi yang berbeda dari pesisir hingga pegunungan:
- **`IPEKAL5` (Krapyak - 1m)** & **`IPEKAL6` (Jeruksari - 0m)**: Wilayah hilir/pesisir.
- **`IPEKAL7` (Jolotigo - 236m)** & **`IPEKAL8` (Simego - 476m)**: Wilayah tengah/hulu.

Sistem dapat langsung mengecek ambang batas (*threshold*) setiap kali selesai mengambil data dan mengirim pesan otomatis ke **Telegram Bot / WhatsApp Gateway** apabila:
- **Curah Hujan Lebat (QPF):** Prediksi hujan di hulu (`IPEKAL7` / `IPEKAL8`) melebihi `> 10 mm/jam` atau akumulasi harian `> 30 mm/hari` (potensi banjir kiriman ke hilir `IPEKAL5` / `IPEKAL6`).
- **Cuaca Ekstrem:** Kondisi berupa `Thunderstorms` / `Heavy Rain` dengan `Precip_Chance_Pct >= 80%`.
- **Angin Kencang:** `Wind_Speed_kmh >= 30 km/h`.

### 3. Penyimpanan Time-Series & Dashboard Realtime (`PostgreSQL` + `Grafana` / `Streamlit`)
Menimpa (*overwrite*) file CSV setiap saat akan menghapus riwayat perubahan prediksi.
- Gunakan **SQLite** (untuk skala kecil) atau **PostgreSQL / TimescaleDB** (untuk skala menengah-besar) dengan kunci unik `(station_id, valid_time_utc, fetched_at)`.
- Hubungkan database ke **Grafana** atau **Streamlit** untuk menampilkan grafik interaktif suhu, peluang hujan, akumulasi curah hujan (mm), serta peta lokasi ke-4 stasiun secara *live*.

### 4. Sinkronisasi Cloud Otomatis (Google Sheets / Google Drive / S3)
Jika data CSV perlu langsung diakses oleh tim non-teknis secara realtime:
- Tambahkan modul `gspread` (Google Sheets API) agar setiap 15 menit tabel di Google Sheets langsung ter-update otomatis, atau
- Gunakan `rclone` untuk menyinkronkan folder `forecast_wundermap` ke Google Drive / OneDrive / AWS S3.

---

## 5. Penambahan Endpoint Observasi Aktual (Realtime Sensor PWS)

Saat ini script mengambil endpoint **Forecast** (`/v3/wx/forecast/daily/10day` dan `/v3/wx/forecast/hourly/10day`). Untuk melengkapi sistem menjadi **100% Realtime Monitoring**, sangat direkomendasikan menambahkan pengambilan data **Current Observations (Kondisi Saat Ini)** dari sensor PWS masing-masing stasiun:

- **Endpoint PWS Current Observations:**
  ```text
  https://api.weather.com/v2/pws/observations/current?stationId={STATION_ID}&format=json&units=m&apiKey={API_KEY}
  ```
- **Manfaat:** Anda dapat membandingkan **Prediksi (Forecast)** vs **Kenyataan di Lapangan (Realtime Sensor)** untuk suhu, kelembaban, tekanan udara, kecepatan angin, dan curah hujan aktual per menit.

---

## 6. Tahapan Implementasi yang Disarankan (Roadmap)

| Tahap | Fokus Pengembangan | Estimasi Waktu | Output Utama |
| :--- | :--- | :--- | :--- |
| **Tahap 1** | **Otomasi Penjadwalan & Logging** | 1 Hari | Script berjalan otomatis tiap 15–30 menit via Cron / Task Scheduler / Daemon + rotasi file log. |
| **Tahap 2** | **Integrasi Database & Arsip Historis** | 1–2 Hari | Penyimpanan ke SQLite/PostgreSQL agar CSV terbaru tetap ada dan riwayat historis tersimpan rapi. |
| **Tahap 3** | **Realtime Alerting (Telegram/Webhook)** | 1 Hari | Bot otomatis mengirim peringatan dini jika curah hujan di `IPEKAL5`–`IPEKAL8` melewati ambang batas. |
| **Tahap 4** | **API & Live Dashboard** | 2–3 Hari | Layanan FastAPI + Dashboard visualisasi realtime (Streamlit / Grafana / WebGIS). |

---

## 7. Contoh Kode: Menjalankan Sistem dalam Mode Realtime Loop + Webhook/Telegram Alert

Jika Anda ingin mengembangkan [`fetch_wunderground_forecast.py`](./fetch_wunderground_forecast.py) agar berjalan terus-menerus dan mengirimkan notifikasi ketika terdeteksi potensi hujan lebat, berikut adalah pola integrasi yang dapat digunakan:

```python
import time
import urllib.parse
import urllib.request
from fetch_wunderground_forecast import DEFAULT_STATIONS, process_station

POLL_INTERVAL_SECONDS = 900  # 15 menit
RAIN_ALERT_THRESHOLD_MM = 20.0  # Ambang peringatan hujan harian (mm)

def send_telegram_alert(bot_token: str, chat_id: str, message: str) -> None:
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": chat_id, "text": message, "parse_mode": "Markdown"}).encode()
    req = urllib.request.Request(url, data=data)
    urllib.request.urlopen(req, timeout=10)

def run_realtime_loop(output_dir: str = "."):
    while True:
        for station in DEFAULT_STATIONS:
            daily_rows, _, hourly_rows = process_station(station_id=station, output_dir=output_dir)
            # Cek apakah hari ini / besok ada potensi hujan lebat
            for row in daily_rows[:2]:
                qpf = float(row.get("qpf_mm") or 0.0)
                if qpf >= RAIN_ALERT_THRESHOLD_MM:
                    print(f"[ALERT] {station} ({row['station_name']}) pada {row['date']}: Prediksi hujan {qpf} mm ({row['conditions']})")
        time.sleep(POLL_INTERVAL_SECONDS)
```
