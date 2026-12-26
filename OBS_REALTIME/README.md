# OBS_REALTIME: Akuisisi Data Observasi AWS & AWQ Real-Time (Resolusi Asli 5 Menit)

Sistem mandiri untuk menarik data observasi cuaca (**AWS1–AWS4**) dan kualitas air (**AWQ1–AWQ3**) secara *real-time* dari portal **ZCRA (`https://zcra.cwssibu.org/data`)** menggunakan **resolusi waktu asli sensor (`5 Minutes` / per 5 menit)** dan menyimpannya dalam jendela waktu **24 jam terakhir (288 baris per file)** dengan menimpa (*overwrite*) file yang sama setiap siklus.

---

## 📁 Daftar File Output (Selalu Di-timpa / Overwrite)

Setiap kali script dijalankan, file berikut di dalam `/mnt/c/Users/adwar/Downloads/CIS_Pekalongan/OBS_REALTIME/` akan langsung diperbarui (ditimpa secara *atomic* agar aman dibaca aplikasi lain setiap saat):

| Nama File | Stasiun | Jenis Sensor | Resolusi & Jumlah Baris |
| :--- | :--- | :--- | :--- |
| **`AWS1.csv`** | AWS ZCRA-1 – Kelurahan Krapyak, Pekalongan | Cuaca Pesisir (15 parameter) | **5 Menit** (288 baris = 24 jam terakhir) |
| **`AWS2.csv`** | AWS ZCRA-2 – B. Desa Jeruksari, Pekalongan | Cuaca Tambak Hilir (15 parameter) | **5 Menit** (288 baris = 24 jam terakhir) |
| **`AWS3.csv`** | AWS ZCRA-3 – B. Desa Jolotigo, Pekalongan | Cuaca Hulu Tengah (15 parameter) | **5 Menit** (288 baris = 24 jam terakhir) |
| **`AWS4.csv`** | AWS ZCRA-4 – B. Desa Simego, Pekalongan | Cuaca Hulu Pegunungan (15 parameter) | **5 Menit** (288 baris = 24 jam terakhir) |
| **`AWQ1.csv`** | AWQ ZCRA-1 – Jeruksari Utara, Pekalongan | Kualitas Air Tambak/Muara (11 parameter) | **5 Menit** (288 baris = 24 jam terakhir) |
| **`AWQ2.csv`** | AWQ ZCRA-2 – Jeruksari Selatan, Pekalongan | Kualitas Air Tambak/Irigasi (11 parameter) | **5 Menit** (288 baris = 24 jam terakhir) |
| **`AWQ3.csv`** | AWQ ZCRA-3 – Degayu, Pekalongan | Kualitas Air Pesisir Timur (11 parameter) | **5 Menit** (288 baris = 24 jam terakhir) |
| **`realtime_status.json`** | Manifest Status Seluruh Stasiun | Metadata waktu tarik & jumlah baris aktif | Diperbarui setiap eksekusi |

---

## 🚀 Cara Menjalankan Sistem

### 1. Eksekusi Sekali Jalan (Manual / Cron Job)
```bash
/home/suwarnoadi/miniconda3/bin/python3 /mnt/c/Users/adwar/Downloads/CIS_Pekalongan/OBS_REALTIME/retrieve_realtime_zcra.py
```

### 2. Mode Daemon (Berjalan Otomatis Terus-Menerus Tiap 5 Menit)
```bash
/home/suwarnoadi/miniconda3/bin/python3 /mnt/c/Users/adwar/Downloads/CIS_Pekalongan/OBS_REALTIME/retrieve_realtime_zcra.py --daemon --interval 300
```

### 3. Contoh Konfigurasi Crontab (Otomatis Tiap 5 Menit)
```cron
*/5 * * * * /home/suwarnoadi/miniconda3/bin/python3 /mnt/c/Users/adwar/Downloads/CIS_Pekalongan/OBS_REALTIME/retrieve_realtime_zcra.py >> /mnt/c/Users/adwar/Downloads/CIS_Pekalongan/OBS_REALTIME/realtime.log 2>&1
```
