"""
Configuration rules for AWS (Automatic Weather Station) and AWQ (Automatic Water Quality) Daily Data Quality Control Pipeline.
Tailored for Pekalongan Coastal Area (Central Java, Java Sea) & Brackish Aquaculture Ponds (Tambak).
"""

# Column name standardization mapping (Fixing typos, case, and unifying headers)
COLUMN_RENAMES = {
    "Tanggal (WIB)": "Time",
    "Waktu (WIB)": "Time",
    "waktu": "Time",
    "timestamp": "Time",
    "datetime": "Time",
    "time": "Time",
    "Intensitas Hujan (mm/jam)": "Curah Hujan (mm/hari)",
    "Curah Hujan (mm/jam)": "Curah Hujan (mm/hari)",
    "Suhu Udara (°C)": "Suhu Udara (C)",
    "Kelembapan Udara (%)": "Kelembapan (%)",
    "Kelembaban (%)": "Kelembapan (%)",
    "Radiasi Matahari (W/m²)": "Radiasi Matahari (MJ/m2/day)",
    "Radiasi Matahari (W/m2)": "Radiasi Matahari (MJ/m2/day)",
    "Suhu Titik Embun (°C)": "Suhu Titik Embun (C)",
    "Tekanan (hPa)": "Tekanan Udara (hPa)",
    "Arah Angin (°)": "Arah Angin (degree)",
    "Suhu Udara Minimum (°C)": "Suhu Udara Minimum (C)",
    "Suhu Udara Maksimum (°C)": "Suhu Udara Maksimum (C)",
    "Kelembapan Udara Minimum (%)": "Kelembapan Minimum (%)",
    "Kelembapan Udara Maksimum (%)": "Kelembapan Maksimum (%)",
    "Kecapatan Angin (m/s)": "Kecepatan Angin (m/s)",
    "Kecapatan Angin Minimum (m/s)": "Kecepatan Angin Minimum (m/s)",
    "Kecapatan Angin Maksimum (m/s)": "Kecepatan Angin Maksimum (m/s)",
    "Suhu Air (°C)": "Suhu Air (C)",
}

# Redundant/derived columns to drop during raw ingestion
COLUMNS_TO_DROP = ["Unnamed: 0", "hour", "count"]

# AWS Physical Boundaries for Pekalongan Coastal Climate (Tropical Marine Daily Scale)
AWS_PHYSICAL_BOUNDS = {
    "Curah Hujan (mm/hari)": (0.0, 500.0),       # Extreme tropical coastal downpours (mm/day)
    "Curah Hujan (mm/jam)": (0.0, 300.0),        # Hourly fallback if present
    "Suhu Udara (C)": (18.0, 42.0),             # Tropical coastal temperature range
    "Kelembapan (%)": (30.0, 100.0),            # High humidity in Java Sea coastal zone
    "Radiasi Matahari (MJ/m2/day)": (0.0, 35.0), # Daily solar irradiation (MJ/m2/day)
    "Radiasi Matahari (W/m2)": (0.0, 500.0),    # Daily mean solar irradiance fallback
    "Suhu Titik Embun (C)": (10.0, 35.0),       # Tropical dew point range
    "Tekanan Udara (hPa)": (970.0, 1030.0),     # Coastal air pressure range around sea level
    "Kecepatan Angin (m/s)": (0.0, 35.0),       # Coastal sea breeze & storm daily wind speed
    "Arah Angin (degree)": (0.0, 360.0),
    "Suhu Udara Minimum (C)": (15.0, 38.0),  
    "Suhu Udara Maksimum (C)": (18.0, 45.0), 
    "Kelembapan Minimum (%)": (20.0, 100.0),
    "Kelembapan Maksimum (%)": (30.0, 100.0), 
    "Kecepatan Angin Minimum (m/s)": (0.0, 25.0),
    "Kecepatan Angin Maksimum (m/s)": (0.0, 45.0),
}

# AWQ Physical Boundaries for Pekalongan Sea Coast (AWQ1, AWQ3) & Coastal Ponds / Tambak (AWQ2)
AWQ_PHYSICAL_BOUNDS = {
    "Pasang Surut (cm)": (-150.0, 200.0),       # Daily mean tidal height
    "Suhu Air (C)": (20.0, 40.0),               # Warm tropical sea & shallow pond water
    "pH": (4.5, 11.0),                          # Natural sea/brackish pH (sea ~8.1, ponds ~7.0-8.5)
    "DO (mg/L)": (0.0, 18.0),                   # Dissolved Oxygen
    "BOD1 (mg/L)": (0.0, 100.0),
    "BOD5 (mg/L)": (0.0, 200.0),
    "COD (mg/L)": (0.0, 800.0),
    "Salinitas (ppt)": (0.0, 55.0),             # Sea (AWQ1, AWQ3) ~28-35 ppt, Tambak (AWQ2) brackish 5-35 ppt
    "TDS (ppm)": (0.0, 45000.0),
    "EC (µS/cm)": (0.0, 85000.0),
    "Turbidity (NTU)": (0.0, 3000.0),           # Coastal sediment & pond turbidity spikes
}

# Maximum allowed daily rate of change (Step Jump threshold between consecutive days)
RATE_OF_CHANGE_THRESHOLDS = {
    # AWS
    "Suhu Udara (C)": 5.0,
    "Kelembapan (%)": 30.0,
    "Tekanan Udara (hPa)": 10.0,
    "Radiasi Matahari (MJ/m2/day)": 18.0,
    "Radiasi Matahari (W/m2)": 250.0,
    "Kecepatan Angin (m/s)": 12.0,
    # AWQ
    "Suhu Air (C)": 4.0,
    "pH": 2.0,
    "DO (mg/L)": 6.0,
    "Salinitas (ppt)": 15.0,
    "Turbidity (NTU)": 1500.0,
}

# Columns allowed to flatline at zero naturally
ZERO_ALLOWED_FLATLINE = [
    "Curah Hujan (mm/hari)",
    "Curah Hujan (mm/jam)",
    "Radiasi Matahari (MJ/m2/day)",
    "Radiasi Matahari (W/m2)",
    "Kecepatan Angin (m/s)",
    "Kecepatan Angin Minimum (m/s)",
    "Kecepatan Angin Maksimum (m/s)",
]

# Daily Pipeline thresholds
FLATLINE_WINDOW_DAYS = 5     # Consecutive days of zero-variance to flag as stuck sensor
HAMPEL_WINDOW_SIZE = 7       # Window size for Hampel filter outlier detection (7 days)
HAMPEL_N_SIGMA = 3.0         # Sigma multiplier for Hampel filter
MAX_INTERPOLATION_GAP = 3    # Maximum consecutive missing days to interpolate automatically
