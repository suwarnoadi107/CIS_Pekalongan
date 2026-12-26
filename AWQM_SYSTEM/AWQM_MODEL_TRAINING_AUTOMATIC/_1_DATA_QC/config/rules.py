"""
Configuration rules for AWS (Automatic Weather Station) and AWQ (Automatic Water Quality) Data Preprocessing Pipeline.
Tailored for Pekalongan Coastal Area (Central Java, Java Sea) & Brackish Aquaculture Ponds (Tambak).
"""

# Column name standardization mapping (Fixing typos and unifying headers)
COLUMN_RENAMES = {
    "Kecapatan Angin (m/s)": "Kecepatan Angin (m/s)",
    "Kecapatan Angin Minimum (m/s)": "Kecepatan Angin Minimum (m/s)",
    "Kecapatan Angin Maksimum (m/s)": "Kecepatan Angin Maksimum (m/s)",
}

# Redundant/derived columns to drop during raw ingestion
COLUMNS_TO_DROP = ["Unnamed: 0", "hour", "count"]

# AWS Physical Boundaries for Pekalongan Coastal Climate (Tropical Marine)
AWS_PHYSICAL_BOUNDS = {
    "Curah Hujan (mm/jam)": (0.0, 300.0),       # Extreme tropical coastal downpours
    "Suhu Udara (C)": (18.0, 42.0),             # Tropical coastal temperature range
    "Kelembapan (%)": (30.0, 100.0),            # High humidity in Java Sea coastal zone
    "Radiasi Matahari (W/m2)": (0.0, 1400.0),   # Solar irradiance limit
    "Suhu Titik Embun (C)": (10.0, 35.0),       # Tropical dew point range
    "Tekanan Udara (hPa)": (970.0, 1030.0),     # Coastal air pressure range around sea level
    "Kecepatan Angin (m/s)": (0.0, 45.0),       # Coastal sea breeze & storm wind speed
    "Arah Angin (degree)": (0.0, 360.0),
    "Suhu Udara Minimum (C)": (15.0, 42.0),  
    "Suhu Udara Maksimum (C)": (18.0, 45.0), 
    "Kelembapan Minimum (%)": (30.0, 100.0),
    "Kelembapan Maksimum (%)": (30.0, 100.0), 
    "Kecepatan Angin Minimum (m/s)": (0.0, 45.0),
    "Kecepatan Angin Maksimum (m/s)": (0.0, 45.0),
}

# AWQ Physical Boundaries for Pekalongan Sea Coast (AWQ1, AWQ3) & Coastal Ponds / Tambak (AWQ2)
AWQ_PHYSICAL_BOUNDS = {
    # Pasang Surut: Pekalongan Java Sea tidal range is normally -60 cm to +100 cm, extreme tidal floods (rob) up to +180 cm.
    "Pasang Surut (cm)": (-150.0, 200.0),
    "Suhu Air (C)": (20.0, 40.0),               # Warm tropical sea & shallow pond water
    "pH": (4.5, 11.0),                          # Natural sea/brackish pH (sea ~8.1, ponds ~7.0-8.5)
    "DO (mg/L)": (0.0, 18.0),                   # Dissolved Oxygen (includes photosynthetic daytime oxygenation)
    "BOD5 (mg/L)": (0.0, 200.0),
    "COD (mg/L)": (0.0, 800.0),
    "Salinitas (ppt)": (0.0, 55.0),             # Sea (AWQ1, AWQ3) ~28-35 ppt, Tambak (AWQ2) brackish 5-35 ppt
    "TDS (ppm)": (0.0, 45000.0),
    "EC (µS/cm)": (0.0, 85000.0),
    "Turbidity (NTU)": (0.0, 3000.0),           # Coastal sediment & pond turbidity spikes
}

# Maximum allowed hourly rate of change (Step Jump threshold)
RATE_OF_CHANGE_THRESHOLDS = {
    # AWS
    "Suhu Udara (C)": 6.0,
    "Kelembapan (%)": 30.0,
    "Tekanan Udara (hPa)": 10.0,
    "Radiasi Matahari (W/m2)": 800.0,
    "Kecepatan Angin (m/s)": 18.0,
    # AWQ
    "Suhu Air (C)": 4.0,
    "pH": 2.0,
    "DO (mg/L)": 6.0,
    "Salinitas (ppt)": 10.0,
    "Turbidity (NTU)": 1200.0,
}

# Columns allowed to flatline at zero naturally
ZERO_ALLOWED_FLATLINE = [
    "Curah Hujan (mm/jam)",
    "Radiasi Matahari (W/m2)",
    "Kecepatan Angin (m/s)",
    "Kecepatan Angin Minimum (m/s)",
    "Kecepatan Angin Maksimum (m/s)",
]

# Pipeline thresholds
FLATLINE_WINDOW_HOURS = 12   # Consecutive hours of zero-variance to flag as stuck sensor
HAMPEL_WINDOW_SIZE = 7       # Window size for Hampel filter outlier detection
HAMPEL_N_SIGMA = 3.0         # Sigma multiplier for Hampel filter
MAX_INTERPOLATION_GAP = 6    # Maximum consecutive missing hours to interpolate automatically
