# Gunakan image Python yang stabil
FROM python:3.13

# Install dependency sistem untuk cfgrib/eccodes
RUN apt-get update && apt-get install -y \
    libeccodes-dev \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Set direktori kerja
WORKDIR /app

# Salin file requirements (jika Anda punya) atau langsung install library
RUN pip install --no-cache-dir \
    pandas \
    xarray \
    numpy \
    ecmwf-api-client \
    cfgrib \
    netCDF4 \
    eccodes \
    dask \
    scipy

# Salin semua file script Anda ke dalam container
COPY . .

# Buat folder log dan data agar tidak error
RUN mkdir -p logs RAW PROCESSED HRES-PREDICTED FINAL

# Perintah saat container dijalankan
CMD ["python", "main.py"]