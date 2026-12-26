#!/usr/bin/env bash
# ==============================================================================
# CIS_PEKALONGAN — Bootstrap Konfigurasi Kredensial (.env)
# Menyalin seluruh template `.env.example` menjadi `.env` (tanpa menimpa yang
# sudah ada) dan mengunci izin file ke `chmod 600`.
# ==============================================================================
set -euo pipefail

CIS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ENV_TEMPLATES=(
    ".env.example"
    "OBS_REALTIME/.env.example"
    "forecast_wundermap/.env.example"
    "AWQM_SYSTEM/AWQM_NOWCAST/.env.example"
    "AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/.env.example"
    "AWQM_FORECAST_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/.env.example"
    "S2S-PKLG/S2S_System/.env.example"
    "S2S-PKLG/ERA5-ZARR/.env.example"
)

echo "=== Bootstrap .env CIS_Pekalongan ==="
echo "Root: $CIS_ROOT"
echo ""

created=0
skipped=0

for tmpl in "${ENV_TEMPLATES[@]}"; do
    src="$CIS_ROOT/$tmpl"
    dst="$CIS_ROOT/${tmpl%.example}"
    if [ ! -f "$src" ]; then
        echo "[WARN] Template tidak ditemukan: $tmpl"
        continue
    fi
    if [ -f "$dst" ]; then
        chmod 600 "$dst" 2>/dev/null || true
        echo "[KEEP] Sudah ada (tidak ditimpa): ${tmpl%.example}"
        skipped=$((skipped + 1))
    else
        cp "$src" "$dst"
        chmod 600 "$dst" 2>/dev/null || true
        echo "[NEW ] Dibuat dari template      : ${tmpl%.example} (chmod 600)"
        created=$((created + 1))
    fi
done

echo ""
echo "Selesai: $created file .env baru dibuat, $skipped sudah ada."
echo ""
echo "Langkah berikutnya:"
echo "  1. Isi kredensial asli pada $CIS_ROOT/.env (dan/atau .env tiap subsistem)."
echo "  2. Konfigurasikan ~/.cdsapirc (chmod 600) untuk ECMWF CDS API."
echo "  3. Jangan pernah melakukan 'git add -f .env'!"
