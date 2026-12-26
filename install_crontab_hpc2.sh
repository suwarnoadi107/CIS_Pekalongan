#!/usr/bin/env bash
set -euo pipefail

CIS_ROOT="${CIS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
CRON_FILE="$CIS_ROOT/crontab_hpc2_cis_pekalongan.cron"
BACKUP_FILE="$CIS_ROOT/crontab_backup_$(date +%Y%m%d_%H%M%S).txt"

if [ ! -f "$CRON_FILE" ]; then
    echo "[ERROR] File crontab tidak ditemukan: $CRON_FILE"
    exit 1
fi

echo "=== 1. Cek Daemon Cron ==="
pgrep -x cron || pgrep -x crond || echo "[WARN] Daemon cron/crond tidak terdeteksi di node ini!"

echo "=== 2. Pastikan Direktori Log Tersedia ==="
mkdir -p \
    "$CIS_ROOT/AWQM_SYSTEM/logs" \
    "$CIS_ROOT/AWQM_FORECAST_SYSTEM/logs" \
    "$CIS_ROOT/S2S-PKLG/S2S_System/logs" \
    "$CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/logs" \
    "$CIS_ROOT/S2S-PKLG/S2S_System/S2S_Operational/Pulling/logs" \
    "$CIS_ROOT/AWQM_S2S_SYSTEM/logs"

echo "=== 3. Backup Crontab Lama (jika ada) ==="
if crontab -l > "$BACKUP_FILE" 2>/dev/null; then
    echo "[OK] Backup crontab lama tersimpan di: $BACKUP_FILE"
else
    rm -f "$BACKUP_FILE"
    echo "[INFO] Belum ada crontab aktif sebelumnya."
fi

echo "=== 4. Pasang Master Crontab CIS_Pekalongan (HPC2 / WIB) ==="
crontab "$CRON_FILE"
echo "[OK] Master Crontab berhasil dipasang!"

echo "=== 5. Verifikasi Crontab Aktif (crontab -l) ==="
crontab -l
