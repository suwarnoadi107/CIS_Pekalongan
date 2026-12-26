#!/usr/bin/env bash
# Jalankan sinkronisasi resmi (Official Sync) rclone ke Google Drive di latar belakang
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$SCRIPT_DIR/sync_gdrive.sh" sync
