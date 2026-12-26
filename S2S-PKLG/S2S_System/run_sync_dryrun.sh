#!/usr/bin/env bash
# Jalankan simulasi kering (Dry-Run) rclone di latar belakang
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$SCRIPT_DIR/sync_gdrive.sh" dry-run
