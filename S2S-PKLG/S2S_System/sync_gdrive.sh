#!/usr/bin/env bash
# ==============================================================================
# 🚀 S2S-PKLG: Automated Cloud / Google Drive Background Sync Manager
# Konfigurasikan remote via variabel lingkungan `S2S_GDRIVE_REMOTE` di `.env`
# contoh: S2S_GDRIVE_REMOTE="my_remote:CIS_Pekalongan/S2S_System"
# ==============================================================================

set -e

# Resolve script directory (Root S2S_System)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Directory for logs and PID tracking
LOGS_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOGS_DIR"

PID_FILE="$LOGS_DIR/rclone_sync.pid"
LOG_DRYRUN="$LOGS_DIR/rclone_dryrun.log"
LOG_SYNC="$LOGS_DIR/rclone_sync.log"

# Muat S2S_GDRIVE_REMOTE dari .env (lokal atau root CIS_Pekalongan) jika belum disetel
CIS_ROOT_ENV="$(cd "$SCRIPT_DIR/../.." && pwd)/.env"
if [ -z "${S2S_GDRIVE_REMOTE:-}" ]; then
    if [ -f "$SCRIPT_DIR/.env" ]; then
        set -a; source "$SCRIPT_DIR/.env"; set +a
    elif [ -f "$CIS_ROOT_ENV" ]; then
        set -a; source "$CIS_ROOT_ENV"; set +a
    fi
fi

TARGET_REMOTE="${S2S_GDRIVE_REMOTE:-}"
EXCLUDE_FILE="$SCRIPT_DIR/.rcloneignore"

# Color formatting
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

is_running() {
    if [ -f "$PID_FILE" ]; then
        PID=$(cat "$PID_FILE")
        if ps -p "$PID" > /dev/null 2>&1; then
            return 0
        fi
    fi
    # Also check if any rclone process is running on this target
    if [ -n "$TARGET_REMOTE" ] && pgrep -f "rclone.*S2S_System" > /dev/null 2>&1; then
        return 0
    fi
    return 1
}

get_pid() {
    if [ -f "$PID_FILE" ]; then
        cat "$PID_FILE"
    else
        pgrep -f "rclone.*S2S_System" | head -n 1
    fi
}

usage() {
    echo -e "${BLUE}==============================================================================${NC}"
    echo -e "   🌐 S2S-PKLG Google Drive Background Sync Orchestrator"
    echo -e "${BLUE}==============================================================================${NC}"
    echo -e "Penggunaan: $0 {dry-run|sync|status|log|stop}"
    echo -e ""
    echo -e "Perintah:"
    echo -e "  ${YELLOW}dry-run${NC} : Menjalankan Langkah 1 (Simulasi kering) di latar belakang."
    echo -e "  ${GREEN}sync${NC}    : Menjalankan Langkah 2 (Sinkronisasi resmi) di latar belakang."
    echo -e "  ${BLUE}status${NC}  : Memeriksa apakah proses rclone sedang berjalan & progresnya."
    echo -e "  ${BLUE}log${NC}     : Menampilkan live log dari proses sinkronisasi yang aktif."
    echo -e "  ${RED}stop${NC}    : Menghentikan proses rclone yang sedang berjalan."
    echo -e "${BLUE}==============================================================================${NC}"
    exit 1
}

case "$1" in
    dry-run)
        if [ -z "$TARGET_REMOTE" ] || [[ "$TARGET_REMOTE" == *"<"* ]]; then
            echo -e "${RED}[!] S2S_GDRIVE_REMOTE belum dikonfigurasi. Setel di .env terlebih dahulu.${NC}"
            exit 1
        fi
        if is_running; then
            echo -e "${YELLOW}[!] Proses rclone sudah berjalan dengan PID $(get_pid).${NC}"
            echo -e "Gunakan '$0 status' atau '$0 stop' terlebih dahulu."
            exit 1
        fi

        echo -e "${BLUE}[*] Memulai Langkah 1: Simulasi Kering (Dry-Run) di latar belakang...${NC}"
        echo -e "Target: $TARGET_REMOTE"
        echo -e "Log file: $LOG_DRYRUN"

        nohup rclone sync . "$TARGET_REMOTE" \
            -P -L --fast-list --drive-chunk-size 32M \
            --exclude-from "$EXCLUDE_FILE" \
            --stats 5s \
            --dry-run -v > "$LOG_DRYRUN" 2>&1 &

        PID=$!
        echo "$PID" > "$PID_FILE"
        echo -e "${GREEN}[✓] Rclone Dry-Run berhasil berjalan di latar belakang! (PID: $PID)${NC}"
        echo -e "Pantau progres dengan: ${YELLOW}tail -f $LOG_DRYRUN${NC} atau ${YELLOW}$0 log${NC}"
        ;;

    sync)
        if [ -z "$TARGET_REMOTE" ] || [[ "$TARGET_REMOTE" == *"<"* ]]; then
            echo -e "${RED}[!] S2S_GDRIVE_REMOTE belum dikonfigurasi. Setel di .env terlebih dahulu.${NC}"
            exit 1
        fi
        if is_running; then
            echo -e "${YELLOW}[!] Proses rclone sudah berjalan dengan PID $(get_pid).${NC}"
            echo -e "Gunakan '$0 status' atau '$0 stop' terlebih dahulu."
            exit 1
        fi

        echo -e "${GREEN}[*] Memulai Langkah 2: Sinkronisasi Resmi ke Google Drive di latar belakang...${NC}"
        echo -e "Target: $TARGET_REMOTE"
        echo -e "Log file: $LOG_SYNC"

        nohup rclone sync . "$TARGET_REMOTE" \
            -P -L --fast-list --drive-chunk-size 32M \
            --exclude-from "$EXCLUDE_FILE" \
            --stats 5s > "$LOG_SYNC" 2>&1 &

        PID=$!
        echo "$PID" > "$PID_FILE"
        echo -e "${GREEN}[✓] Rclone Sync Resmi berhasil berjalan di latar belakang! (PID: $PID)${NC}"
        echo -e "Pantau progres dengan: ${YELLOW}tail -f $LOG_SYNC${NC} atau ${YELLOW}$0 log${NC}"
        ;;

    status)
        if is_running; then
            PID=$(get_pid)
            echo -e "${GREEN}[✓] Rclone sedang aktif berjalan di latar belakang! (PID: $PID)${NC}"
            echo -e "${BLUE}--- Informasi Proses ---${NC}"
            ps -p "$PID" -o pid,user,%cpu,%mem,etime,cmd || true
            echo -e "${BLUE}--- Progres Transfer Terakhir ---${NC}"
            LATEST_LOG="$LOG_SYNC"
            [ ! -f "$LATEST_LOG" ] && LATEST_LOG="$LOG_DRYRUN"
            if [ -f "$LATEST_LOG" ]; then
                tail -n 12 "$LATEST_LOG" | tr '\r' '\n' | tail -n 8
            fi
        else
            echo -e "${YELLOW}[-] Tidak ada proses rclone sync yang sedang berjalan.${NC}"
            if [ -f "$LOG_SYNC" ]; then
                echo -e "Log terakhir ($LOG_SYNC):"
                tail -n 5 "$LOG_SYNC" | tr '\r' '\n' | tail -n 5
            fi
        fi
        ;;

    log)
        LATEST_LOG="$LOG_SYNC"
        if [ ! -f "$LATEST_LOG" ] || [ "$LOG_DRYRUN" -nt "$LOG_SYNC" ]; then
            LATEST_LOG="$LOG_DRYRUN"
        fi
        if [ -f "$LATEST_LOG" ]; then
            echo -e "${BLUE}[*] Menampilkan log live dari: $LATEST_LOG (Tekan Ctrl+C untuk keluar)${NC}"
            tail -f "$LATEST_LOG"
        else
            echo -e "${RED}[!] Belum ada log file rclone yang dibuat.${NC}"
        fi
        ;;

    stop)
        if is_running; then
            PID=$(get_pid)
            echo -e "${YELLOW}[*] Menghentikan proses rclone (PID: $PID)...${NC}"
            kill -15 "$PID" 2>/dev/null || true
            sleep 1
            if ps -p "$PID" > /dev/null 2>&1; then
                kill -9 "$PID" 2>/dev/null || true
            fi
            rm -f "$PID_FILE"
            echo -e "${GREEN}[✓] Proses rclone berhasil dihentikan.${NC}"
        else
            echo -e "${YELLOW}[-] Tidak ada proses rclone yang sedang berjalan.${NC}"
            rm -f "$PID_FILE"
        fi
        ;;

    *)
        usage
        ;;
esac
