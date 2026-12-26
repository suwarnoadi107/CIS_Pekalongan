#!/bin/bash
# ==============================================================================
# Script: resume_training.sh
# Project: AWQM Daily Forecast System (10-Day Lead Time)
# Description: Script praktis untuk menjalankan / melanjutkan training model ML,
#              dengan dukungan penuh eksekusi di latar belakang (background/nohup),
#              pemantauan log real-time, manajemen proses (PID), dan checkpoint recovery.
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p "$SCRIPT_DIR/logs"

PID_FILE="$SCRIPT_DIR/logs/forecast_training.pid"
LATEST_LOG_LINK="$SCRIPT_DIR/logs/training_forecast_latest.log"

if [ -z "${PYTHON_BIN:-}" ]; then
    if command -v python &> /dev/null; then
        PYTHON_BIN="$(command -v python)"
    elif command -v python3 &> /dev/null; then
        PYTHON_BIN="$(command -v python3)"
    else
        PYTHON_BIN="python3"
    fi
fi

# ------------------------------------------------------------------------------
# Fungsi Pembantu Manajemen Proses & Log
# ------------------------------------------------------------------------------
is_running() {
    if [ -f "$PID_FILE" ]; then
        local pid
        pid=$(cat "$PID_FILE" 2>/dev/null || echo "")
        if [ -n "$pid" ] && ps -p "$pid" > /dev/null 2>&1; then
            echo "$pid"
            return 0
        fi
    fi
    # Cek alternatif via process list
    local proc_pid
    proc_pid=$(pgrep -f "AWQM_FORECAST_SYSTEM.*master_orchestrator.py" | head -n 1 || echo "")
    if [ -n "$proc_pid" ]; then
        echo "$proc_pid" > "$PID_FILE"
        echo "$proc_pid"
        return 0
    fi
    return 1
}

check_status() {
    echo "================================================================================"
    echo "🔍 STATUS TRAINING AWQM_FORECAST_SYSTEM DI LATAR BELAKANG"
    echo "================================================================================"
    local active_pid
    if active_pid=$(is_running); then
        echo "Status           : 🟢 BERJALAN (RUNNING)"
        echo "PID              : $active_pid"
        echo "Waktu Aktif/CPU  : $(ps -p "$active_pid" -o etime=,pcpu=,pmem= 2>/dev/null | awk '{print "Durasi "$1" | CPU "$2"% | RAM "$3"%"}')"
        if [ -L "$LATEST_LOG_LINK" ] || [ -f "$LATEST_LOG_LINK" ]; then
            echo "File Log         : $(readlink -f "$LATEST_LOG_LINK" 2>/dev/null || echo "$LATEST_LOG_LINK")"
            echo "--------------------------------------------------------------------------------"
            echo "10 Baris Log Terakhir:"
            tail -n 10 "$LATEST_LOG_LINK" 2>/dev/null || echo "Log belum terisi..."
        fi
        echo "--------------------------------------------------------------------------------"
        echo "Tips: Untuk memantau live, jalankan: ./resume_training.sh --tail"
        echo "      Untuk menghentikan proses, jalankan: ./resume_training.sh --stop"
    else
        echo "Status           : ⚪ TIDAK ADA PROSES AKTIF"
        if [ -L "$LATEST_LOG_LINK" ] || [ -f "$LATEST_LOG_LINK" ]; then
            echo "File Log Terakhir: $(readlink -f "$LATEST_LOG_LINK" 2>/dev/null || echo "$LATEST_LOG_LINK")"
            echo "5 Baris Terakhir:"
            tail -n 5 "$LATEST_LOG_LINK" 2>/dev/null || true
        fi
    fi
    echo "================================================================================"
}

stop_process() {
    echo "================================================================================"
    echo "🛑 MENGHENTIKAN PROSES TRAINING AWQM_FORECAST_SYSTEM"
    echo "================================================================================"
    local active_pid
    if active_pid=$(is_running); then
        echo "Mengirim sinyal SIGTERM ke PID $active_pid..."
        kill "$active_pid" 2>/dev/null || true
        sleep 2
        if ps -p "$active_pid" > /dev/null 2>&1; then
            echo "Proses masih berjalan, mengirim SIGKILL ke PID $active_pid..."
            kill -9 "$active_pid" 2>/dev/null || true
        fi
        rm -f "$PID_FILE"
        echo "✓ Proses training (PID $active_pid) berhasil dihentikan."
        echo "Catatan: Progress tersimpan aman di checkpoint CSV. Anda dapat melanjutkannya kapan saja."
    else
        echo "Tidak ada proses training yang sedang berjalan."
        rm -f "$PID_FILE"
    fi
    echo "================================================================================"
}

tail_log() {
    if [ -f "$LATEST_LOG_LINK" ] || [ -L "$LATEST_LOG_LINK" ]; then
        echo "Memantau log real-time: $(readlink -f "$LATEST_LOG_LINK" 2>/dev/null || echo "$LATEST_LOG_LINK")"
        echo "(Tekan Ctrl+C untuk keluar; proses di latar belakang akan TETAP BERJALAN)"
        echo "--------------------------------------------------------------------------------"
        tail -f "$LATEST_LOG_LINK"
    else
        echo "Belum ada berkas log yang ditemukan di $SCRIPT_DIR/logs/"
    fi
}

run_task() {
    local run_mode="$1" # "bg" atau "fg"
    shift
    local cmd_args=("$@")

    if [ "$run_mode" == "bg" ]; then
        local active_pid
        if active_pid=$(is_running); then
            echo "[!] Peringatan: Proses training sudah berjalan di latar belakang dengan PID $active_pid!"
            echo "    Gunakan './resume_training.sh --status' untuk cek status atau '--tail' untuk pantau log."
            exit 1
        fi

        local timestamp
        timestamp=$(date +"%Y%m%d_%H%M%S")
        local log_file="$SCRIPT_DIR/logs/training_forecast_${timestamp}.log"

        echo "[LAUNCH] Menjalankan di LATAR BELAKANG (background / nohup)..."
        nohup $PYTHON_BIN "$SCRIPT_DIR/master_orchestrator.py" "${cmd_args[@]}" > "$log_file" 2>&1 &
        local new_pid=$!
        echo "$new_pid" > "$PID_FILE"
        ln -sf "$log_file" "$LATEST_LOG_LINK"

        echo ""
        echo "================================================================================"
        echo "🎉 PROSES TRAINING BERHASIL DILUNCURKAN DI LATAR BELAKANG!"
        echo "================================================================================"
        echo "  • PID Proses     : $new_pid"
        echo "  • Target Tahap   : ${cmd_args[*]}"
        echo "  • Berkas Log     : $log_file"
        echo "  • Link Terkini   : $LATEST_LOG_LINK"
        echo "--------------------------------------------------------------------------------"
        echo "💡 Panduan Pengelolaan:"
        echo "  - Pantau live    : ./resume_training.sh --tail  (atau tail -f $log_file)"
        echo "  - Cek status     : ./resume_training.sh --status"
        echo "  - Hentikan proses: ./resume_training.sh --stop"
        echo "================================================================================"

        if [ -t 0 ]; then
            read -p "Apakah Anda ingin langsung memantau log sekarang? [Y/n]: " WANT_TAIL
            WANT_TAIL=${WANT_TAIL:-Y}
            if [[ "$WANT_TAIL" =~ ^[Yy]$ ]]; then
                echo ""
                echo "(Tekan Ctrl+C untuk keluar pantauan kapan saja tanpa mematikan training)"
                echo "--------------------------------------------------------------------------------"
                tail -f "$log_file"
            fi
        fi
    else
        echo "[RUN] Menjalankan di FOREGROUND (terminal aktif)..."
        $PYTHON_BIN "$SCRIPT_DIR/master_orchestrator.py" "${cmd_args[@]}"
    fi
}

# ------------------------------------------------------------------------------
# Parsing CLI Flags Cepat
# ------------------------------------------------------------------------------
case "$1" in
    --status|-s)
        check_status
        exit 0
        ;;
    --stop|-k)
        stop_process
        exit 0
        ;;
    --tail|-t|--log)
        tail_log
        exit 0
        ;;
    --bg|--background|-d)
        shift
        if [ $# -eq 0 ]; then
            run_task "bg" --stage 2,3,4
        else
            run_task "bg" "$@"
        fi
        exit 0
        ;;
    --fg|--foreground)
        shift
        if [ $# -eq 0 ]; then
            run_task "fg" --stage 2,3,4
        else
            run_task "fg" "$@"
        fi
        exit 0
        ;;
esac

# ------------------------------------------------------------------------------
# Menu Interaktif Jika Tanpa Parameter
# ------------------------------------------------------------------------------
if [ $# -eq 0 ]; then
    echo "================================================================================"
    echo "🌊 AWQM DAILY FORECAST SYSTEM - RESUME & BACKGROUND TRAINING RUNNER"
    echo "================================================================================"
    echo "Direktori Kerja : $SCRIPT_DIR"
    echo "Python Exec     : $PYTHON_BIN"
    echo "Lead Time Target: 10 Hari (t+1 .. t+10)"
    echo "--------------------------------------------------------------------------------"
    local_pid=$(is_running || true)
    if [ -n "$local_pid" ]; then
        echo "Status Saat Ini : 🟢 PROSES LATAR BELAKANG AKTIF (PID: $local_pid)"
    else
        echo "Status Saat Ini : ⚪ Tidak ada proses latar belakang"
    fi
    echo "================================================================================"
    echo ""
    echo "Pilihan Tindakan:"
    echo "  1) Melanjutkan Training Lengkap (Stage 2 -> 3 -> 4) untuk Semua Stasiun"
    echo "  2) Melanjutkan Training + Koreksi Bias (Stage 2 -> 3 -> 4 -> 5)"
    echo "  3) Hanya Jalankan Training ML (Stage 3)"
    echo "  4) Training Spesifik Stasiun AWQ1 (Stage 2 -> 3 -> 4)"
    echo "  5) Training Spesifik Stasiun AWQ2 (Stage 2 -> 3 -> 4)"
    echo "  6) Training Spesifik Stasiun AWQ3 (Stage 2 -> 3 -> 4)"
    echo "  7) [STATUS] Cek Status Proses di Latar Belakang"
    echo "  8) [LOG] Pantau Log Terkini (tail -f)"
    echo "  9) [STOP] Hentikan Proses Training yang Sedang Berjalan"
    echo "  10) Keluar"
    echo ""
    read -p "Pilih opsi [1-10] (default 1): " OPTION
    OPTION=${OPTION:-1}

    case "$OPTION" in
        1) ARGS=(--stage 2,3,4) ;;
        2) ARGS=(--stage 2,3,4,5) ;;
        3) ARGS=(--stage 3) ;;
        4) ARGS=(--stage 2,3,4 --station AWQ1) ;;
        5) ARGS=(--stage 2,3,4 --station AWQ2) ;;
        6) ARGS=(--stage 2,3,4 --station AWQ3) ;;
        7) check_status; exit 0 ;;
        8) tail_log; exit 0 ;;
        9) stop_process; exit 0 ;;
        10) echo "Dibatalkan."; exit 0 ;;
        *) echo "[!] Pilihan tidak valid. Menggunakan default: Stage 2,3,4"; ARGS=(--stage 2,3,4) ;;
    esac

    echo ""
    read -p "Jalankan di latar belakang (background / nohup)? [Y/n]: " BG_CHOICE
    BG_CHOICE=${BG_CHOICE:-Y}

    if [[ "$BG_CHOICE" =~ ^[Yy]$ ]]; then
        run_task "bg" "${ARGS[@]}"
    else
        run_task "fg" "${ARGS[@]}"
    fi
else
    # Meneruskan seluruh parameter CLI yang diberikan
    # Default eksekusi latar belakang jika ada flag --bg
    run_task "fg" "$@"
fi
