#!/usr/bin/env bash
# ==============================================================================
# 🌟 S2S PEKALONGAN - SCRIPT MELANJUTKAN TRAINING PRECIP & PARAMETER LAIN
# ==============================================================================
# Script ini secara otomatis mendeteksi model yang sudah selesai dan
# melanjutkan proses training yang belum tuntas tanpa mengulang dari awal.
#
# Penggunaan:
#   ./resume_training.sh all           # Lanjutkan seluruh 8 parameter berurutan (Precip -> Wind)
#   ./resume_training.sh all --bg      # Jalankan di background (aman jika terminal ditutup)
#   ./resume_training.sh precip        # Lanjutkan HANYA Precip (ECMWF Step 8 s.d. 34)
#   ./resume_training.sh precip --bg   # Precip di background
#   ./resume_training.sh param Tavg    # Lanjutkan parameter tertentu (Tavg, Tmin, Tmax, dll)
#   ./resume_training.sh status        # Cek rekap model selesai & status GPU/proses
#   ./resume_training.sh monitor       # Live monitoring log secara real-time
#   ./resume_training.sh stop          # Hentikan proses training yang sedang aktif
# ==============================================================================

set -e

# Direktori Proyek
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SYSTEM_ROOT="$SCRIPT_DIR"
cd "$SYSTEM_ROOT"

# Konfigurasi Python Environment (Hormati $PYTHON_BIN atau Conda env aktif di HPC)
if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python" ]; then
        PYTHON_BIN="${CONDA_PREFIX}/bin/python"
    elif command -v python &> /dev/null; then
        PYTHON_BIN="$(command -v python)"
    else
        PYTHON_BIN="python3"
    fi
fi

# Konfigurasi Perlindungan Thermal GPU & Throttling
export S2S_GPU_THROTTLE_MS="${S2S_GPU_THROTTLE_MS:-40}"
export PYTHONUNBUFFERED=1
export S2S_TRAIN_EPOCHS="${S2S_TRAIN_EPOCHS:-1000}"

# Direktori Log
mkdir -p "$SYSTEM_ROOT/logs"
MASTER_LOG="$SYSTEM_ROOT/logs/nohup_training.log"

show_help() {
    echo "=============================================================================="
    echo "🌟 S2S PEKALONGAN - SCRIPT RESUME TRAINING PRECIP & PARAMETER LAIN"
    echo "=============================================================================="
    echo "Penggunaan:"
    echo "  $0 all              : Lanjutkan pelatihan 8 parameter secara sekuensial"
    echo "                        (Precip -> Tavg -> Tmin -> Tmax -> D2M -> RH -> SSRD -> Wind)"
    echo "  $0 all --bg         : Jalankan seluruh parameter di latar belakang (nohup/daemon)"
    echo "  $0 precip           : Lanjutkan hanya subsistem Precip (ECMWF Step 8 s.d. 34)"
    echo "  $0 precip --bg      : Jalankan subsistem Precip di latar belakang"
    echo "  $0 param <NAMA>     : Lanjutkan subsistem tertentu (contoh: $0 param Tavg)"
    echo "  $0 status           : Tampilkan tabel kemajuan 8 parameter & GPU saat ini"
    echo "  $0 monitor          : Pantau log pelatihan secara real-time (tail -f)"
    echo "  $0 stop             : Hentikan pelatihan aktif secara aman"
    echo "=============================================================================="
}

check_running_processes() {
    pgrep -f "python.*(train_pipeline|train_sequential|main\.py)" | grep -v "$$" || true
}

cmd_status() {
    "$PYTHON_BIN" "$SYSTEM_ROOT/check_training_status.py"
}

cmd_monitor() {
    # Cari log yang paling baru aktif
    PRECIP_LOG="$SYSTEM_ROOT/S2S_ModelTraining/S2S_Precip/MODEL/Model/pipeline_precip.log"
    MASTER_DL_LOG="$SYSTEM_ROOT/S2S_ModelTraining/logs/master_sequential_dl_training.log"
    MASTER_PIPE_LOG="$SYSTEM_ROOT/master_training_pipeline.log"

    TARGET_LOG="$MASTER_LOG"
    if [ -f "$PRECIP_LOG" ] && [ "$PRECIP_LOG" -nt "$TARGET_LOG" ]; then
        TARGET_LOG="$PRECIP_LOG"
    fi
    if [ -f "$MASTER_DL_LOG" ] && [ "$MASTER_DL_LOG" -nt "$TARGET_LOG" ]; then
        TARGET_LOG="$MASTER_DL_LOG"
    fi
    if [ -f "$MASTER_PIPE_LOG" ] && [ "$MASTER_PIPE_LOG" -nt "$TARGET_LOG" ]; then
        TARGET_LOG="$MASTER_PIPE_LOG"
    fi

    echo "[*] Memantau log: $TARGET_LOG (Tekan Ctrl+C untuk keluar)..."
    echo "------------------------------------------------------------------------------"
    tail -f -n 25 "$TARGET_LOG"
}

cmd_stop() {
    PIDS=$(check_running_processes)
    if [ -z "$PIDS" ]; then
        echo "[i] Tidak ada proses training yang sedang berjalan."
    else
        echo "[!] Menemukan proses training dengan PID: $PIDS"
        echo "[*] Mengirim sinyal terminasi SIGTERM..."
        kill -15 $PIDS 2>/dev/null || true
        sleep 2
        STILL_RUNNING=$(check_running_processes)
        if [ -n "$STILL_RUNNING" ]; then
            echo "[*] Memaksa terminasi SIGKILL..."
            kill -9 $STILL_RUNNING 2>/dev/null || true
        fi
        echo "[✓] Seluruh proses training berhasil dihentikan."
    fi
}

cmd_run_precip() {
    local IS_BG="$1"
    local SCRIPT="$SYSTEM_ROOT/S2S_ModelTraining/S2S_Precip/S2S_DL_Training/train_pipeline_precip.py"
    local SCRIPT_DIR="$(dirname "$SCRIPT")"

    if [ ! -f "$SCRIPT" ]; then
        echo "[!] Error: File script $SCRIPT tidak ditemukan!"
        exit 1
    fi

    PIDS=$(check_running_processes)
    if [ -n "$PIDS" ]; then
        echo "[!] Peringatan: Ada proses training lain yang sedang aktif (PID: $PIDS)."
        echo "    Gunakan '$0 stop' terlebih dahulu jika ingin merestart."
        exit 1
    fi

    echo "=============================================================================="
    echo "🚀 MELANJUTKAN TRAINING S2S PRECIP (ECMWF Step 8-34)"
    echo "=============================================================================="
    echo "Python       : $PYTHON_BIN"
    echo "Script       : $SCRIPT"
    echo "GPU Throttle : ${S2S_GPU_THROTTLE_MS} ms"
    echo "Max Epochs   : ${S2S_TRAIN_EPOCHS}"
    echo "Mode         : $([ "$IS_BG" = "bg" ] && echo "BACKGROUND (nohup)" || echo "FOREGROUND")"
    echo "=============================================================================="

    if [ "$IS_BG" = "bg" ]; then
        nohup "$PYTHON_BIN" "$SCRIPT" > "$MASTER_LOG" 2>&1 &
        BG_PID=$!
        echo "[✓] Training Precip berjalan di background!"
        echo "    PID         : $BG_PID"
        echo "    Output Log  : $MASTER_LOG"
        echo ""
        echo "Perintah berguna:"
        echo "  $0 monitor       -> Untuk melihat log langsung"
        echo "  $0 status        -> Untuk mengecek progres model selesai"
        echo "  $0 stop          -> Untuk menghentikan proses"
    else
        cd "$SCRIPT_DIR"
        "$PYTHON_BIN" "$SCRIPT"
    fi
}

cmd_run_all() {
    local IS_BG="$1"
    local SCRIPT="$SYSTEM_ROOT/train_pipeline_master_s2s.py"

    if [ ! -f "$SCRIPT" ]; then
        # Fallback ke train_sequential_s2s_master.py jika ada
        SCRIPT="$SYSTEM_ROOT/train_sequential_s2s_master.py"
    fi

    PIDS=$(check_running_processes)
    if [ -n "$PIDS" ]; then
        echo "[!] Peringatan: Ada proses training lain yang sedang aktif (PID: $PIDS)."
        echo "    Gunakan '$0 stop' terlebih dahulu jika ingin merestart."
        exit 1
    fi

    echo "=============================================================================="
    echo "🚀 MELANJUTKAN MASTER SEQUENTIAL TRAINING (8 PARAMETER)"
    echo "   Urutan: Precip -> Tavg -> Tmin -> Tmax -> D2M -> RH -> SSRD -> Wind"
    echo "=============================================================================="
    echo "Python       : $PYTHON_BIN"
    echo "Master Script: $SCRIPT"
    echo "GPU Throttle : ${S2S_GPU_THROTTLE_MS} ms"
    echo "Max Epochs   : ${S2S_TRAIN_EPOCHS}"
    echo "Mode         : $([ "$IS_BG" = "bg" ] && echo "BACKGROUND (nohup)" || echo "FOREGROUND")"
    echo "=============================================================================="

    if [ "$IS_BG" = "bg" ]; then
        nohup "$PYTHON_BIN" "$SCRIPT" > "$MASTER_LOG" 2>&1 &
        BG_PID=$!
        echo "[✓] Master Training berjalan di background!"
        echo "    PID         : $BG_PID"
        echo "    Output Log  : $MASTER_LOG"
        echo ""
        echo "Perintah berguna:"
        echo "  $0 monitor       -> Untuk melihat log langsung"
        echo "  $0 status        -> Untuk mengecek progres model selesai"
        echo "  $0 stop          -> Untuk menghentikan proses"
    else
        "$PYTHON_BIN" "$SCRIPT"
    fi
}

cmd_run_param() {
    local PARAM="$1"
    local IS_BG="$2"
    local SUB_NAME="S2S_${PARAM#S2S_}"
    local LOWER_VAR="$(echo "$PARAM" | tr '[:upper:]' '[:lower:]')"
    LOWER_VAR="${LOWER_VAR#s2s_}"

    local SCRIPT="$SYSTEM_ROOT/S2S_ModelTraining/$SUB_NAME/S2S_DL_Training/train_pipeline_${LOWER_VAR}.py"

    if [ ! -f "$SCRIPT" ]; then
        echo "[!] Error: Script tidak ditemukan di $SCRIPT"
        echo "    Pilihan parameter yang valid: Precip, Tavg, Tmin, Tmax, D2M, RH, SSRD, Wind"
        exit 1
    fi

    PIDS=$(check_running_processes)
    if [ -n "$PIDS" ]; then
        echo "[!] Peringatan: Ada proses training lain yang sedang aktif (PID: $PIDS)."
        exit 1
    fi

    echo "=============================================================================="
    echo "🚀 MELANJUTKAN TRAINING PARAMETER: $SUB_NAME"
    echo "=============================================================================="
    echo "Python : $PYTHON_BIN"
    echo "Script : $SCRIPT"
    echo "Mode   : $([ "$IS_BG" = "bg" ] && echo "BACKGROUND" || echo "FOREGROUND")"
    echo "=============================================================================="

    if [ "$IS_BG" = "bg" ]; then
        nohup "$PYTHON_BIN" "$SCRIPT" > "$MASTER_LOG" 2>&1 &
        echo "[✓] Pelatihan $SUB_NAME berjalan di background (PID: $!). Log: $MASTER_LOG"
    else
        cd "$(dirname "$SCRIPT")"
        "$PYTHON_BIN" "$SCRIPT"
    fi
}

# Main Dispatcher
ACTION="${1:-}"

case "$ACTION" in
    all)
        IS_BG=""
        if [ "${2:-}" = "--bg" ]; then IS_BG="bg"; fi
        cmd_run_all "$IS_BG"
        ;;
    precip)
        IS_BG=""
        if [ "${2:-}" = "--bg" ]; then IS_BG="bg"; fi
        cmd_run_precip "$IS_BG"
        ;;
    param)
        PARAM="${2:-}"
        if [ -z "$PARAM" ]; then
            echo "[!] Harap tentukan nama parameter! Contoh: $0 param Tavg"
            exit 1
        fi
        IS_BG=""
        if [ "${3:-}" = "--bg" ]; then IS_BG="bg"; fi
        cmd_run_param "$PARAM" "$IS_BG"
        ;;
    status)
        cmd_status
        ;;
    monitor)
        cmd_monitor
        ;;
    stop)
        cmd_stop
        ;;
    help|--help|-h|"")
        show_help
        ;;
    *)
        echo "[!] Perintah tidak dikenal: $ACTION"
        show_help
        exit 1
        ;;
esac
