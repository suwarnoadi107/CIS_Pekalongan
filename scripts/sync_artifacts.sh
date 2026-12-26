#!/usr/bin/env bash
# ==============================================================================
# CIS_PEKALONGAN — External Dataset & Model Artifact Sync (rclone)
# Mengunduh (pull) atau mengunggah (push) bobot model & dataset besar yang
# dikecualikan dari repositori GitHub.
#
# Prasyarat:
#   1. Instalasi `rclone` dan konfigurasi remote (`rclone config`)
#   2. Setel `ARTIFACT_REMOTE` pada `.env` di root atau variabel lingkungan,
#      contoh: export ARTIFACT_REMOTE="cis_storage:CIS_Pekalongan_Artifacts"
#
# Penggunaan:
#   bash scripts/sync_artifacts.sh pull --tier operational [--dry-run]
#   bash scripts/sync_artifacts.sh pull --tier full [--dry-run]
#   bash scripts/sync_artifacts.sh push --tier operational [--dry-run]
#   bash scripts/sync_artifacts.sh push --tier full [--dry-run]
# ==============================================================================
set -euo pipefail

CIS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Muat ARTIFACT_REMOTE dari root .env jika belum disetel di environment
if [ -z "${ARTIFACT_REMOTE:-}" ] && [ -f "$CIS_ROOT/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "$CIS_ROOT/.env"
    set +a
fi

ACTION="${1:-}"
shift || true

TIER="operational"
DRY_RUN=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tier)
            TIER="${2:-operational}"
            shift 2
            ;;
        --dry-run)
            DRY_RUN="--dry-run"
            shift
            ;;
        *)
            echo "[ERROR] Argumen tidak dikenal: $1" >&2
            exit 1
            ;;
    esac
done

usage() {
    echo "Penggunaan: $0 {pull|push} [--tier operational|full] [--dry-run]"
    echo ""
    echo "  pull              : Unduh model/dataset dari ARTIFACT_REMOTE ke lokal"
    echo "  push              : Unggah model/dataset dari lokal ke ARTIFACT_REMOTE"
    echo "  --tier operational: Hanya model inferensi harian + ground truth master (~3-5 GB)"
    echo "  --tier full       : Model operasional + dataset retraining (~10-20 GB, skip DataLoader/*.pt)"
    echo "  --dry-run         : Simulasi tanpa mentransfer file"
    exit 1
}

if [[ "$ACTION" != "pull" && "$ACTION" != "push" ]]; then
    usage
fi

if [[ "$TIER" != "operational" && "$TIER" != "full" ]]; then
    echo "[ERROR] --tier harus 'operational' atau 'full'" >&2
    exit 1
fi

if ! command -v rclone >/dev/null 2>&1; then
    echo "[ERROR] 'rclone' tidak ditemukan. Instal rclone terlebih dahulu: https://rclone.org/install/" >&2
    exit 1
fi

if [ -z "${ARTIFACT_REMOTE:-}" ] || [[ "$ARTIFACT_REMOTE" == *"<"* ]]; then
    echo "[ERROR] Variabel ARTIFACT_REMOTE belum dikonfigurasi!" >&2
    echo "Setel di $CIS_ROOT/.env atau jalankan:" >&2
    echo "  export ARTIFACT_REMOTE=\"nama_remote:path/CIS_Pekalongan_Artifacts\"" >&2
    exit 1
fi

# Daftar path Tier 1 (Operational Inference)
OPERATIONAL_PATHS=(
    "AWQM_SYSTEM/AWQM_NOWCAST/NOWCAST_MODEL"
    "AWQM_SYSTEM/AWQM_NOWCAST/CORRECTION_MODEL"
    "AWQM_FORECAST_SYSTEM/AWQM_FORECAST/FORECAST_MODEL"
    "AWQM_FORECAST_SYSTEM/AWQM_FORECAST/CORRECTION_MODEL"
    "AWQM_S2S_SYSTEM/models/response_models"
    "S2S-PKLG/S2S_System/S2S_DataTraining/Ground_Truth"
    "S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_D2M/MODEL/Model"
    "S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_D2M/MODEL/MeanStd"
    "S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_Precip/MODEL/Model"
    "S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_Precip/MODEL/MeanStd"
    "S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_RH/MODEL/Model"
    "S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_RH/MODEL/MeanStd"
    "S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_SSRD/MODEL/Model"
    "S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_SSRD/MODEL/MeanStd"
    "S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_Tavg/MODEL/Model"
    "S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_Tavg/MODEL/MeanStd"
    "S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_Tmax/MODEL/Model"
    "S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_Tmax/MODEL/MeanStd"
    "S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_Tmin/MODEL/Model"
    "S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_Tmin/MODEL/MeanStd"
    "S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_Wind/MODEL/Model"
    "S2S-PKLG/S2S_System/S2S_ModelTraining/S2S_Wind/MODEL/MeanStd"
)

# Daftar path tambahan Tier 2 (Training Datasets)
TRAINING_PATHS=(
    "S2S-PKLG/S2S_System/S2S_DataTraining/Topography"
    "S2S-PKLG/S2S_System/S2S_DataTraining/Dataset_V0"
    "S2S-PKLG/S2S_System/S2S_DataTraining/GCM_S2S"
    "S2S-PKLG/S2S_System/S2S_DataTraining/Reanalysis"
    "S2S-PKLG/S2S_System/S2S_DataTraining/Observations"
    "AWQM_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/_1_DATA_QC/CLEAN_DATASET"
    "AWQM_FORECAST_SYSTEM/AWQM_MODEL_TRAINING_AUTOMATIC/_1_DATA_QC/CLEAN_DATASET"
)

TARGET_PATHS=("${OPERATIONAL_PATHS[@]}")
if [ "$TIER" = "full" ]; then
    TARGET_PATHS+=("${TRAINING_PATHS[@]}")
fi

RCLONE_COMMON_OPTS=(
    "--progress"
    "--transfers=4"
    "--checkers=8"
    "--exclude" "**/DataLoader/**"
    "--exclude" "*.pt"
    "--exclude" ".env"
    "--exclude" ".env.*"
    "--exclude" "**/__pycache__/**"
    "--exclude" "**/*.log"
    "--exclude" ".git/**"
)
if [ -n "$DRY_RUN" ]; then
    RCLONE_COMMON_OPTS+=("$DRY_RUN")
fi

echo "=============================================================================="
echo " CIS_PEKALONGAN ARTIFACT SYNC | Action: $ACTION | Tier: $TIER ${DRY_RUN:+(DRY-RUN)}"
echo " Remote: $ARTIFACT_REMOTE"
echo "=============================================================================="

for rel in "${TARGET_PATHS[@]}"; do
    local_dir="$CIS_ROOT/$rel"
    remote_dir="${ARTIFACT_REMOTE%/}/$rel"
    echo ""
    echo ">>> [$ACTION] $rel"
    if [ "$ACTION" = "pull" ]; then
        mkdir -p "$local_dir"
        rclone copy "$remote_dir" "$local_dir" "${RCLONE_COMMON_OPTS[@]}" || echo "[WARN] Gagal/kosong di remote: $rel"
    else
        if [ -d "$local_dir" ]; then
            rclone copy "$local_dir" "$remote_dir" "${RCLONE_COMMON_OPTS[@]}"
        else
            echo "[SKIP] Direktori lokal tidak ditemukan: $rel"
        fi
    fi
done

if [ "$ACTION" = "pull" ] && [ -z "$DRY_RUN" ] && [ -f "$CIS_ROOT/fix_symlinks_p2.sh" ]; then
    echo ""
    echo "=== Menjalankan perbaikan symlink relatif pasca-pull (fix_symlinks_p2.sh) ==="
    bash "$CIS_ROOT/fix_symlinks_p2.sh"
fi

echo ""
echo "[DONE] Sinkronisasi artefak ($ACTION / $TIER) selesai."
