#!/usr/bin/env bash
set -euo pipefail

CIS_ROOT="${CIS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
S2S_DIR="$CIS_ROOT/S2S-PKLG/S2S_System"

find_broken() {
    find "$CIS_ROOT" -maxdepth 9 \
        \( -name ".venv" -o -name ".venv_linux" -o -name "nowcast_py" -o -name "s2sclimpklgdev" \) -prune \
        -o -xtype l -print 2>/dev/null || true
}

echo "=== 1. Diagnostik Broken Symlinks Sebelum Perbaikan ==="
find_broken | awk -F/ 'OFS="/"{$NF=""; print}' | sort | uniq -c | sort -rn || true

echo ""
echo "=== 2. Sampel 10 Broken Symlinks ==="
(
    set +o pipefail
    find_broken | head -n 10 | while IFS= read -r p; do
        ls -ld "$p" 2>/dev/null || true
    done
) || true

echo ""
echo "=== 3. Perbaikan Symlink S2S & Log AWQM ==="
cd "$S2S_DIR"

# 3a. Master NetCDF
if [ -f "S2S_DataTraining/Ground_Truth/pekalongan_climate_1km.nc" ]; then
    ln -sfn "S2S_DataTraining/Ground_Truth/pekalongan_climate_1km.nc" "pekalongan_climate_1km.nc"
fi

# 3b. 8 symlink S2S_Ops + 816 Predict/Model/*.pth + 724 Last_Version/Model/*.pth
for VAR in D2M Precip RH SSRD Tavg Tmax Tmin Wind; do
    TR_DIR="S2S_ModelTraining/S2S_${VAR}"
    PR_DIR="S2S_Operational/Predict/${VAR}"

    if [ -d "$TR_DIR" ] && [ -d "$PR_DIR" ]; then
        rm -rf "${TR_DIR}/S2S_Ops"
        ln -sfn "../../${PR_DIR}" "${TR_DIR}/S2S_Ops"
    fi

    MODEL_LINK_DIR="${PR_DIR}/GCM_S2S_Downscale/Model"
    MODEL_SRC_DIR="${TR_DIR}/MODEL/Model"
    if [ -d "$MODEL_LINK_DIR" ] && [ -d "$MODEL_SRC_DIR" ]; then
        for f in "$MODEL_SRC_DIR"/*.pth; do
            [ -e "$f" ] || continue
            fname="$(basename "$f")"
            ln -sfn "../../../../../${MODEL_SRC_DIR}/${fname}" "${MODEL_LINK_DIR}/${fname}"
        done
    fi

    LAST_VER_DIR="${TR_DIR}/MODEL/Last_Version/Model"
    if [ -d "$LAST_VER_DIR" ] && [ -d "$MODEL_SRC_DIR" ]; then
        for f in "$LAST_VER_DIR"/*.pth; do
            [ -L "$f" ] || continue
            target_base="$(basename "$(readlink "$f")")"
            if [ -e "${MODEL_SRC_DIR}/${target_base}" ]; then
                ln -sfn "../../Model/${target_base}" "$f"
            fi
        done
    fi
done

# 3c. 2 symlink log AWQM
if [ -f "$CIS_ROOT/AWQM_SYSTEM/logs/training_nowcast_20261015_190845.log" ]; then
    ln -sfn "training_nowcast_20261015_190845.log" "$CIS_ROOT/AWQM_SYSTEM/logs/training_nowcast_latest.log"
fi
if [ -f "$CIS_ROOT/AWQM_FORECAST_SYSTEM/logs/training_forecast_20261012_221232.log" ]; then
    ln -sfn "training_forecast_20261012_221232.log" "$CIS_ROOT/AWQM_FORECAST_SYSTEM/logs/training_forecast_latest.log"
fi

echo ""
echo "=== 4. Verifikasi Akhir ==="
BROKEN_COUNT=$(find_broken | wc -l)
echo "Jumlah broken symlinks tersisa: $BROKEN_COUNT (Target: 0)"

if [ "$BROKEN_COUNT" -gt 0 ]; then
    echo "--- Sisa broken symlinks per folder ---"
    find_broken | awk -F/ 'OFS="/"{$NF=""; print}' | sort | uniq -c | sort -rn
fi
