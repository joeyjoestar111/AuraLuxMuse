#!/usr/bin/env bash
# End-to-end LightMuse inference + XML export.
# Default: LAMP + SoftAlignment + TCN density model, restricted to show 'haoyang'.
#
# Unseen-stage mode (whole corpus + patching onto a target stage, Appendix D):
#   TARGET_STAGE=data/stages/haoyang.mvr SPLIT=test PREFERENCE=2,2,1,4 bash run.sh
#   add EXCLUDE_SHOWS=haoyang to drop the target stage's own cues from the corpus.
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON=${PYTHON:-python}
SHOW=${SHOW:-haoyang}
TAG=${TAG:-softalign}
SPLIT=${SPLIT:-test}
TARGET_STAGE=${TARGET_STAGE:-}

DECODE_ARGS=(
    --backbone tcn
    --count_method ceil --nms_radius 0 --smooth_kernel 1
    --k_factor 2.5 --max_events 300
    --density_scale 1.5 --auto_scale_percentile 80
    --device auto
)

if [ -n "$TARGET_STAGE" ]; then
    STAGE_NAME="$(basename "${TARGET_STAGE%.*}")"
    RUN_NAME=${RUN_NAME:-pamoe_softalign_${STAGE_NAME}_${SPLIT}}
    RUN_DIR="$SCRIPT_DIR/outputs/$RUN_NAME"
    "$PYTHON" "$SCRIPT_DIR/infer.py" \
        --use_pamoe --use_softalign --alignment_type soft \
        "${DECODE_ARGS[@]}" \
        --split "$SPLIT" \
        --preference "${PREFERENCE:-2,2,1,4}" \
        --target_stage "$TARGET_STAGE" \
        --exclude_shows ${EXCLUDE_SHOWS:-} \
        --run_name "$RUN_NAME"
else
    RUN_DIR="$SCRIPT_DIR/outputs/${TAG}_${SHOW}"
    "$PYTHON" "$SCRIPT_DIR/infer.py" \
        --use_softalign --alignment_type soft \
        "${DECODE_ARGS[@]}" \
        --restrict_show "$SHOW"
fi

"$PYTHON" "$SCRIPT_DIR/export_xml.py" \
    --run_dir "$RUN_DIR" \
    --audio_dir "$SCRIPT_DIR/data/$SPLIT/audio"
