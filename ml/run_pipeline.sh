#!/bin/bash
# Detect players, associate tracks, track the field, solve the camera, project
# the players onto the field, and calibrate team colors from the boxes.
# Usage: ml/run_pipeline.sh <clip4|clip64|video path> <out_dir> [extra track_clip4 args]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${NFL_PYTHON:-$ROOT/.venv/bin/python}"
V4="$ROOT/data/input/Clip_4 Camera Swing and Distance Change Test.mp4"
V64="$ROOT/data/input/Clip 64.mov"

if [ "$#" -lt 2 ]; then
  echo "usage: ml/run_pipeline.sh <clip4|clip64|video path> <out_dir> [extra track_clip4 args]" >&2
  exit 2
fi
TARGET="$1"
OUT="$2"
shift 2

if [ "$TARGET" = "clip4" ]; then
  VIDEO="$V4"
elif [ "$TARGET" = "clip64" ]; then
  VIDEO="$V64"
else
  VIDEO="$TARGET"
fi

mkdir -p "$OUT"
MOTION="$OUT/player_boxes.motion.npy"
bash "$ROOT/ml/run_tracker.sh" "$TARGET" "$OUT/player_boxes.csv" "$MOTION"

cd "$ROOT"
export PYTHONUNBUFFERED=1
set -o pipefail

track_players() {
  "$PY" pipeline/track_clip4.py \
    --video "$VIDEO" \
    --out-dir "$OUT" \
    --player-boxes "$OUT/player_boxes.csv" \
    --camera-motion "$MOTION" \
    "$@" \
    | awk 'BEGIN { bad = 0 } /^FATAL/ { bad = 1 } { print; fflush() } END { exit bad }'
}

# The camera is solved from field.npz, and the final video needs the camera.
track_players --field-only "$@"
CAMERA_ARGS=()
if "$PY" -m camera_reconstruction \
  --video "$VIDEO" --field-cache "$OUT/field.npz" --out-dir "$OUT"; then
  CAMERA_ARGS=(--camera-pose "$OUT/camera_pose.json")
else
  echo "WARNING: no camera solve for this clip; writing the two-panel video." >&2
fi
track_players ${CAMERA_ARGS[@]+"${CAMERA_ARGS[@]}"} "$@"
