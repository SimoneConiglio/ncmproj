#!/usr/bin/env bash
# Render every chapter at 1080p30 (each in its own media folder, 4 at a time) and join them.
set -euo pipefail
cd "$(dirname "$0")"
MEDIA=${MEDIA:-media}
SCENES="C07_UseCase C03_Strategies C08_Errors C10_Nastran C02_Tie C06_Family C05_Correction C09_Convergence C01_Intro C04_Moment C07b_UseCaseFields"
mkdir -p logs
printf '%s\n' $SCENES | xargs -P "${JOBS:-4}" -I{} sh -c \
  "manim -qh --fps 30 --media_dir $MEDIA/{} full.py {} > logs/{}.log 2>&1 && echo '{} ok' || echo '{} FAILED'"
# voice cues (same timing as the render), then the voice track laid by mix.py
printf '%s\n' $SCENES | xargs -P "${JOBS:-4}" -I{} sh -c "manim -qh --fps 30 --dry_run full.py {} > logs/dry_{}.log 2>&1"
python mix.py
ffprobe -v error -show_entries format=duration -of csv=p=0 ncmproj_full.mp4
