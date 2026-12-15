#!/usr/bin/env bash
# Render every chapter at 1080p30 (each in its own media folder, 4 at a time) and join them.
set -euo pipefail
cd "$(dirname "$0")"
MEDIA=${MEDIA:-media}
SCENES="C07_UseCase C03_Strategies C08_Errors C10_Nastran C02_Tie C06_Family C05_Correction C09_Convergence C01_Intro C04_Moment C07b_UseCaseFields"
mkdir -p logs
printf '%s\n' $SCENES | xargs -P "${JOBS:-4}" -I{} sh -c \
  "manim -qh --fps 30 --media_dir $MEDIA/{} full.py {} > logs/{}.log 2>&1 && echo '{} ok' || echo '{} FAILED'"
: > list.txt
for s in C01_Intro C02_Tie C03_Strategies C04_Moment C05_Correction C06_Family C07_UseCase C07b_UseCaseFields \
         C08_Errors C09_Convergence C10_Nastran; do
  echo "file '$MEDIA/$s/videos/full/1080p30/$s.mp4'" >> list.txt
done
ffmpeg -loglevel error -y -f concat -safe 0 -i list.txt -c:v libx264 -crf 22 -preset medium -c:a aac -b:a 128k \
  -movflags +faststart ncmproj_full.mp4
ffprobe -v error -show_entries format=duration -of csv=p=0 ncmproj_full.mp4
