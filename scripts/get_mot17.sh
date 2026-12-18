#!/usr/bin/env bash
# Downloads the MOT17 text files (detections and ground truth, no images, about
# 10 MB) into data/MOT17/train. Free; the data is not committed to git.
# Run from the repo root:  bash scripts/get_mot17.sh
set -euo pipefail

if [ -d data/MOT17/train ]; then
  echo "data/MOT17/train already exists"
else
  mkdir -p data/MOT17_download
  ZIP=data/MOT17_download/MOT17Labels.zip
  if [ ! -f "$ZIP" ]; then
    echo "Downloading MOT17 labels"
    if ! curl -fL --retry 3 -o "$ZIP" https://motchallenge.net/data/MOT17Labels.zip; then
      rm -f "$ZIP"
      echo
      echo "The download failed. Get the file by hand instead:"
      echo "  1. Open https://motchallenge.net/data/MOT17/ in a browser"
      echo "  2. Click 'Get files (no img) only' (about 10 MB)"
      echo "  3. Move the downloaded zip to $ZIP and run this script again"
      exit 1
    fi
  fi
  unzip -q -o "$ZIP" -d data/MOT17_download
  TRAIN="$(find data/MOT17_download -type d -name train | head -1)"
  if [ -z "$TRAIN" ]; then
    echo "No 'train' folder found inside the zip"; exit 1
  fi
  mkdir -p data/MOT17
  mv "$TRAIN" data/MOT17/train
fi
echo "Sequences with detections:  $(find data/MOT17/train -path '*/det/det.txt' | wc -l | tr -d ' ') (expected 21)"
echo "Sequences with ground truth: $(find data/MOT17/train -path '*/gt/gt.txt' | wc -l | tr -d ' ') (expected 21)"
