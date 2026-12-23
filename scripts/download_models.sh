#!/usr/bin/env bash
set -euo pipefail

DEST="${1:-./models}"
WITH_SFACE="${2:-}"
mkdir -p "$DEST"

echo "[1/2] Downloading YuNet (MIT, ~228 KB)..."
curl -fL -o "$DEST/face_detection_yunet_2023mar.onnx" \
  "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"

echo "[2/2] Downloading fal/AuraFace-v1 (Apache-2.0, ~249 MB)..."
curl -fL -o "$DEST/auraface_glintr100.onnx" \
  "https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx"

if [[ "$WITH_SFACE" == "--with-sface" ]]; then
  echo "[+] Downloading optional SFace (Apache-2.0, ~37 MB, 128-d for CPU)..."
  curl -fL -o "$DEST/face_recognition_sface_2021dec.onnx" \
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
fi

echo "Done! Models saved to $DEST:"
ls -lh "$DEST"/*.onnx
