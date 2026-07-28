#!/usr/bin/env bash
# Fetch the YOLO11m licence-plate weights (77 MB, ONNX) into models/.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p models

URL="https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1m.onnx"

curl -L --fail -o models/license-plate-v1m.onnx "$URL"
echo "saved to models/license-plate-v1m.onnx"
