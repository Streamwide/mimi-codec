#!/bin/sh
# Download the streaming ONNX export of kyutai/mimi (CC-BY-4.0).
# Usage: scripts/fetch_models.sh [variant] [dest]
#   variant: streaming-8cb-fp16 (default, 212 MB), streaming-8cb,
#            streaming-16cb-fp16, streaming-16cb
set -eu
VARIANT=${1:-streaming-8cb-fp16}
DEST=${2:-models}
BASE=https://huggingface.co/BMekiker/mimi-onnx-streaming/resolve/main/$VARIANT
mkdir -p "$DEST"
for f in encoder_model.onnx decoder_model.onnx; do
  echo "fetching $VARIANT/$f"
  curl -fL --retry 3 -o "$DEST/$f" "$BASE/$f"
done
