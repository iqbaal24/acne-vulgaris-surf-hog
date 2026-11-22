#!/usr/bin/env bash
# Fetch the trained weights from the GitHub Release into ml/weights/.
# Usage: ./scripts/download_weights.sh [tag]
set -euo pipefail

TAG="${1:-v1.0}"
REPO="iqbaal24/acne-detector"   # adjust to the real repo
DEST="$(cd "$(dirname "$0")/.." && pwd)/ml/weights"
FILE="best.pt"

mkdir -p "$DEST"
echo "Downloading $FILE from $REPO@$TAG ..."
curl -fL --retry 3 -o "$DEST/$FILE" \
  "https://github.com/$REPO/releases/download/$TAG/$FILE"

echo "Saved to $DEST/$FILE"
ls -lh "$DEST/$FILE"
