#!/bin/bash
# PanTSMini on Hugging Face contains images only. Its labels are a separate public file (PanTS repository, download_PanTS_label.sh).
# Runs on the login node: downloads it (15.6 GB) into $PB_WORK/source, unless labels are already in the data folder.
set -euo pipefail
URL=https://www.cs.jhu.edu/~zongwei/dataset/PanTSMini_Label.tar.gz; S=$PB_WORK/source; F=$S/PanTSMini_Label.tar.gz; mkdir -p "$S"
[ -f "$S/labels/.done" ] && { echo "  labels: ready"; exit 0; }
for p in combined_labels.nii.gz PanTSMini_Label.tar.gz; do
  h=$(find -L "$PB_DATA_DIR" -maxdepth 5 -name "$p" -print -quit 2>/dev/null || true); [ -n "$h" ] && { echo "  labels: found in the data folder ($h)"; exit 0; }
done
N=$(curl -fsSIL --retry 3 "$URL" | tr -d '\r' | awk 'tolower($1) == "content-length:" {n = $2} END {print n}')
[ -n "$N" ] || { echo "the label file cannot be reached: $URL"; exit 1; }
[ "$(stat -c %s "$F" 2>/dev/null)" = "$N" ] && { echo "  labels: downloaded"; exit 0; }
echo "  labels: downloading $((N / 1000000000)) GB from $URL (an interrupted download is continued)"
curl -fL -sS --retry 10 --retry-delay 10 -C - -o "$F.part" "$URL"
[ "$(stat -c %s "$F.part")" = "$N" ] || { echo "the label file is incomplete; run the same script again"; exit 1; }
mv "$F.part" "$F"; echo "  labels: downloaded"
