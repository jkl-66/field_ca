#!/bin/bash
# UniSeg pre-trained on 11 tasks (link of the UniSeg README)
set -euo pipefail
f=$PB_WEIGHTS/UniSeg.model; [ "$(stat -c %s "$f" 2>/dev/null)" = 257175607 ] && { echo "  UniSeg.model: ready"; exit 0; }
"$PB_WORK/envs/uniseg/bin/python" -m gdown -q -O "$f.part" 1Ldgd5Ebc8VQrvGIpIgzUG2PTSDPUpEQJ && mv "$f.part" "$f"
[ "$(stat -c %s "$f")" = 257175607 ] || { echo "UniSeg.model has the wrong size"; exit 1; }; echo "  UniSeg.model: downloaded"
