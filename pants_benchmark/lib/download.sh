#!/bin/bash
# download.sh FILE BYTES URL   -> $PB_WEIGHTS/FILE, checked by size
set -euo pipefail
f="$PB_WEIGHTS/$1"; [ "$(stat -c %s "$f" 2>/dev/null)" = "$2" ] && { echo "  $1: ready"; exit 0; }
curl -fL -sS --retry 5 --retry-delay 5 -C - -o "$f.part" "$3" || { rm -f "$f.part"; curl -fL -sS --retry 5 -o "$f.part" "$3"; }
[ "$(stat -c %s "$f.part")" = "$2" ] || { echo "$1: wrong size after download from $3"; rm -f "$f.part"; exit 1; }
mv "$f.part" "$f"; echo "  $1: downloaded"
