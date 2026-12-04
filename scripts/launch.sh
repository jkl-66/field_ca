#!/bin/bash
# One-click launch (see README "Run"). Everything site-specific comes from the site yaml.
#   bash scripts/launch.sh --site configs/site.yaml --config configs/categories_2k.yaml --out RUN_DIR [--pilot] [--finetune]
#   bash scripts/launch.sh --site configs/site.yaml --out RUN_DIR --finetune-only --synthetic DATASET_DIR
#   bash scripts/launch.sh --site configs/site.yaml --out RUN_DIR --calibrate
# Preflight runs first, on the login node, and exits non-zero (nothing submitted) if any input is missing or wrong.
# Re-running the same command resumes. Progress: bash scripts/status.sh RUN_DIR
set -euo pipefail
cd "$(dirname "$0")/.."
SITE=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do [ "${args[$i]}" = "--site" ] && SITE="${args[$((i + 1))]:-}"; done
[ -n "$SITE" ] || { echo "usage: bash scripts/launch.sh --site SITE.yaml --out RUN_DIR [--config C] [--pilot] [--finetune] ..." >&2; exit 2; }
[ -f "$SITE" ] || { echo "site yaml not found: $SITE (copy configs/site.example.yaml)" >&2; exit 2; }
# python and environment activation from the site yaml (keys: python, env_activate)
ACT=$(sed -n 's/^env_activate:[[:space:]]*//p' "$SITE" | head -1 | sed 's/^["'\'']//; s/["'\'']$//')
PY=$(sed -n 's/^python:[[:space:]]*//p' "$SITE" | head -1 | sed 's/[[:space:]]*#.*$//; s/^["'\'']//; s/["'\'']$//')
[ -n "$ACT" ] && eval "$ACT"
exec "${PY:-python3}" -B -u scripts/launch.py "$@"
