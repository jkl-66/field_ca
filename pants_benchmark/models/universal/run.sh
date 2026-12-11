#!/bin/bash
# run.sh preprocess|train   (called by lib/launch.sh; code shared by suprem, genesis and universal in models/_monai)
set -euo pipefail
case $1 in
  preprocess) python "$PB_ROOT/models/_monai/preprocess.py" ;;
  train)      python "$PB_ROOT/models/_monai/train.py" universal ;;
esac
