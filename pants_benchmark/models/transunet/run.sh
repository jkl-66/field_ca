#!/bin/bash
# TransUNet, 2D (Beckschen/TransUNet).                                        run.sh preprocess|train   (called by lib/launch.sh)
set -euo pipefail
ITERATIONS=14000        # the paper's training length for abdominal CT (Sec. 4.2; 150 epochs x 93 iterations in the code)
case $1 in
  preprocess) python "$PB_ROOT/models/transunet/slices.py" ;;
  train)      python -W ignore "$PB_ROOT/models/transunet/train.py" --iterations $ITERATIONS ;;
esac
