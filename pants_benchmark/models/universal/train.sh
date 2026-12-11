#!/bin/bash
# Universal Model: the repository's train.py, not modified, with its Swin UNETR backbone and its own CLIP text encodings. PanTS is given
# as its pancreas task (template 10_07: pancreas, pancreas tumour). Arguments as in the README command (--num_samples 4). Different:
#   one GPU instead of 8; max_epoch 2000 -> 63 and warmup_epoch 100 -> 3, because one epoch has about 8,300 iterations instead of 262 per
#   GPU: the same number of optimiser steps (about 524,000).
set -euo pipefail
source "$PB_ROOT/lib/until_final.sh"
EPOCHS=63
W=$PB_WORK/3labels/universal; D=$PB_WORK/3labels/cases15/universal; CODE=$PB_THIRD/CLIP-Driven-Universal-Model
mkdir -p "$W/out/PanTS"; cd "$W"                                  # train.py writes to ./out/<log_name>
R=""; for f in $(ls -t out/PanTS/epoch_*.pth 2>/dev/null); do         # newest checkpoint that can be read; older ones are removed
  if [ -n "$R" ]; then rm -f "$f"; elif python -W ignore -c "import sys, torch; torch.load(sys.argv[1], map_location='cpu')" "$f" 2>/dev/null; then R="--resume $f"; fi
done
export MASTER_ADDR=127.0.0.1 MASTER_PORT=$((20000 + RANDOM % 20000)) WORLD_SIZE=1 RANK=0        # one GPU
until_final "$W/out/PanTS/epoch_$((EPOCHS - 1)).pth" python -W ignore "$CODE/train.py" --dist True --local_rank 0 \
  --backbone swinunetr --pretrain "$PB_WEIGHTS/swin_unetr.base_5000ep_f48_lr2e-4_pretrained.pt" --word_embedding "$CODE/pretrained_weights/txt_encoding.pth" \
  --data_root_path "$D/" --data_txt_path "$D/" --dataset_list PanTS --datasetkey 10_07 --log_name PanTS \
  --num_samples 4 --max_epoch $EPOCHS --warmup_epoch 3 --store_num 1 --num_workers $((PB_CPUS > 12 ? 10 : PB_CPUS - 2)) $R
