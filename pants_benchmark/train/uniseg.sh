#!/bin/bash
# UniSeg: complete fine-tuning on PanTS. Run on a login node:  bash pants_benchmark/train/uniseg.sh
# The repository's command nnUNet_train with UniSeg_Trainer_DS: released 11-task weights (downloaded automatically), SGD 0.01,
# 100 epochs x 250 iterations, patch 64x192x192, batch 2. Labels: pancreas, lesion.
exec bash "$(dirname "$0")/../lib/launch.sh" uniseg
