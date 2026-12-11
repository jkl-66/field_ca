#!/bin/bash
# UniSeg: complete training on PanTS. Run on a login node:  bash pants_benchmark/train/uniseg.sh
# The paper's protocol for a new dataset: fine-tuning of the released 11-task model (downloaded automatically), patch
# 64x192x192, batch 2, SGD 0.01 (Nesterov 0.99, wd 3e-5, poly 0.9), Dice + CE, 100 epochs x 250 iterations.
exec bash "$(dirname "$0")/../lib/launch.sh" uniseg
