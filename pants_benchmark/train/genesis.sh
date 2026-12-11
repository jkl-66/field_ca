#!/bin/bash
# Models Genesis: complete fine-tuning on PanTS. Run on a login node:  bash pants_benchmark/train/genesis.sh
# 3D U-Net with the released Genesis Chest CT weights (downloaded automatically), trained with the same group's train.py from SuPreM:
# AdamW 1e-3, 128x128x64, batch 2 x 2 crops, HU [-1000, 1000], 200 epochs. Labels: pancreas, lesion.
exec bash "$(dirname "$0")/../lib/launch.sh" genesis
