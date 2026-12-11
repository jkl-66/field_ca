#!/bin/bash
# Models Genesis: complete training on PanTS. Run on a login node:  bash pants_benchmark/train/genesis.sh
# 3D U-Net with the released Genesis Chest CT weights (downloaded automatically), all layers fine-tuned; settings of the paper:
# HU [-1000, 1000], Dice loss, Adam 1e-3, plateau schedule and early stopping. Patch 128x128x64 (README of the repository).
exec bash "$(dirname "$0")/../lib/launch.sh" genesis
