#!/bin/bash
# nnU-Net: complete training on PanTS. Run on a login node:  bash pants_benchmark/train/nnunet.sh
# Official PanTS recipe: ResEnc-M U-Net, 1 mm, patch 112x128x160, batch 2, SGD 0.01 (Nesterov 0.99, wd 3e-5, poly 0.9),
# Dice + BCE on the 28 official regions, pancreas-centred foreground patches, 1000 epochs x 250 iterations, from scratch.
exec bash "$(dirname "$0")/../lib/launch.sh" nnunet
