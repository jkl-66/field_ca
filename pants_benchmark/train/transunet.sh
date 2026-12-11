#!/bin/bash
# TransUNet (2D): complete training on PanTS. Run on a login node:  bash pants_benchmark/train/transunet.sh
# Settings of the paper: R50-ViT-B_16 with ImageNet-21k weights (downloaded automatically), axial slices 224x224, batch 24,
# HU [-125, 275], SGD 0.01 (momentum 0.9, wd 1e-4, poly 0.9), 0.5 CE + 0.5 Dice, 14,000 iterations.
exec bash "$(dirname "$0")/../lib/launch.sh" transunet
