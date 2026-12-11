#!/bin/bash
# MedNeXt-L (kernel 3): complete training on PanTS. Run on a login node:  bash pants_benchmark/train/mednext.sh
# Settings of the paper: 1 mm, patch 128^3, batch 2, AdamW 1e-3 (wd 3e-5, poly 0.9), Dice + CE with deep supervision,
# 1000 epochs x 250 iterations, from scratch.
exec bash "$(dirname "$0")/../lib/launch.sh" mednext
