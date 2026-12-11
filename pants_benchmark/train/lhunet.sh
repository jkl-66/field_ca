#!/bin/bash
# LHU-Net: complete training on PanTS. Run on a login node:  bash pants_benchmark/train/lhunet.sh
# The repository's command nnUNetv2_train with lhunetSynapseTrainer: patch 64x128x128, batch 2, SGD 0.003, 1000 epochs x 250 iterations,
# from scratch. Labels: pancreas, lesion.
exec bash "$(dirname "$0")/../lib/launch.sh" lhunet
