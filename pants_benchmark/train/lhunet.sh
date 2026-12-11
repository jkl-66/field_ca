#!/bin/bash
# LHU-Net: complete training on PanTS. Run on a login node:  bash pants_benchmark/train/lhunet.sh
# The authors' configuration for abdominal CT: patch 64x128x128, batch 2, SGD 0.003 (Nesterov 0.99, wd 3e-5, poly 0.9),
# Dice + CE 1:1, no deep supervision, no mixed precision, 1000 epochs x 250 iterations, from scratch.
exec bash "$(dirname "$0")/../lib/launch.sh" lhunet
