#!/bin/bash
# UNet++: complete training on PanTS. Run on a login node:  bash pants_benchmark/train/unetpp.sh
# Settings of the official repository (3D UNet++ on nnU-Net v1): patch and batch from its planner, SGD 0.01 (Nesterov 0.99,
# wd 3e-5, poly 0.9), Dice + CE with deep supervision on all heads, 1000 epochs x 250 iterations, from scratch.
exec bash "$(dirname "$0")/../lib/launch.sh" unetpp
