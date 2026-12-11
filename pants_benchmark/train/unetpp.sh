#!/bin/bash
# UNet++: complete training on PanTS. Run on a login node:  bash pants_benchmark/train/unetpp.sh
# The repository's command nnUNet_train: SGD 0.01, 1000 epochs x 250 iterations, batch 2, from scratch. Labels: pancreas, lesion.
# The loss covers all outputs (added trainer file, see models/unetpp/train.sh); the repository's covers only the shallowest one.
exec bash "$(dirname "$0")/../lib/launch.sh" unetpp
