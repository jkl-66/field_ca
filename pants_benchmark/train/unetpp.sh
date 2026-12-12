#!/bin/bash
# UNet++: complete training on PanTS. Run on a login node:  bash pants_benchmark/train/unetpp.sh
# The repository's command nnUNet_train: SGD 0.01, 1000 epochs x 250 iterations, batch 2, from scratch. Labels: pancreas, lesion.
# The repository's own trainer nnUNetPlusPlusTrainerV2, unchanged (see models/unetpp/train.sh). GPU: one A800 (models/unetpp/job.conf).
exec bash "$(dirname "$0")/../lib/launch.sh" unetpp
