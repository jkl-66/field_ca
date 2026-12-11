#!/bin/bash
# MedNeXt-L, kernel 3: complete training on PanTS. Run on a login node:  bash pants_benchmark/train/mednext.sh
# The repository's command mednextv1_train: 1 mm, AdamW 1e-3, 1000 epochs x 250 iterations, batch 2, from scratch. Labels: pancreas, lesion.
exec bash "$(dirname "$0")/../lib/launch.sh" mednext
