#!/bin/bash
# 3D TransUNet: complete training on PanTS. Run on a login node:  bash pants_benchmark/train/transunet3d.sh
# Decoder-only model, the authors' choice for tumours, with the pancreas settings of the paper (Table I): AdamW 3e-4, warm-up and
# cosine, batch 2, ONE GPU, 20 queries. Labels: background, pancreas, lesion. 1000 epochs x 250 iterations (= 125 epochs on 8 GPUs).
exec bash "$(dirname "$0")/../lib/launch.sh" transunet3d
