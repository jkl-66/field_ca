#!/bin/bash
# SuPreM: complete training on PanTS. Run on a login node:  bash pants_benchmark/train/suprem.sh
# Fine-tuning recipe of the paper: Swin UNETR with the released SuPreM weights (downloaded automatically), 1.5 mm, patch 96^3,
# batch 2, HU [-250, 250], AdamW 1e-4 (wd 1e-5), 20 epochs warm-up + cosine, Dice + CE, 200 epochs over the training set.
exec bash "$(dirname "$0")/../lib/launch.sh" suprem
