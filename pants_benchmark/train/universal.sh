#!/bin/bash
# CLIP-Driven Universal Model: complete training on PanTS. Run on a login node:  bash pants_benchmark/train/universal.sh
# Settings of the repository: Swin UNETR (self-supervised weights, downloaded automatically) + CLIP text encoding of the 28 PanTS
# classes, 1.5 mm, 4 crops 96^3, HU [-175, 250], AdamW 1e-4 (wd 1e-5), 100 epochs warm-up + cosine, Dice + BCE, 2000 epochs of
# 262 iterations (the epoch length of the original run).
exec bash "$(dirname "$0")/../lib/launch.sh" universal
