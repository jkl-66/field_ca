#!/bin/bash
# CLIP-Driven Universal Model: complete training on PanTS. Run on a login node:  bash pants_benchmark/train/universal.sh
# The repository's train.py with its pancreas / pancreas tumour template: Swin UNETR, CLIP text encoding, AdamW 1e-4, 96^3, 4 crops,
# HU [-175, 250], 524,000 iterations as in the original run.
exec bash "$(dirname "$0")/../lib/launch.sh" universal
