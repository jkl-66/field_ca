#!/bin/bash
# SuPreM: complete fine-tuning on PanTS. Run on a login node:  bash pants_benchmark/train/suprem.sh
# The authors' pancreatic tumour training (target_applications/pancreas_tumor_detection/train.py): Swin UNETR with the released SuPreM
# weights (downloaded automatically), AdamW 5e-4, 96^3, batch 2 x 2 crops, HU [-100, 200], 200 epochs. Labels: pancreas, lesion.
exec bash "$(dirname "$0")/../lib/launch.sh" suprem
