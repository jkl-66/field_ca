#!/bin/bash
# Universal Model: 1.5 mm cases in the layout of its MSD pancreas task (pancreas, pancreas tumour), in the form its loader reads
set -euo pipefail
python "$PB_ROOT/data/monai_cases.py" universal
