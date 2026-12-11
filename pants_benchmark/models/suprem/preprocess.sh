#!/bin/bash
# SuPreM and Models Genesis (shared, done once): 1.5 mm cases with pancreas and lesion masks, in the layout SuPreM's loader reads
set -euo pipefail
python "$PB_ROOT/data/monai_cases.py" suprem
