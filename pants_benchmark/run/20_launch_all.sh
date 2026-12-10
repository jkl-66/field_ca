#!/bin/bash
# Full run: for every model given (default: nnunet unetpp mednext) submit raw -> preprocess -> train (chained segments that
# resume) -> predict (array) -> eval on all converted cases, with the original hyper-parameters (docs/HYPERPARAMS.md).
# usage: bash pants_benchmark/run/20_launch_all.sh [MODEL ...]
#   PB_AFTER=<job id>   make every chain wait for that job (e.g. the summary job of run/00_data.sh)
# Jobs per model: 2 CPU + `segments` GPU training jobs + PB_PARTS prediction array tasks + 1 eval. Check the site job limit.
# The nnU-Net v1 models (unetpp, mednext) read compressed preprocessed data, so nothing is unpacked to disk; set
# PB_V1_UNPACK=1 only if about 1.8 TB per model is available for unpacked arrays (faster data loading).
# Run the smoke test (run/05_smoke.sh) first.
set -euo pipefail
cd "$(dirname "$0")/../.."
source pants_benchmark/run/_chain.sh
[ $# -gt 0 ] || set -- nnunet unetpp mednext
pb_chain "$@"
