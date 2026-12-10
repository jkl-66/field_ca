#!/bin/bash
# Smoke test on the cluster BEFORE the full run: 6 training + 6 test cases under dataset id 991, 2 epochs of 20 iterations,
# then prediction and evaluation, for every model given (default: nnunet unetpp mednext). About 15 GPU-minutes per model.
# It exercises exactly the stage scripts of the full run (same trainers, plans and commands); only the case list and the
# number of iterations differ. The metrics it prints are meaningless.
# Needs the data chain (run/00_data.sh) to be finished, or pass its last job id:  PB_AFTER=<summary job id> bash .../05_smoke.sh
# usage: bash pants_benchmark/run/05_smoke.sh [MODEL ...]
# Pass criteria: every job COMPLETED and <work>/results/<model>_id991/metrics.json exists with "status": "OK".
# Afterwards remove the *991* folders under <work> (nnunet/, v1/, unetpp/, mednext/, results/).
set -euo pipefail
cd "$(dirname "$0")/../.."
source pants_benchmark/run/_chain.sh
export PB_DATASET_ID=991 PB_LIMIT=6 PB_SMOKE_EPOCHS=2 PB_SMOKE_ITERS=20 PB_PARTS=1 PB_SEGMENTS=1 PB_GPU_TIME=${PB_GPU_TIME:-01:30:00}
export PB_PRE_CPUS=${PB_PRE_CPUS:-8} PB_PRE_MEM=${PB_PRE_MEM:-48G}
[ $# -gt 0 ] || set -- nnunet unetpp mednext
pb_chain "$@"
echo "check with: sacct -X -u \$USER --name=$(printf 'pb_%s_eval,' "$@" | sed 's/,$//') -o JobID,JobName%24,State,Elapsed"
