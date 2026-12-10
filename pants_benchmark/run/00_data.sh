#!/bin/bash
# Data chain: D0 inspect the npz cache -> D1 convert to NIfTI (job array) -> summaries + id lists.
# usage: bash pants_benchmark/run/00_data.sh [N_SHARDS]        (default 16 array tasks; 3 submissions)
# The conversion only starts if the inspection PASSES (afterok). Read <work>/reports/NPZ_INSPECT.json before going on.
set -euo pipefail
cd "$(dirname "$0")/../.."
PB="${PB_PYTHON:-python3} pants_benchmark/pb.py"; N=${1:-16}
j0=$($PB submit --name pb_inspect --env base --cpus 16 --mem 64G --time 02:00:00 -- \
  'python $PB_ROOT/data/inspect_npz.py --npz_dir $PB_NPZ_DIR --train_csv $PB_TRAIN_CSV --test_csv $PB_TEST_CSV --out $PB_REPORTS --n ${PB_INSPECT_N:-60} --workers $PB_CPUS')
j1=$($PB submit --name pb_convert --env base --cpus 16 --mem 96G --time 12:00:00 --array 0-$((N-1)) --after $j0 -- \
  'for s in Tr Te; do c=$PB_TRAIN_CSV; [ $s = Te ] && c=$PB_TEST_CSV; python $PB_ROOT/data/npz_to_nifti.py --npz_dir $PB_NPZ_DIR --csv $c --split $s --out $PB_NIFTI --report $PB_REPORTS --workers $PB_CPUS --shard $SLURM_ARRAY_TASK_ID/'$N'; done')
j2=$($PB submit --name pb_summary --env base --cpus 2 --mem 8G --time 00:30:00 --after $j1 -- \
  'python $PB_ROOT/data/npz_to_nifti.py --summary --csv $PB_TRAIN_CSV --split Tr --out $PB_NIFTI && python $PB_ROOT/data/npz_to_nifti.py --summary --csv $PB_TEST_CSV --split Te --out $PB_NIFTI && cp $PB_NIFTI/T?_SUMMARY.json $PB_REPORTS/')
echo "submitted: inspect $j0 -> convert $j1 (array 0-$((N-1))) -> summary $j2"
