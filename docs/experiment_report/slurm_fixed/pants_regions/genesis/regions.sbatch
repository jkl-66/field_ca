#!/bin/bash
set -euo pipefail

root=/groups/bodymaps/hjin37
bench=$root/repro_fieldca/pants_benchmark
model=$root/repro_fieldca/models/genesis
work=$model/work/28regions
stage=${1:?pass prepare, smoke, or train}
cpus=${SLURM_CPUS_PER_TASK:-4}

unset PYTHONHOME LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$root/field_ca/pants_benchmark/data:$root/field_ca/pants_benchmark/third_party/SuPreM/target_applications/pancreas_tumor_detection

cd "$root"
exec "$bench/envs/suprem/bin/python" "$model/regions/train_regions.py" "$stage" \
    --bench "$bench" --work "$work" --workers "$((cpus > 2 ? cpus - 2 : 1))"