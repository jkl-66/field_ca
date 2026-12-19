#!/bin/bash
set -euo pipefail
root=/groups/bodymaps/hjin37
bench=$root/repro_fieldca/pants_benchmark
model=$root/repro_fieldca/models/genesis
unset PYTHONHOME LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$root/field_ca/pants_benchmark/data:$root/field_ca/pants_benchmark/third_party/SuPreM/target_applications/pancreas_tumor_detection
export MASTER_ADDR=127.0.0.1 MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000)) WORLD_SIZE=1 RANK=0
cd "$root"
exec "$bench/envs/suprem/bin/python" "$model/regions/shared_regions.py" "${1:?pass publish or train}"