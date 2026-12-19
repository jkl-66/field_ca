#!/bin/bash
#SBATCH --job-name=pants_suprem28_e100
#SBATCH --partition=gpua100
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=5-00:00:00
#SBATCH --mail-type=FAIL,END
#SBATCH --output=/groups/bodymaps/hjin37/repro_fieldca/models/suprem/work/28regions_e100/logs/train_%j.out
set -euo pipefail
root=/groups/bodymaps/hjin37
bench=$root/repro_fieldca/pants_benchmark
model=$root/repro_fieldca/models/suprem
code=$root/field_ca/pants_benchmark
unset PYTHONHOME LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=$code/data:$code/third_party/SuPreM/target_applications/pancreas_tumor_detection
cd "$root"
exec "$bench/envs/suprem/bin/python" "$model/regions/train_regions.py" \
    --bench "$bench" --out "$model/work/28regions_e100/results" "$@"