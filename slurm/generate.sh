#!/bin/bash
# C7 generation chain. usage: slurm/generate.sh configs/categories_2k.yaml NGROW NRENDER [--roi]
# jobs: hosts 1, plan 1, grow array NGROW, render GPU array NRENDER, qc 1, gate 1, export 1 (keep NGROW + NRENDER <= site limit)
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=$1; NG=$2; NR=$3; ROI=${4:-}
PY=$(python3 -c 'import sys; sys.path.insert(0, "."); from fieldca import site; print(site.python())')
STEM=$(basename "$CFG" .yaml)
RUN=$($PY -c "from fieldca import site; print(site.work('c7', '$STEM'))")
DS=$($PY -c "from fieldca import site; print(site.work('datasets', '$STEM'))")
H=$($PY -c "from fieldca import site; print(site.work('hosts', 'HOSTS.json'))")
j1=$($PY scripts/sbatch.py --name c7_hosts --cpus 16 --mem 64G --time 02:00:00 --submit -- "[ -f $H ] || {py} -B -u scripts/generate.py hosts $H")
j2=$($PY scripts/sbatch.py --name c7_plan --cpus 1 --mem 8G --time 00:20:00 --after $j1 --submit -- "{py} -B -u scripts/generate.py plan $CFG --out $RUN --hosts $H")
j3=$($PY scripts/sbatch.py --name c7_grow --cpus 4 --mem 48G --time 12:00:00 --array 0-$((NG-1)) --after $j2 --submit -- \
     "{py} -B -u scripts/generate.py grow --out $RUN --task \$SLURM_ARRAY_TASK_ID --ntasks $NG")
j4=$($PY scripts/sbatch.py --name c7_render --gpu --cpus 8 --mem 64G --time 12:00:00 --array 0-$((NR-1)) --after $j3 --submit -- \
     "{py} -B -u scripts/generate.py render --out $RUN --task \$SLURM_ARRAY_TASK_ID --ntasks $NR")
j5=$($PY scripts/sbatch.py --name c7_qc --cpus 16 --mem 96G --time 06:00:00 --after $j4 --submit -- \
     "{py} -B -u scripts/generate.py qc --out $RUN && {py} -B -u scripts/generate.py gate --out $RUN")
$PY scripts/sbatch.py --name c7_export --cpus 4 --mem 32G --time 04:00:00 --after $j5 --submit -- \
     "{py} -B -u scripts/generate.py export --out $RUN --dataset $DS $ROI"
