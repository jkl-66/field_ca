#!/bin/bash
# Refactor regression (3 CPU jobs). usage: slurm/regress.sh   (outputs under <work_root>/reg)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=$(python3 -c 'import sys; sys.path.insert(0, "."); from fieldca import site; print(site.python())')
W=$($PY -c 'from fieldca import site; print(site.work("reg"))')
BASEA=$($PY -c 'from fieldca import site; print(site.inp("eval_root") / "EVAL151_NOTTA_BASEA/predictions/NEW")')
$PY scripts/sbatch.py --name reg_edge --cpus 8 --mem 64G --time 02:00:00 --submit -- "{py} -B -u scripts/regress.py edge 3 $W"
$PY scripts/sbatch.py --name reg_qc --cpus 16 --mem 96G --time 02:30:00 --submit -- "{py} -B -u scripts/regress.py qc $W"
$PY scripts/sbatch.py --name reg_contact --cpus 16 --mem 120G --time 02:00:00 --submit -- "{py} -B -u scripts/regress.py contact $BASEA $W"
