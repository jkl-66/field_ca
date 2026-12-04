#!/bin/bash
# TRAIN calibration (5 CPU jobs): lesion signs + tumour-free null (2 shards each) -> geometry targets + attenuation classes.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=$(python3 -c 'import sys; sys.path.insert(0, "."); from fieldca import site; print(site.python())')
S=$($PY -c 'from fieldca import site; print(site.inp("signs_dir"))')
G=$($PY -c 'from fieldca import site; print(site.inp("geometry_targets"))')
A=$($PY -c 'from fieldca import site; print(site.inp("attenuation_calib"))')
ids=""
for s in 0 1; do
  ids="$ids:$($PY scripts/sbatch.py --name sig_les$s --cpus 16 --mem 80G --time 02:30:00 --submit -- "{py} -B -u -m fieldca.calib.lesion_signs lesion $s 2 $S/LESION_$s.json 16")"
  ids="$ids:$($PY scripts/sbatch.py --name sig_nul$s --cpus 16 --mem 80G --time 02:30:00 --submit -- "{py} -B -u -m fieldca.calib.lesion_signs null $s 2 $S/NULL_$s.json 16 3")"
done
$PY scripts/sbatch.py --name calib_att --cpus 2 --mem 16G --time 00:30:00 --after "${ids#:}" --submit -- \
  "{py} -B -u -m fieldca.calib.geometry_targets $G && {py} -B -u -m fieldca.calib.attenuation $A"
