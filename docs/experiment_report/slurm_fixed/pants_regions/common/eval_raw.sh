#!/bin/bash
set -euo pipefail
repro=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
bench="$repro/pants_benchmark"
run=$(realpath "${1:?Pass the inference run directory}")
workers=${2:-8}
name=${3:-UniSeg zero-shot}
pred_label=${4:-2}

# Present the Slurm shards as one folder without copying or changing masks.
pred=$(mktemp -d "$run/.eval-pred.XXXXXX")
trap 'rm -rf -- "$pred"' EXIT
ln -s -- "$run"/shard-*/pred/*.nii.gz "$pred/"

"$bench/envs/data/bin/python" "$repro/../field_ca/pants_benchmark/eval/pants_eval.py" \
    --name "$name" --ids "$bench/nifti/Te_ids.txt" \
    --gt_dir "$bench/nifti/Te" --gt_pattern '{id}/label.nii.gz' --gt_label 28 \
    --pred_dir "$pred" --pred_label "$pred_label" --workers "$workers" --out "$run/eval_raw"