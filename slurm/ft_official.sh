#!/bin/bash
# Fine-tune the official PanTS model (one arm) and evaluate it. NOT run on the development cluster.
# usage: slurm/ft_official.sh FT_REAL|FT_SYN DATASET_ID EPOCHS [SYN_DATASET_DIR]      (6 jobs: 3 CPU, 1 GPU train, 2 GPU infer + eval)
set -euo pipefail
cd "$(dirname "$0")/.."
[ -n "${FIELDCA_SITE:-}" ] || export FIELDCA_SITE="$(dirname "$0")/../configs/site.yaml"
export PANTS_NPZ_DIR
export PANTS_TRAIN_CSV
ARM=$1; ID=$2; EP=$3; SYN=${4:-}
PY=$(python3 -c 'import sys; sys.path.insert(0, "."); from fieldca import site; print(site.python())')
FT=$($PY -c "from fieldca import site; print(site.work('ft'))")
RAW=$FT/nnUNet_raw; PRE=$FT/nnUNet_preprocessed; RES=$FT/nnUNet_results; PRED=$FT/pred/$ARM
SYNARG=""; [ -n "$SYN" ] && SYNARG="--syn $SYN"
j1=$($PY scripts/sbatch.py --name ft_prep_$ARM --cpus 2 --mem 8G --time 00:30:00 --submit -- \
     "{py} -B -u -m fieldca.train.ft_official prepare --arm $ARM --dataset_id $ID --raw $RAW $SYNARG")
j2=$($PY scripts/sbatch.py --name ft_pre_$ARM --cpus 16 --mem 128G --time 24:00:00 --after $j1 --submit -- \
     "{py} -B -u -m fieldca.train.ft_official preprocess --dataset_id $ID --raw $RAW --pre $PRE --np 16")
j3=$($PY scripts/sbatch.py --name ft_train_$ARM --gpu --cpus 16 --mem 128G --time 72:00:00 --after $j2 --submit -- \
     "{py} -B -u -m fieldca.train.ft_official train --dataset_id $ID --raw $RAW --pre $PRE --results $RES --epochs $EP --lr 1e-3 --syn_share 0.25 --seed 0")
MODEL="\$(ls -d $RES/Dataset${ID}_*/nnUNetTrainer_onlyMirror01_PanCrop__nnUNetResEncUNetMPlansIso1x1x1__3d_fullres | head -1)"
j4=$($PY scripts/sbatch.py --name ft_inf_test_$ARM --gpu --cpus 8 --mem 64G --time 12:00:00 --after $j3 --submit -- \
     "{py} -B -u -m fieldca.train.infer $MODEL 0 test $PRED 0 1 && {py} -B -u scripts/eval_contact.py $PRED $PRED/CONTACT.json 8 --labels28")
$PY scripts/sbatch.py --name ft_inf_norm_$ARM --gpu --cpus 8 --mem 64G --time 24:00:00 --after $j4 --submit -- \
     "{py} -B -u -m fieldca.train.infer $MODEL 0 normal $PRED 0 1 && {py} -B -u scripts/eval_patient.py $PRED $PRED/PATIENT.json 8"
