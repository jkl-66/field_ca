#!/bin/bash
# nnU-Net, official PanTS recipe (edomerli/nnUNet-PanTS-regions @ pinned commit, nnunetv2 2.8.1). One stage per call.
# Runs inside a job created by pb.py (PB_* exported, environment `nnunet` active).   usage: stage.sh raw|preprocess|train|predict|eval
set -euo pipefail
M=$PB_WORK/nnunet
export nnUNet_raw=$M/raw nnUNet_preprocessed=$M/preprocessed nnUNet_results=$M/results
export nnUNet_extTrainer=$PB_THIRD/nnUNet-PanTS-regions/nnunetv2/custom_code          # official PanCrop trainer
export nnUNet_n_proc_DA=${PB_NPROC_DA:-12}
ID=${PB_DATASET_ID:-901}; DS=Dataset${ID}_PanTS
PLANS=nnUNetResEncUNetMPlansIso1x1x1; TRAINER=nnUNetTrainer_onlyMirror01_PanCrop; CFG=3d_fullres
TAG=""; [ "$ID" = 901 ] || TAG=_id$ID                 # a smoke run (other dataset id) keeps its own outputs
PRED=$M/pred_test$TAG; NP=${PB_CPUS:-8}
case "$1" in
  raw)        # symlinks + official dataset.json (28 ids, pancreas region)
    python $PB_ROOT/data/build_nnunet_raw.py --format v2 --nifti $PB_NIFTI --raw $nnUNet_raw --id $ID ${PB_LIMIT:+--limit_tr $PB_LIMIT --limit_te $PB_LIMIT} ;;
  preprocess) # official plans (no re-planning), then the stock preprocessor
    python $PB_ROOT/models/nnunet/use_official_plans.py --raw $nnUNet_raw/$DS --pre $nnUNet_preprocessed/$DS
    nnUNetv2_preprocess -d $ID -plans_name $PLANS -c $CFG -np $NP ;;
  train)      # = nnUNetv2_train $ID 3d_fullres all -tr $TRAINER -p $PLANS --c, minus the validation pass over the training set
    python $PB_ROOT/models/nnunet/train_no_val.py --dataset $ID --trainer $TRAINER --plans $PLANS --configuration $CFG \
        ${PB_SMOKE_EPOCHS:+--smoke_epochs $PB_SMOKE_EPOCHS} ${PB_SMOKE_ITERS:+--smoke_iters $PB_SMOKE_ITERS} ${PB_SMOKE_BATCH:+--smoke_batch $PB_SMOKE_BATCH} ;;
  predict)    # default inference of the trainer: sliding window 0.5 overlap, mirroring TTA on axes (0, 1)
    OUT=$nnUNet_results/$DS/${TRAINER}__${PLANS}__${CFG}
    [ -f $OUT/fold_all/checkpoint_final.pth ] || { echo "no checkpoint_final.pth in $OUT/fold_all: training not finished"; exit 1; }
    nnUNetv2_predict -d $ID -i $nnUNet_raw/$DS/imagesTs -o $PRED -f all -tr $TRAINER -p $PLANS -c $CFG -chk checkpoint_final.pth \
        --disable_progress_bar --continue_prediction -npp 3 -nps 3 -device ${PB_DEVICE:-cuda} -num_parts ${PB_PARTS:-1} -part_id ${SLURM_ARRAY_TASK_ID:-0} ;;
  eval)
    python $PB_ROOT/eval/pants_eval.py --gt_dir $nnUNet_raw/$DS/labelsTs --pred_dir $PRED --ids $nnUNet_raw/$DS/test_ids.txt \
        --out $PB_WORK/results/nnunet$TAG --name "nnU-Net (retrained)" --workers $NP ;;
  *) echo "unknown stage $1"; exit 2 ;;
esac
