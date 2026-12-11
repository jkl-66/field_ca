#!/bin/bash
# MedNeXt (MIC-DKFZ/MedNeXt, nnU-Net v1 fork, package nnunet_mednext). One stage per call, inside a pb.py job, environment `mednext`.
# Training reads the compressed preprocessed files by default (nothing is unpacked to disk); PB_V1_UNPACK=1 unpacks them
# to .npy first (faster loading, about 1.8 TB per model on the full dataset).
# usage: stage.sh raw|preprocess|train|train_k5|predict|eval        (PB_MEDNEXT_SIZE = S|B|M|L, default L; see README)
set -euo pipefail
M=$PB_WORK/v1                                     # raw + cropped data are shared with UNet++
export nnUNet_raw_data_base=$M/raw nnUNet_preprocessed=$M/preprocessed RESULTS_FOLDER=$PB_WORK/mednext/results
ID=${PB_DATASET_ID:-901}; TASK=Task${ID}_PanTS
SIZE=${PB_MEDNEXT_SIZE:-L}; K=${PB_MEDNEXT_KERNEL:-3}
PLANS=nnUNetPlansv2.1_trgSp_1x1x1; NET=3d_fullres
T3=nnUNetTrainerV2_MedNeXt_${SIZE}_kernel3; T5=nnUNetTrainerV2_MedNeXt_${SIZE}_kernel5
TRAINER=nnUNetTrainerV2_MedNeXt_${SIZE}_kernel${K}
TAG=""; [ "$ID" = 901 ] || TAG=_id$ID
PRED=$PB_WORK/mednext/pred_test_${SIZE}_k${K}$TAG; NP=${PB_CPUS:-8}
COMMON="--pkg nnunet_mednext --task $TASK --plans $PLANS --network $NET $([ -n "${PB_V1_UNPACK:-}" ] || echo --use_compressed_data) ${PB_SMOKE_EPOCHS:+--smoke_epochs $PB_SMOKE_EPOCHS} ${PB_SMOKE_ITERS:+--smoke_iters $PB_SMOKE_ITERS} ${PB_SMOKE_BATCH:+--smoke_batch $PB_SMOKE_BATCH}"
case "$1" in
  raw)
    python $PB_ROOT/data/build_nnunet_raw.py --format v1 --nifti $PB_NIFTI --raw $nnUNet_raw_data_base --id $ID ${PB_LIMIT:+--limit_tr $PB_LIMIT --limit_te $PB_LIMIT} ;;
  preprocess) # the paper's planner: 1 x 1 x 1 mm target spacing, 128^3 patch
    mednextv1_plan_and_preprocess -t $ID -pl3d ExperimentPlanner3D_v21_customTargetSpacing_1x1x1 -pl2d None -tl $NP -tf $NP ;;
  train)      # kernel 3 (= mednextv1_train 3d_fullres $T3 $TASK all -p $PLANS, minus the validation pass over the training set)
    python $PB_ROOT/models/common/train_nnunet_v1.py --trainer $T3 $COMMON ;;
  train_k5)   # kernel 5 initialised from the finished kernel-3 model with UpKern (-pretrained_weights ... -resample_weights)
    W=$RESULTS_FOLDER/nnUNet/$NET/$TASK/${T3}__${PLANS}/all/model_final_checkpoint.model
    [ -f $W ] || { echo "kernel-3 model not finished: $W"; exit 1; }
    python $PB_ROOT/models/common/train_nnunet_v1.py --trainer $T5 $COMMON --pretrained_weights $W --resample_weights ;;
  predict)
    mednextv1_predict -i $nnUNet_raw_data_base/nnUNet_raw_data/$TASK/imagesTs -o $PRED -t $TASK -tr $TRAINER -m $NET -p $PLANS -f all \
        -chk model_final_checkpoint --num_threads_preprocessing 3 --num_threads_nifti_save 3 --num_parts ${PB_PARTS:-1} --part_id ${SLURM_ARRAY_TASK_ID:-0} ;;
  eval)
    python $PB_ROOT/eval/pants_eval.py --gt_dir $nnUNet_raw_data_base/nnUNet_raw_data/$TASK/labelsTs --pred_dir $PRED \
        --ids $nnUNet_raw_data_base/nnUNet_raw_data/$TASK/test_ids.txt --out $PB_WORK/results/mednext_${SIZE}_k${K}$TAG --name "MedNeXt-${SIZE} k${K}" --workers $NP ;;
  *) echo "unknown stage $1"; exit 2 ;;
esac
