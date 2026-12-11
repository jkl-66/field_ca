#!/bin/bash
# UNet++ (MrGiovanni/UNetPlusPlus pytorch/, an nnU-Net v1.6.4 fork). One stage per call, inside a pb.py job, environment `unetpp`.
# Training reads the compressed preprocessed files by default (nothing is unpacked to disk); PB_V1_UNPACK=1 unpacks them
# to .npy first (faster loading, about 1.8 TB per model on the full dataset).
# usage: stage.sh raw|preprocess|train|predict|eval
set -euo pipefail
M=$PB_WORK/v1                                     # raw + cropped data are shared with MedNeXt (same nnU-Net v1 layout)
export nnUNet_raw_data_base=$M/raw nnUNet_preprocessed=$M/preprocessed RESULTS_FOLDER=$PB_WORK/unetpp/results
ID=${PB_DATASET_ID:-901}; TASK=Task${ID}_PanTS
PLANS=nnUNetPlansv2.1; TRAINER=${PB_UNETPP_TRAINER:-nnUNetPlusPlusTrainerV2_DS}; NET=3d_fullres
TAG=""; [ "$ID" = 901 ] || TAG=_id$ID
PRED=$PB_WORK/unetpp/pred_test$TAG; NP=${PB_CPUS:-8}
case "$1" in
  raw)
    python $PB_ROOT/data/build_nnunet_raw.py --format v1 --nifti $PB_NIFTI --raw $nnUNet_raw_data_base --id $ID ${PB_LIMIT:+--limit_tr $PB_LIMIT --limit_te $PB_LIMIT} ;;
  preprocess) # stock planner of the fork (ExperimentPlanner3D_v21 -> nnUNetPlansv2.1); 2D is not used
    nnUNet_plan_and_preprocess -t $ID -pl2d None -tl $NP -tf $NP ;;
  train)      # = nnUNet_train 3d_fullres $TRAINER $TASK all -c --use_compressed_data, minus the validation pass over the training set
    python $PB_ROOT/models/common/train_nnunet_v1.py --pkg nnunet --trainer $TRAINER --task $TASK --plans $PLANS --network $NET \
        $([ -n "${PB_V1_UNPACK:-}" ] || echo --use_compressed_data) ${PB_SMOKE_EPOCHS:+--smoke_epochs $PB_SMOKE_EPOCHS} ${PB_SMOKE_ITERS:+--smoke_iters $PB_SMOKE_ITERS} ${PB_SMOKE_BATCH:+--smoke_batch $PB_SMOKE_BATCH} ;;
  predict)    # default v1 inference: sliding window step 0.5, mirroring TTA, final checkpoint
    nnUNet_predict -i $nnUNet_raw_data_base/nnUNet_raw_data/$TASK/imagesTs -o $PRED -t $TASK -tr $TRAINER -m $NET -p $PLANS -f all \
        -chk model_final_checkpoint --num_threads_preprocessing 3 --num_threads_nifti_save 3 --num_parts ${PB_PARTS:-1} --part_id ${SLURM_ARRAY_TASK_ID:-0} ;;
  eval)
    python $PB_ROOT/eval/pants_eval.py --gt_dir $nnUNet_raw_data_base/nnUNet_raw_data/$TASK/labelsTs --pred_dir $PRED \
        --ids $nnUNet_raw_data_base/nnUNet_raw_data/$TASK/test_ids.txt --out $PB_WORK/results/unetpp$TAG --name "UNet++" --workers $NP ;;
  *) echo "unknown stage $1"; exit 2 ;;
esac
