#!/bin/bash
# UNet++ (MrGiovanni/UNetPlusPlus, 3D PyTorch version on nnU-Net v1).         run.sh preprocess|train   (called by lib/launch.sh)
set -euo pipefail
W=$PB_WORK/unetpp
export nnUNet_raw_data_base=$W/raw nnUNet_preprocessed=$W/preprocessed RESULTS_FOLDER=$W/results nnUNet_n_proc_DA=$((PB_CPUS > 4 ? PB_CPUS - 2 : 2))
case $1 in
  preprocess)
    python "$PB_ROOT/data/build_nnunet_raw.py" --format v1 --nifti "$PB_NIFTI" --raw "$nnUNet_raw_data_base"
    python "$PB_ROOT/models/_v1/plan_preprocess.py" --pkg nnunet --task 901 --planner ExperimentPlanner3D_v21 --np $((PB_CPUS > 24 ? 24 : PB_CPUS)) ;;
  train)
    python "$PB_ROOT/models/_v1/train.py" --pkg nnunet --trainer nnUNetPlusPlusTrainerV2_DS --task Task901_PanTS --plans nnUNetPlansv2.1 ;;
esac
