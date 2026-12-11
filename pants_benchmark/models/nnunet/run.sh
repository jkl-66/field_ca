#!/bin/bash
# nnU-Net, the official PanTS recipe (edomerli/nnUNet-PanTS-regions).       run.sh preprocess|train   (called by lib/launch.sh)
set -euo pipefail
W=$PB_WORK/nnunet; DS=Dataset901_PanTS; PLANS=nnUNetResEncUNetMPlansIso1x1x1; TRAINER=nnUNetTrainer_onlyMirror01_PanCrop
export nnUNet_raw=$W/raw nnUNet_preprocessed=$W/preprocessed nnUNet_results=$W/results nnUNet_n_proc_DA=$((PB_CPUS > 4 ? PB_CPUS - 2 : 2))
export nnUNet_extTrainer=$PB_THIRD/nnUNet-PanTS-regions/nnunetv2/custom_code
case $1 in
  preprocess)   # official plans and intensity statistics (assets/official_nnunet) instead of planning again
    python "$PB_ROOT/data/build_nnunet_raw.py" --format v2 --nifti "$PB_NIFTI" --raw "$nnUNet_raw"
    python "$PB_ROOT/models/nnunet/use_official_plans.py" --raw "$nnUNet_raw/$DS" --pre "$nnUNet_preprocessed/$DS"
    nnUNetv2_preprocess -d 901 -plans_name $PLANS -c 3d_fullres -np $((PB_CPUS > 24 ? 24 : PB_CPUS)) ;;
  train)        # = nnUNetv2_train 901 3d_fullres all -tr $TRAINER -p $PLANS --c
    python "$PB_ROOT/models/nnunet/train.py" --dataset 901 --trainer $TRAINER --plans $PLANS ;;
esac
