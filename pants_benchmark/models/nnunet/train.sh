#!/bin/bash
# nnU-Net, official PanTS recipe: the original command of edomerli/nnUNet-PanTS-regions
set -euo pipefail
source "$PB_ROOT/lib/until_final.sh"
W=$PB_WORK/nnunet; TRAINER=nnUNetTrainer_onlyMirror01_PanCrop; PLANS=nnUNetResEncUNetMPlansIso1x1x1
export nnUNet_raw=$W/raw nnUNet_preprocessed=$W/preprocessed nnUNet_results=$W/results nnUNet_n_proc_DA=$((PB_CPUS > 4 ? PB_CPUS - 2 : 2))
export nnUNet_extTrainer=$PB_THIRD/nnUNet-PanTS-regions/nnunetv2/custom_code
until_final "$W/results/Dataset901_PanTS/${TRAINER}__${PLANS}__3d_fullres/fold_all/checkpoint_final.pth" \
  nnUNetv2_train 901 3d_fullres all -tr $TRAINER -p $PLANS --c
