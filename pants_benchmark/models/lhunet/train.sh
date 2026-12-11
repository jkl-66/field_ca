#!/bin/bash
# LHU-Net: the original command of xmindflow/LHUNet (scripts/train.sh) with its trainer for abdominal CT
set -euo pipefail
source "$PB_ROOT/lib/until_final.sh"
W=$PB_WORK/3labels/lhunet
export nnUNet_raw=$W/raw nnUNet_preprocessed=$W/preprocessed nnUNet_results=$W/results nnUNet_n_proc_DA=$((PB_CPUS > 4 ? PB_CPUS - 2 : 2)) nnUNet_compile=False
export LD_LIBRARY_PATH=$PB_WORK/envs/lhunet/lib:${LD_LIBRARY_PATH:-}
until_final "$W/results/Dataset901_PanTS/lhunetSynapseTrainer__nnUNetPlans__3d_fullres/fold_all/checkpoint_final.pth" \
  nnUNetv2_train 901 3d_fullres all -tr lhunetSynapseTrainer --c
