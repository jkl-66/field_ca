#!/bin/bash
# MedNeXt-L, kernel 3: the original command of MIC-DKFZ/MedNeXt
set -euo pipefail
source "$PB_ROOT/lib/until_final.sh"
W=$PB_WORK/3labels/mednext; TRAINER=nnUNetTrainerV2_MedNeXt_L_kernel3; PLANS=nnUNetPlansv2.1_trgSp_1x1x1
export nnUNet_raw_data_base=$W/raw nnUNet_preprocessed=$W/preprocessed RESULTS_FOLDER=$W/results nnUNet_n_proc_DA=$((PB_CPUS > 4 ? PB_CPUS - 2 : 2))
OUT=$W/results/nnUNet/3d_fullres/Task901_PanTS/${TRAINER}__${PLANS}/all
C=""; [ -f "$OUT/model_latest.model" ] && C="-c"           # continue
until_final "$OUT/model_final_checkpoint.model" mednextv1_train 3d_fullres $TRAINER Task901_PanTS all -p $PLANS --use_compressed_data $C
