#!/bin/bash
# UniSeg, fine-tuning of the released model: the original command of yeerwen/UniSeg (README, "Downstream Tasks")
set -euo pipefail
source "$PB_ROOT/lib/until_final.sh"
W=$PB_WORK/3labels/uniseg; TRAINER=UniSeg_Trainer_DS
export nnUNet_raw_data_base=$W/raw nnUNet_preprocessed=$W/preprocessed RESULTS_FOLDER=$W/results nnUNet_n_proc_DA=$((PB_CPUS > 4 ? PB_CPUS - 2 : 2))
OUT=$W/results/UniSeg_100_SSL/3d_fullres/Task901_PanTS/${TRAINER}__nnUNetPlansv2.1/all
C=""; [ -f "$OUT/model_latest.model" ] && C="-c"           # continue
until_final "$OUT/model_final_checkpoint.model" nnUNet_train 3d_fullres $TRAINER Task901_PanTS all --use_compressed_data $C
