#!/bin/bash
# UNet++: the original command of MrGiovanni/UNetPlusPlus (pytorch/README.md).
# TRAINER: nnUNetPlusPlusTrainerV2 is the repository's trainer, used unchanged. Note: its loss covers only the shallowest of the five
# outputs, but prediction uses the deepest one, which then never receives a gradient. nnUNetPlusPlusTrainerV2_DS (an added file, see
# models/unetpp/) is the same trainer with the loss on all outputs, the deep supervision of the paper; set TRAINER to it to use it.
set -euo pipefail
source "$PB_ROOT/lib/until_final.sh"
W=$PB_WORK/3labels/unetpp; TRAINER=nnUNetPlusPlusTrainerV2_DS
export nnUNet_raw_data_base=$W/raw nnUNet_preprocessed=$W/preprocessed RESULTS_FOLDER=$W/results nnUNet_n_proc_DA=$((PB_CPUS > 4 ? PB_CPUS - 2 : 2))
OUT=$W/results/nnUNet/3d_fullres/Task901_PanTS/${TRAINER}__nnUNetPlansv2.1/all
C=""; [ -f "$OUT/model_latest.model" ] && C="-c"           # continue
until_final "$OUT/model_final_checkpoint.model" nnUNet_train 3d_fullres $TRAINER Task901_PanTS all --use_compressed_data $C
