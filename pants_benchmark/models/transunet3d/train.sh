#!/bin/bash
# 3D TransUNet: the repository's own train.py, started like in its scripts/train.sh but on one GPU (--nproc_per_node=1)
set -euo pipefail
source "$PB_ROOT/lib/until_final.sh"
W=$PB_WORK/3labels/transunet3d
export nnUNet_raw_data_base=$W/raw nnUNet_preprocessed=$W/preprocessed RESULTS_FOLDER=$W/results nnUNet_n_proc_DA=$((PB_CPUS > 4 ? PB_CPUS - 2 : 2))
export nnUNet_codebase=$PB_THIRD/3D-TransUNet
OUT=$W/results/UNet_IN_NANFang/Task901_PanTS/nnUNetTrainerV2_DDP__nnUNetPlansv2.1/decoder_only/all
if [ -f "$OUT/model_latest.model" ] && ! python -W ignore -c "import sys, torch; torch.load(sys.argv[1], map_location='cpu')" "$OUT/model_latest.model" 2>/dev/null; then
  echo "model_latest.model is incomplete (the job was stopped while writing it): continuing from model_best.model"
  cp "$OUT/model_best.model" "$OUT/model_latest.model"
fi
cd "$PB_THIRD/3D-TransUNet"
until_final "$OUT/model_final_checkpoint.model" \
  python -W ignore -m torch.distributed.launch --master_port=$((20000 + RANDOM % 20000)) --nproc_per_node=1 \
  ./train.py --fold=all --config="$PB_ROOT/models/transunet3d/decoder_only.yaml" --use_compressed_data
