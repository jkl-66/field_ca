#!/bin/bash
# Models Genesis: the repository has weights but no PyTorch segmentation training. It is fine-tuned with the training code that the same
# group published in SuPreM (target_applications/pancreas_tumor_detection/train.py, not modified), whose U-Net is the Models Genesis
# network. From Models Genesis: HU -1000 to 1000, learning rate 1e-3, patch 128 x 128 x 64 (pytorch/README.md). Everything else as suprem.
set -euo pipefail
source "$PB_ROOT/lib/until_final.sh"
EPOCHS=200
W=$PB_WORK/3labels/genesis; D=$PB_WORK/3labels/cases15; CODE=$PB_THIRD/SuPreM/target_applications/pancreas_tumor_detection
mkdir -p "$W/results"; cd "$W"                                    # train.py writes example crops of the first epoch to ./visual
R=""; for f in $(ls -t results/PanTS/*.pth 2>/dev/null); do            # newest checkpoint that can be read
  if python -W ignore -c "import sys, torch; torch.load(sys.argv[1], map_location='cpu')" "$f" 2>/dev/null; then R="--resume $f"; break; fi
done
export MASTER_ADDR=127.0.0.1 MASTER_PORT=$((20000 + RANDOM % 20000)) WORLD_SIZE=1 RANK=0        # one GPU
until_final "$W/results/PanTS/checkpoint_epoch_$EPOCHS.pth" python -W ignore "$CODE/train.py" --dist --local_rank 0 \
  --model_backbone unet --pretrain "$PB_WEIGHTS/Genesis_Chest_CT_for_suprem.pth" --num_class 3 \
  --dataset_path "$D/suprem" --data_txt_path "$D" --dataset_list suprem_PanTS --log_checkpoint_savepath results --log_name PanTS \
  --lr 1e-3 --batch_size 2 --num_samples 2 --a_min -1000 --a_max 1000 --roi_x 128 --roi_y 128 --roi_z 64 \
  --max_epoch $EPOCHS --num_workers $((PB_CPUS - 2)) --stage train $R
