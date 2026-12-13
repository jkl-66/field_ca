#!/bin/bash
# SuPreM: the authors' own pancreatic tumour training, target_applications/pancreas_tumor_detection/train.py, not modified.
# Arguments as in its shell_scripts/step1.train.singlegpu.sh for swinunetr (lr 5e-4, batch 2, 2 crops, HU -100 to 200). Different:
#   num_class 5 -> 3 (background, pancreas, lesion); max_epoch 800 -> 200, because PanTS has 2.6 times as many cases per epoch.
set -euo pipefail
source "$PB_ROOT/lib/until_final.sh"
EPOCHS=200
W=$PB_WORK/3labels/suprem; D=$PB_WORK/3labels/cases15; CODE=$PB_THIRD/SuPreM/target_applications/pancreas_tumor_detection
mkdir -p "$W/results"; cd "$W"                                    # train.py writes example crops of the first epoch to ./visual
R=""; for f in $(ls -t results/PanTS/*.pth 2>/dev/null); do            # newest checkpoint that can be read
  if python -W ignore -c "import sys, torch; torch.load(sys.argv[1], map_location='cpu')" "$f" 2>/dev/null; then R="--resume $f"; break; fi
done
export MASTER_ADDR=127.0.0.1 MASTER_PORT=$((20000 + RANDOM % 20000)) WORLD_SIZE=1 RANK=0        # one GPU
if [ -n "${PB_SUPREM_WORKERS:-}" ]; then
  WORKERS="$PB_SUPREM_WORKERS"
elif [ "$PB_CPUS" -ge 48 ]; then
  WORKERS=32
elif [ "$PB_CPUS" -ge 32 ]; then
  WORKERS=16
else
  WORKERS=$((PB_CPUS - 2))
fi
if [ "$WORKERS" -lt 2 ]; then WORKERS=2; fi
CACHE=()
if [ "${PB_SUPREM_CACHE_DATASET:-1}" = "1" ]; then CACHE=(--cache_dataset --cache_rate "${PB_SUPREM_CACHE_RATE:-0.005}"); fi
until_final "$W/results/PanTS/checkpoint_epoch_$EPOCHS.pth" python -W ignore "$CODE/train.py" --dist --local_rank 0 \
  --model_backbone swinunetr --pretrain "$PB_WEIGHTS/supervised_suprem_swinunetr_2100.pth" --num_class 3 \
  --dataset_path "$D/suprem" --data_txt_path "$D" --dataset_list suprem_PanTS --log_checkpoint_savepath results --log_name PanTS \
  --lr 5e-4 --batch_size 2 --num_samples 2 --a_min -100 --a_max 200 --max_epoch $EPOCHS --num_workers "$WORKERS" --stage train $R \
  "${CACHE[@]}"
