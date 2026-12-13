#!/bin/bash
#SBATCH --job-name=genesis_train
#SBATCH --partition=gpua100
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=72:00:00
#SBATCH --output=/groups/bodymaps/hjin37/repro_fieldca/pants_benchmark/logs/genesis_train_%j.out

set -euo pipefail
ROOT=/groups/bodymaps/hjin37
WORK=$ROOT/repro_fieldca/pants_benchmark
DATA=$WORK/3labels/cases15
OUT=$ROOT/repro_fieldca/models/genesis/work

unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MASTER_ADDR=127.0.0.1 MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000)) WORLD_SIZE=1 RANK=0
cd "$OUT"
"$WORK/envs/suprem/bin/python" "$ROOT/field_ca/pants_benchmark/third_party/SuPreM/target_applications/pancreas_tumor_detection/train.py" \
  --dist --local_rank 0 \
  --model_backbone unet \
  --pretrain $ROOT/repro_fieldca/pants_benchmark/weights/Genesis_Chest_CT_for_suprem.pth \
  --num_class 3 \
  --dataset_path $DATA/suprem \
  --data_txt_path $DATA \
  --dataset_list suprem_PanTS \
  --log_checkpoint_savepath . \
  --log_name Genesis_PanTS \
  --lr 1e-3 \
  --batch_size 2 \
  --num_samples 2 \
  --a_min -1000 \
  --a_max 1000 \
  --roi_x 128 \
  --roi_y 128 \
  --roi_z 64 \
  --max_epoch 200 \
  --num_workers 14 \
  --cache_dataset \
  --cache_rate 0.005 \
  --stage train
