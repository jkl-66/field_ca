#!/bin/bash
#SBATCH --job-name=genesis_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=72:00:00
#SBATCH --output=/groups/bodymaps/hjin37/repro_fieldca/pants_benchmark/logs/genesis_train_%j.out

ROOT=/groups/bodymaps/hjin37
DATA=$ROOT/repro_fieldca/pants_benchmark/3labels/cases15
OUT=$ROOT/repro_fieldca/pants_benchmark/3labels/genesis

source $ROOT/repro_fieldca/pants_benchmark/envs/genesis/bin/activate
cd $OUT
python $ROOT/field_ca/pants_benchmark/third_party/SuPreM/target_applications/pancreas_tumor_detection/train.py \
  --dist --local_rank 0 \
  --model_backbone unet \
  --pretrain $ROOT/repro_fieldca/pants_benchmark/weights/Genesis_Chest_CT_for_suprem.pth \
  --num_class 3 \
  --dataset_path $DATA/suprem \
  --data_txt_path $DATA \
  --dataset_list suprem_PanTS \
  --log_checkpoint_savepath results \
  --log_name PanTS \
  --lr 1e-3 \
  --batch_size 2 \
  --num_samples 2 \
  --a_min -1000 \
  --a_max 1000 \
  --roi_x 128 \
  --roi_y 128 \
  --roi_z 64 \
  --max_epoch 200 \
  --num_workers 16 \
  --cache_dataset \
  --cache_rate 0.3 \
  --pin_memory \
  --persistent_workers \
  --prefetch_factor 2 \
  --stage train
