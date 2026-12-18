#!/bin/bash
#SBATCH --job-name=lhunet_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=10-00:00:00
#SBATCH --output=/groups/bodymaps/hjin37/repro_fieldca/pants_benchmark/logs/lhunet_train_%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=hjin37@jh.edu

# LHU-Net, step 3 of 3: the repository's scripts/train.sh with its trainer for abdominal CT (lhunetSynapseTrainer):
# patch 64 x 128 x 128, batch 2, SGD 0.003, 1000 epochs x 250 iterations, from scratch, fp32. About 5 GB of GPU memory.
# Fold "all" (all 9,000 training cases) instead of fold 0 of the repository's script.
# If the job stops early, submit it again: --c continues from checkpoint_latest.pth.

ROOT=/groups/bodymaps/hjin37
SHARED=$ROOT/repro_fieldca/pants_benchmark
WORK=$SHARED/3labels/lhunet
MODEL=$WORK/results/Dataset901_PanTS/lhunetSynapseTrainer__nnUNetPlans__3d_fullres

export PATH=$SHARED/envs/lhunet/bin:$PATH
export nnUNet_raw=$WORK/raw
export nnUNet_preprocessed=$WORK/preprocessed
export nnUNet_results=$WORK/results
export nnUNet_compile=False
export nnUNet_n_proc_DA=14

nnUNetv2_train 901 3d_fullres all -tr lhunetSynapseTrainer --c &
PID=$!

# After the last epoch nnUNetv2_train predicts all 9,000 training cases (fold "all"), which is not needed:
# stop it once checkpoint_final.pth has been written.
while kill -0 $PID 2>/dev/null; do
  if [ -f $MODEL/fold_all/checkpoint_final.pth ]; then
    sleep 120
    kill $PID
  fi
  sleep 300
done
ls -l $MODEL/fold_all/checkpoint_final.pth
