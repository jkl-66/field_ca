#!/bin/bash
#SBATCH --job-name=uniseg_train
#SBATCH --partition=gpua100
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=10-00:00:00
#SBATCH --output=/groups/bodymaps/hjin37/repro_fieldca/pants_benchmark/logs/uniseg_train_%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=hjin37@jh.edu

# UniSeg, step 3 of 3: fine-tuning of the released model with the repository's own command (README, "Downstream Tasks").
# Fixed by UniSeg_Trainer_DS: SGD 0.01, 100 epochs x 250 iterations, batch 2. The pre-trained model is loaded by the trainer
# (path entered by uniseg_setup.sh, as the README asks).
#
# Final model: $WORK/results/UniSeg_100_SSL/3d_fullres/Task901_PanTS/UniSeg_Trainer_DS__nnUNetPlansv2.1/all/model_final_checkpoint.model
# After writing it, nnUNet_train goes on and predicts all training cases. That is not needed: scancel the job then.
# If the job stops before the final model exists, submit again with "-c" added to the command (continues from model_latest).

ROOT=/groups/bodymaps/hjin37
WORK=$ROOT/repro_fieldca/pants_benchmark/3labels/uniseg

export PATH=$ROOT/repro_fieldca/pants_benchmark/envs/uniseg/bin:$PATH
export nnUNet_raw_data_base=$WORK/raw
export nnUNet_preprocessed=$WORK/preprocessed
export RESULTS_FOLDER=$WORK/results
export nnUNet_n_proc_DA=14

cd $WORK
nnUNet_train 3d_fullres UniSeg_Trainer_DS Task901_PanTS all --use_compressed_data
