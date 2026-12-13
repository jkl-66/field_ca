#!/bin/bash
#SBATCH --job-name=unetpp_train
#SBATCH --partition=gpua100
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=72:00:00
#SBATCH --output=/groups/bodymaps/hjin37/repro_fieldca/pants_benchmark/logs/unetpp_train_%j.out

ROOT=/groups/bodymaps/hjin37
WORK=$ROOT/repro_fieldca/pants_benchmark/3labels/unetpp

source $ROOT/repro_fieldca/models/unetpp/work/envs/unetpp/bin/activate
export nnUNet_raw_data_base=$WORK/raw
export nnUNet_preprocessed=$WORK/preprocessed
export RESULTS_FOLDER=$WORK/results
export nnUNet_n_proc_DA=14

cd $WORK
nnUNet_train 3d_fullres nnUNetPlusPlusTrainerV2_DS Task901_PanTS all --use_compressed_data
