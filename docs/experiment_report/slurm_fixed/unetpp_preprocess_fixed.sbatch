#!/bin/bash
#SBATCH --job-name=unetpp_pre
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=220G
#SBATCH --time=48:00:00
#SBATCH --output=/groups/bodymaps/hjin37/repro_fieldca/pants_benchmark/logs/unetpp_pre_%j.out

ROOT=/groups/bodymaps/hjin37
SHARED=$ROOT/repro_fieldca/pants_benchmark
WORK=$SHARED/3labels/unetpp

source $ROOT/repro_fieldca/models/unetpp/work/envs/unetpp/bin/activate
export nnUNet_raw_data_base=$WORK/raw
export nnUNet_preprocessed=$WORK/preprocessed
export RESULTS_FOLDER=$WORK/results
export nnUNet_n_proc_DA=16

cd $ROOT/field_ca
python $ROOT/field_ca/pants_benchmark/data/build_nnunet_raw.py \
  --format v1 \
  --labels pancreas_lesion \
  --nifti $SHARED/nifti \
  --raw $nnUNet_raw_data_base
python $ROOT/field_ca/pants_benchmark/data/nnunet_v1_preprocess.py \
  --pkg nnunet \
  --task 901 \
  --planner ExperimentPlanner3D_v21 \
  --np 24
