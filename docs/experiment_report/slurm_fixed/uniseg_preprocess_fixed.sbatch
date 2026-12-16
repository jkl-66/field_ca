#!/bin/bash
#SBATCH --job-name=uniseg_pre
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=220G
#SBATCH --time=10-00:00:00
#SBATCH --output=/groups/bodymaps/hjin37/repro_fieldca/pants_benchmark/logs/uniseg_pre_%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=hjin37@jh.edu

# UniSeg, step 2 of 3: shared NIfTI -> nnU-Net raw -> nnU-Net preprocessed (the same two commands as UNet++),
# then the patch of the released UniSeg model is written into the plan.

ROOT=/groups/bodymaps/hjin37
SHARED=$ROOT/repro_fieldca/pants_benchmark
NIFTI=$SHARED/nifti
WORK=$SHARED/3labels/uniseg

export PATH=$SHARED/envs/uniseg/bin:$PATH
export nnUNet_raw_data_base=$WORK/raw
export nnUNet_preprocessed=$WORK/preprocessed
export RESULTS_FOLDER=$WORK/results
export nnUNet_n_proc_DA=16

cd $ROOT/field_ca

# 1. raw dataset Task901_PanTS: images are linked, labels become 0 background / 1 pancreas / 2 lesion
python pants_benchmark/data/build_nnunet_raw.py \
  --format v1 \
  --labels pancreas_lesion \
  --nifti $NIFTI \
  --raw $nnUNet_raw_data_base

# 2. nnU-Net planning and preprocessing (stock planner, full-resolution stage only)
python pants_benchmark/data/nnunet_v1_preprocess.py \
  --pkg nnunet \
  --task 901 \
  --planner ExperimentPlanner3D_v21 \
  --np 24

# 3. patch 64 x 192 x 192 and pooling of the released model, written into the plan
python pants_benchmark/models/uniseg/set_plan.py \
  $nnUNet_preprocessed/Task901_PanTS/nnUNetPlansv2.1_plans_3D.pkl
