#!/bin/bash
#SBATCH --job-name=lhunet_pre
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=10-00:00:00
#SBATCH --output=/groups/bodymaps/hjin37/repro_fieldca/pants_benchmark/logs/lhunet_pre_%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=hjin37@jh.edu

# LHU-Net, step 2 of 3: shared NIfTI -> nnU-Net v2 raw -> standard nnU-Net v2 planning and preprocessing.

set -e
ROOT=/groups/bodymaps/hjin37
SHARED=$ROOT/repro_fieldca/pants_benchmark
NIFTI=$SHARED/nifti
WORK=$SHARED/3labels/lhunet

export PATH=$SHARED/envs/lhunet/bin:$PATH
export nnUNet_raw=$WORK/raw
export nnUNet_preprocessed=$WORK/preprocessed
export nnUNet_results=$WORK/results

cd $ROOT/field_ca

# 1. raw dataset Dataset901_PanTS: images linked, labels 0 background / 1 pancreas / 2 lesion
python pants_benchmark/data/build_nnunet_raw.py \
  --format v2 \
  --labels pancreas_lesion \
  --nifti $NIFTI \
  --raw $nnUNet_raw

# 2. nnU-Net v2 planning and preprocessing, 3d_fullres only
nnUNetv2_plan_and_preprocess -d 901 -c 3d_fullres -np 24
