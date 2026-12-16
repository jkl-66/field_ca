#!/bin/bash
#SBATCH --job-name=uniseg_eval
#SBATCH --partition=gpua100
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=10-00:00:00
#SBATCH --output=/groups/bodymaps/hjin37/repro_fieldca/pants_benchmark/logs/uniseg_eval_%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=hjin37@jh.edu

# UniSeg, evaluation: predict the 901 PanTS test cases with the final model, then the benchmark metrics of the lesion.

set -e
ROOT=/groups/bodymaps/hjin37
SHARED=$ROOT/repro_fieldca/pants_benchmark
NIFTI=$SHARED/nifti
WORK=$SHARED/3labels/uniseg

export PATH=$SHARED/envs/uniseg/bin:$PATH
export nnUNet_raw_data_base=$WORK/raw
export nnUNet_preprocessed=$WORK/preprocessed
export RESULTS_FOLDER=$WORK/results

# 1. prediction with the repository's nnUNet_predict. The test images were linked by the preprocessing job.
#    Output: one label map per case on the grid of the original CT (0 background, 1 pancreas, 2 lesion).
nnUNet_predict \
  -i $WORK/raw/nnUNet_raw_data/Task901_PanTS/imagesTs \
  -o $WORK/pred_test \
  -t Task901_PanTS \
  -m 3d_fullres \
  -tr UniSeg_Trainer_DS \
  -f all

# 2. P-Sen, T-Sen, Spe, AUC, DSC. Lesion = 28 in the reference label maps, 2 in the predictions.
#    Output: metrics.json, per_case.csv, table_row.md
python $ROOT/field_ca/pants_benchmark/eval/pants_eval.py \
  --gt_dir $NIFTI/Te \
  --gt_pattern "{id}/label.nii.gz" \
  --gt_label 28 \
  --pred_dir $WORK/pred_test \
  --pred_label 2 \
  --ids $NIFTI/Te_ids.txt \
  --name UniSeg \
  --workers 16 \
  --out $WORK/eval
