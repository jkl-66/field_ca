#!/bin/bash
#SBATCH --job-name=pants_unetpp28_test
#SBATCH --partition=gpu
#SBATCH --gres=gpu:T4:1
#SBATCH --exclude=gpu115
#SBATCH --array=0-11%4
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/logs/pants_unetpp28_test_%A_%a.out

set -euo pipefail
cd /groups/bodymaps/hjin37/repro_fieldca
exec bash models/unetpp/regions_stage.sh predict