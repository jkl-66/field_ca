#!/bin/bash
#SBATCH --job-name=pants_unetpp28_train
#SBATCH --partition=gpua100
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=10-00:00:00
#SBATCH --output=/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/logs/pants_unetpp28_train_%j.out

set -euo pipefail
cd /groups/bodymaps/hjin37/repro_fieldca
exec bash models/unetpp/regions_stage.sh train