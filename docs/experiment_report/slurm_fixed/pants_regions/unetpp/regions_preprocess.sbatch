#!/bin/bash
#SBATCH --job-name=pants_unetpp28_pre
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=6
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --output=/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/logs/pants_unetpp28_pre_%j.out

set -euo pipefail
cd /groups/bodymaps/hjin37/repro_fieldca
exec bash models/unetpp/regions_stage.sh preprocess