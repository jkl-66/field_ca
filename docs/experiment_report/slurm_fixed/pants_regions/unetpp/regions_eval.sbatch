#!/bin/bash
#SBATCH --job-name=pants_unetpp28_eval
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/logs/pants_unetpp28_eval_%j.out

set -euo pipefail
cd /groups/bodymaps/hjin37/repro_fieldca
exec bash models/unetpp/regions_stage.sh eval "$1"