#!/bin/bash
# UniSeg, step 1 of 3: code, environment, released weights. Run once on a login node (needs internet):
#   bash docs/experiment_report/slurm_fixed/uniseg_setup.sh
set -e

ROOT=/groups/bodymaps/hjin37
SHARED=$ROOT/repro_fieldca/pants_benchmark
ENV=$SHARED/envs/uniseg

export PB_THIRD=$ROOT/field_ca/pants_benchmark/third_party
export PB_WEIGHTS=$SHARED/weights
mkdir -p $PB_WEIGHTS $SHARED/logs

# the UniSeg repository at its pinned commit -> pants_benchmark/third_party/UniSeg
cd $ROOT/field_ca
bash pants_benchmark/setup/fetch_code.sh UniSeg

# environment: python 3.10, then the packages listed in models/uniseg/env.sh
conda create -y -p $ENV -c conda-forge python=3.10 pip
export PATH=$ENV/bin:$PATH
source pants_benchmark/models/uniseg/env.sh

# the model pre-trained on 11 tasks (Google Drive link of the UniSeg README), 257,175,607 bytes
python -m gdown -O $PB_WEIGHTS/UniSeg.model 1Ldgd5Ebc8VQrvGIpIgzUG2PTSDPUpEQJ
ls -l $PB_WEIGHTS/UniSeg.model
