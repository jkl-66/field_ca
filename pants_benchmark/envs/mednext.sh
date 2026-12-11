#!/bin/bash
# Environment `mednext`: MIC-DKFZ/MedNeXt (package `nnunet_mednext`, entry points mednextv1_*), installed editable.
# usage: bash pants_benchmark/envs/mednext.sh [PREFIX]      (default prefix: <work>/envs/pb_mednext, found by pb.py without configuration)
source "$(dirname "$0")/_common.sh"
pb_need MedNeXt
P=$(pb_prefix mednext "${1:-}"); pb_make_env "$P"
python -m pip install -q numpy==1.26.4 scipy==1.15.3 scikit-image==0.25.2 scikit-learn SimpleITK==2.5.3 nibabel==5.4.2 \
    pandas medpy==0.5.2 tifffile tqdm matplotlib requests pyyaml threadpoolctl future unittest2
python -m pip install -q --no-deps batchgenerators==0.25.1
python -m pip install -q --no-deps -e "$PB_THIRD/MedNeXt"
# MedNeXt looks its preprocessor class up under the module name "nnunet.preprocessing" (experiment_planning/
# experiment_planner_baseline_3DUNet.py, run_preprocessing), so the stock nnU-Net v1 package it was forked from (1.7.0)
# has to be importable next to it; without it mednextv1_plan_and_preprocess stops with "No module named 'nnunet'".
python -m pip install -q --no-deps nnunet==1.7.0
nnUNet_raw_data_base=/tmp nnUNet_preprocessed=/tmp RESULTS_FOLDER=/tmp python -c "
import nnunet_mednext, nnunet.preprocessing.preprocessing, torch, importlib.metadata as m
from nnunet_mednext.training.network_training.MedNeXt.nnUNetTrainerV2_MedNeXt import nnUNetTrainerV2_MedNeXt_L_kernel3
print('mednext', nnunet_mednext.__file__, '| batchgenerators', m.version('batchgenerators'), '| torch', torch.__version__)"
pb_done mednext "$P"
