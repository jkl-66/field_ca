#!/bin/bash
# Environment `unetpp`: MrGiovanni/UNetPlusPlus pytorch/ (package `nnunet` 1.6.4, editable) + the benchmark trainer file.
# batchgenerators MUST be 0.21: the fork imports `from batchgenerators.dataloading import MultiThreadedAugmenter`, which
# later releases no longer export. (MedNeXt needs >= 0.23, hence the separate environment.)
# usage: bash pants_benchmark/envs/unetpp.sh [PREFIX]      (default prefix: <work>/envs/pb_unetpp, found by pb.py without configuration)
source "$(dirname "$0")/_common.sh"
pb_need UNetPlusPlus
P=$(pb_prefix unetpp "${1:-}"); pb_make_env "$P"
python -m pip install -q numpy==1.26.4 scipy==1.15.3 scikit-image==0.25.2 scikit-learn SimpleITK==2.5.3 nibabel==5.4.2 \
    pandas medpy==0.5.2 tifffile tqdm matplotlib pyyaml threadpoolctl future unittest2
python -m pip install -q --no-deps batchgenerators==0.21
python -m pip install -q --no-deps -e "$PB_THIRD/UNetPlusPlus/pytorch"
cp "$PB_ROOT/models/unetpp/nnUNetPlusPlusTrainerV2_DS.py" "$PB_THIRD/UNetPlusPlus/pytorch/nnunet/training/network_training/"
nnUNet_raw_data_base=/tmp nnUNet_preprocessed=/tmp RESULTS_FOLDER=/tmp python -c "
import nnunet, torch, importlib.metadata as m
from nnunet.training.network_training.nnUNetPlusPlusTrainerV2_DS import nnUNetPlusPlusTrainerV2_DS
print('nnunet', nnunet.__file__, '| batchgenerators', m.version('batchgenerators'), '| torch', torch.__version__)"
pb_done unetpp "$P"
