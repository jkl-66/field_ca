#!/bin/bash
# Environment `nnunet`: the official PanTS nnU-Net fork (nnunetv2 2.8.1) installed editable from third_party.
# usage: bash pants_benchmark/envs/nnunet.sh /path/to/envs/pb_nnunet
source "$(dirname "$0")/_common.sh"
pb_need nnUNet-PanTS-regions
pb_make_env "${1:-}"
python -m pip install -q -e "$PB_THIRD/nnUNet-PanTS-regions"
python -m pip install -q numpy==1.26.4 nibabel==5.4.2 pyyaml
export nnUNet_extTrainer="$PB_THIRD/nnUNet-PanTS-regions/nnunetv2/custom_code"
python -c "
import nnunetv2, torch
from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name as f
print('nnunetv2', nnunetv2.__file__, '| torch', torch.__version__, 'cuda build', torch.version.cuda)
print('official trainer:', f('nnUNetTrainer_onlyMirror01_PanCrop'))"
pb_done nnunet "$1"
