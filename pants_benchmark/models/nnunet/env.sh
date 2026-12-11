pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -q -e "$PB_THIRD/nnUNet-PanTS-regions"
pip install -q numpy==1.26.4 nibabel==5.4.2 pyyaml==6.0.3
nnUNet_extTrainer="$PB_THIRD/nnUNet-PanTS-regions/nnunetv2/custom_code" python -c "
from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name as f
assert f('nnUNetTrainer_onlyMirror01_PanCrop') is not None"
