export PIP_CONFIG_FILE=/dev/null
unset PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_TRUSTED_HOST
pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://pypi.org/simple      # 2.6 or newer cannot load v1 checkpoints
pip install -q numpy==1.26.4 scipy==1.15.3 scikit-image==0.25.2 scikit-learn==1.7.2 SimpleITK==2.5.3 nibabel==5.4.2 \
    pandas==2.3.3 medpy==0.5.2 tifffile tqdm matplotlib requests pyyaml==6.0.3 threadpoolctl future unittest2
pip install -q --no-deps batchgenerators==0.21                          # the fork needs this old release
pip install -q --no-deps -e "$PB_THIRD/UNetPlusPlus/pytorch"            # package `nnunet` 1.6.4 with the UNet++ network
cp "$PB_ROOT/models/unetpp/nnUNetPlusPlusTrainerV2_DS.py" "$PB_THIRD/UNetPlusPlus/pytorch/nnunet/training/network_training/"
nnUNet_raw_data_base=/tmp nnUNet_preprocessed=/tmp RESULTS_FOLDER=/tmp python -c "
from nnunet.training.network_training.nnUNetPlusPlusTrainerV2_DS import nnUNetPlusPlusTrainerV2_DS"
