pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121      # 2.6 or newer cannot load v1 checkpoints
pip install -q numpy==1.26.4 scipy==1.15.3 scikit-image==0.25.2 scikit-learn==1.7.2 SimpleITK==2.5.3 nibabel==5.4.2 \
    pandas==2.3.3 medpy==0.5.2 tifffile tqdm matplotlib requests pyyaml==6.0.3 threadpoolctl future unittest2
pip install -q --no-deps batchgenerators==0.25.1
pip install -q --no-deps -e "$PB_THIRD/MedNeXt"
pip install -q --no-deps nnunet==1.7.0                                  # MedNeXt imports its preprocessor from stock nnunet
nnUNet_raw_data_base=/tmp nnUNet_preprocessed=/tmp RESULTS_FOLDER=/tmp python -c "
import nnunet.preprocessing.preprocessing
from nnunet_mednext.training.network_training.MedNeXt.nnUNetTrainerV2_MedNeXt import nnUNetTrainerV2_MedNeXt_L_kernel3"
