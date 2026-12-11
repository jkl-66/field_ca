pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121      # 2.6 or newer cannot load v1 checkpoints
pip install -q numpy==1.26.4 scipy==1.15.3 scikit-image==0.25.2 scikit-learn==1.7.2 SimpleITK==2.5.3 nibabel==5.4.2 \
    pandas==2.3.3 medpy==0.5.2 tifffile tqdm matplotlib requests pyyaml==6.0.3 threadpoolctl future unittest2 ml-collections==1.0.0 \
    fvcore==0.1.5.post20221221 omegaconf==2.3.0
pip install -q --no-deps batchgenerators==0.25.1 nnunet==1.7.0         # the repository installs stock nnunet without a version
# builds the network once with the model settings of the config, so that a missing package shows up here and not in the GPU job
(cd "$PB_THIRD/3D-TransUNet" && nnUNet_raw_data_base=/tmp nnUNet_preprocessed=/tmp RESULTS_FOLDER=/tmp python -W ignore -c "
import os, torch, yaml
from nn_transunet.trainer.nnUNetTrainerV2_DDP import nnUNetTrainerV2_DDP, Generic_TransUNet_max_ppbp
p = yaml.safe_load(open(os.environ['PB_ROOT'] + '/models/transunet3d/decoder_only.yaml'))['model_params']; nn = torch.nn
n = Generic_TransUNet_max_ppbp(1, 32, 3, 5, 2, 2, nn.Conv3d, nn.InstanceNorm3d, None, nn.Dropout3d, {'p': 0, 'inplace': True}, nn.LeakyReLU, None, False, False,
                               lambda x: x, None, [[2, 2, 2]] * 5, [[3, 3, 3]] * 6, False, True, True, patch_size=[64, 64, 64], **p)
print('network: %.1f M parameters' % (sum(x.numel() for x in n.parameters()) / 1e6))")
