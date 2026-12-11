# LHU-Net's env_creation.sh with every version fixed. Its files replace parts of nnU-Net v2.6.2 (later versions do not fit).
# CUDA compiler and g++ for the extension below; the override lets conda install them on a login node without a GPU
CONDA_OVERRIDE_CUDA=12.4 "$(pb_conda)" install -y -q -p "$PB_ENV" --override-channels -c conda-forge cuda-version=12.4 cuda-nvcc cuda-cudart-dev libcublas-dev libcusparse-dev libcusolver-dev "gxx_linux-64=11"
pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
S="$PB_ENV/src"; rm -rf "$S"; mkdir -p "$S"
cp -r "$PB_THIRD/nnUNet_v2.6.2" "$S/nnUNet"; cp -r "$PB_THIRD/LHUNet/src" "$PB_THIRD/LHUNet/dcn" "$S/"
(cd "$S" && python src/move_files.py)
cp "$PB_ROOT/models/lhunet/lhunetPanTSTrainer.py" "$S/nnUNet/nnunetv2/training/nnUNetTrainer/"
pip install -q -e "$S/nnUNet" monai==1.4.0 fvcore==0.1.5.post20221221 medpy==0.5.2 timm==1.0.12 setuptools==75.8.0 wheel ninja numpy==1.26.4 nibabel==5.4.2 pyyaml==6.0.3
# the deformable convolution (CUDA extension D3D). Its setup.py insists on a visible GPU, which a login node does not have;
# compiling does not need one.
export CUDA_HOME="$PB_ENV" TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0+PTX" CC="$PB_ENV/bin/x86_64-conda-linux-gnu-gcc" CXX="$PB_ENV/bin/x86_64-conda-linux-gnu-g++"
T="$PB_ENV/targets/x86_64-linux"; export NVCC_PREPEND_FLAGS="-ccbin $CXX" CPATH="$T/include" LIBRARY_PATH="$T/lib:$PB_ENV/lib"      # conda-forge's CUDA layout
(cd "$S/dcn" && rm -rf build && python -c "
import sys, torch, setuptools
torch.cuda.is_available = lambda: True
sys.argv = ['setup.py', 'install', '--single-version-externally-managed', '--record', 'record.txt']
exec(compile(open('setup.py').read(), 'setup.py', 'exec'), {'__name__': '__main__', '__file__': 'setup.py'})")
nnUNet_raw=/tmp nnUNet_preprocessed=/tmp nnUNet_results=/tmp python -c "
import torch, D3D
from nnunetv2.training.nnUNetTrainer.lhunetPanTSTrainer import lhunetPanTSTrainer"
