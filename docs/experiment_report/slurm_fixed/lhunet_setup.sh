#!/bin/bash
# LHU-Net, step 1 of 3: environment, as in the repository's env_creation.sh (fixed versions). Run once on a login node:
#   bash docs/experiment_report/slurm_fixed/lhunet_setup.sh
# nnU-Net is v2.6.2, not the newest one: LHU-Net's files replace files of that version.
set -e

ROOT=/groups/bodymaps/hjin37
SHARED=$ROOT/repro_fieldca/pants_benchmark
ENV=$SHARED/envs/lhunet
THIRD=$ROOT/field_ca/pants_benchmark/third_party

cd $ROOT/field_ca
bash pants_benchmark/setup/fetch_code.sh LHUNet nnUNet_v2.6.2

# channels written out: conda does not always have default channels set
conda create -y -p $ENV -c conda-forge python=3.12 pip
conda install -y -p $ENV -c pytorch -c nvidia -c conda-forge pytorch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 pytorch-cuda=12.4
conda install -y -p $ENV -c nvidia/label/cuda-12.4.1 -c conda-forge cuda-toolkit
conda install -y -p $ENV -c conda-forge cudnn
conda install -y -p $ENV -c conda-forge gxx_linux-64=11      # g++ for the extension below: torch 2.5 needs g++ >= 9, the system one can be 8
export PATH=$ENV/bin:$PATH
export CUDA_HOME=$ENV
export CC=$ENV/bin/x86_64-conda-linux-gnu-gcc
export CXX=$ENV/bin/x86_64-conda-linux-gnu-g++
pip install monai==1.4.0 fvcore==0.1.5.post20221221 medpy==0.5.2

# nnU-Net with LHU-Net's files, as env_creation.sh does it
mkdir -p $ENV/src
cp -r $THIRD/nnUNet_v2.6.2 $ENV/src/nnUNet
cp -r $THIRD/LHUNet/src $THIRD/LHUNet/dcn $ENV/src/
cd $ENV/src
pip install -e nnUNet numpy==1.26.4       # monai 1.4.0 needs numpy<2

# deformable convolution (CUDA extension D3D): its setup.py only builds when a GPU is visible, so this one step runs on a GPU node;
# --no-build-isolation because the build imports the torch installed above
srun --partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=01:00:00 bash -c "cd $ENV/src/dcn && pip install --no-build-isolation ."

python src/move_files.py
