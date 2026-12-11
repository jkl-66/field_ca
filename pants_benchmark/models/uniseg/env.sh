pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121      # 2.6 or newer cannot load v1 checkpoints
pip install -q numpy==1.26.4 scipy==1.15.3 scikit-image==0.25.2 scikit-learn==1.7.2 SimpleITK==2.5.3 nibabel==5.4.2 \
    pandas==2.3.3 medpy==0.5.2 tifffile tqdm matplotlib requests pyyaml==6.0.3 threadpoolctl future unittest2
pip install -q --no-deps batchgenerators==0.25.1 gdown==5.2.0 beautifulsoup4 soupsieve filelock
# as documented by UniSeg: install stock nnunet, then replace the package by the repository's Downstream/nnunet
pip install -q --no-deps nnunet==1.7.0
SP=$(python -c "import site; print(site.getsitepackages()[0])")
rm -rf "$SP/nnunet"; cp -r "$PB_THIRD/UniSeg/Downstream/nnunet" "$SP/nnunet"
cp "$PB_ROOT/models/uniseg/UniSeg_Trainer_DS_PanTS.py" "$SP/nnunet/training/network_training/"
nnUNet_raw_data_base=/tmp nnUNet_preprocessed=/tmp RESULTS_FOLDER=/tmp python -c "
from nnunet.training.network_training.UniSeg_Trainer_DS_PanTS import UniSeg_Trainer_DS_PanTS"
