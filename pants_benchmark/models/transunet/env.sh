pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -q numpy==1.26.4 scipy==1.15.3 ml-collections==1.0.0 medpy==0.5.2 h5py==3.12.1 SimpleITK==2.5.3
(cd "$PB_THIRD/TransUNet" && python -W ignore -c "from networks.vit_seg_modeling import VisionTransformer; from datasets.dataset_synapse import RandomGenerator; from utils import DiceLoss")
