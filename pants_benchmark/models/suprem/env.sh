pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -q monai==0.9.0 numpy==1.26.4 scipy==1.15.3 einops==0.8.0 nibabel==5.4.2 SimpleITK==2.5.3 tensorboardX==2.6.2.2 tqdm       # monai: the version of the README
(cd "$PB_THIRD/SuPreM/target_applications/pancreas_tumor_detection" && python -W ignore -c "import train")
