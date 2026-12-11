pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -q numpy==1.26.4 scipy==1.15.3 monai==1.3.0 einops==0.8.0 nibabel==5.4.2 SimpleITK==2.5.3
(cd "$PB_THIRD/SuPreM/target_applications/totalsegmentator" && python -c "from model.SwinUNETR import SwinUNETR; from optimizers.lr_scheduler import LinearWarmupCosineAnnealingLR")
