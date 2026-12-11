"""LHU-Net on PanTS: the authors' configuration for abdominal CT (lhunetSynapseTrainer) without any change: patch 64 x 128 x 128,
batch 2, SGD 0.003 (Nesterov 0.99, wd 3e-5, poly 0.9), 1000 epochs x 250 iterations, no deep supervision, no mixed precision.
Dice and cross-entropy are weighted 1:1, as in the paper (the code's 0.35/0.65 applies to dataset id 700 only)."""
from nnunetv2.training.nnUNetTrainer.lhunetSynapseTrainer import lhunetSynapseTrainer


class lhunetPanTSTrainer(lhunetSynapseTrainer):
    pass
