"""UNet++ trainer with the loss on ALL nested heads (deep supervision), for the PanTS benchmark.

Why this file exists: at the pinned commit of MrGiovanni/UNetPlusPlus, pytorch/nnunet/training/loss_functions/
deep_supervision.py computes `weights[0] * loss(x[-1], y[0])` and the loop over the other heads is commented out. In
training mode the network returns (X0_5, X0_4, X0_3, X0_2, X0_1), so x[-1] is the SHALLOWEST head X0_1, while inference
(do_ds = False) returns X0_5. With the committed loss the decoder path that produces the inference output receives no
gradient. This trainer changes nothing else: it only replaces the loss wrapper by the authors' own commented-out form,
sum over all heads against the full-resolution target (every UNet++ head is full resolution), with the trainer's weights
(ds_loss_weights is None in nnUNetPlusPlusTrainerV2, i.e. weight 1 for every head = the deep supervision of the paper).

It is copied into the UNet++ package by pants_benchmark/models/unetpp/env.sh because nnU-Net v1 only finds trainers inside
nnunet/training/network_training/.
"""
from torch import nn

from nnunet.training.network_training.nnUNetPlusPlusTrainerV2 import nnUNetPlusPlusTrainerV2


class AllHeadsLoss(nn.Module):
    def __init__(self, loss, weight_factors=None):
        super().__init__()
        self.loss = loss; self.weight_factors = weight_factors

    def forward(self, x, y):
        assert isinstance(x, (tuple, list)) and isinstance(y, (tuple, list))
        w = self.weight_factors if self.weight_factors is not None else [1] * len(x)
        l = w[0] * self.loss(x[0], y[0])
        for i in range(1, len(x)):
            if w[i] != 0:
                l = l + w[i] * self.loss(x[i], y[0])
        return l


class nnUNetPlusPlusTrainerV2_DS(nnUNetPlusPlusTrainerV2):
    def initialize(self, training=True, force_load_plans=False):
        first = not self.was_initialized
        super().initialize(training, force_load_plans)
        if first:
            self.loss = AllHeadsLoss(self.loss.loss, self.ds_loss_weights)      # unwrap MultipleOutputLoss2, keep DC+CE
