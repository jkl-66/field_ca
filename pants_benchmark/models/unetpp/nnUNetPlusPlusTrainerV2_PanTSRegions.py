"""UNet++ with the official PanTS overlapping foreground regions."""

import torch
from torch import nn
from torch.nn import functional as F

from nnunet.training.network_training.nnUNetPlusPlusTrainerV2_DS import (
    AllHeadsLoss, nnUNetPlusPlusTrainerV2_DS,
)


CLASS_ORDER = tuple(range(1, 29))
PANCREAS = (17, 18, 19, 20, 21, 28)


def region_target(labels):
    pancreas = torch.zeros_like(labels, dtype=torch.bool)
    for label in PANCREAS:
        pancreas |= labels == label
    return torch.stack([pancreas if c == 17 else labels == c for c in CLASS_ORDER], dim=1)


class RegionDiceBCE(nn.Module):
    def __init__(self, batch_dice):
        super().__init__()
        self.batch_dice = batch_dice

    def forward(self, logits, target):
        target = region_target(target[:, 0]).float()
        logits = logits.float()
        prob = logits.sigmoid()
        axes = tuple(range(2, prob.ndim))
        if self.batch_dice:
            axes = (0,) + axes
        intersection = (prob * target).sum(axes)
        size = prob.sum(axes) + target.sum(axes)
        dice = (2 * intersection + 1e-5) / (size + 1e-5)
        return F.binary_cross_entropy_with_logits(logits, target) + 1 - dice.mean()


class nnUNetPlusPlusTrainerV2_PanTSRegions(nnUNetPlusPlusTrainerV2_DS):
    regions_class_order = CLASS_ORDER

    def process_plans(self, plans):
        super().process_plans(plans)
        self.num_classes = len(CLASS_ORDER)

    def initialize_network(self):
        super().initialize_network()
        self.network.inference_apply_nonlin = torch.sigmoid

    def initialize(self, training=True, force_load_plans=False):
        first = not self.was_initialized
        super().initialize(training, force_load_plans)
        if first:
            self.loss = AllHeadsLoss(RegionDiceBCE(self.batch_dice), self.ds_loss_weights)

    @torch.no_grad()
    def run_online_evaluation(self, output, target):
        pred = output[0] > 0
        truth = region_target(target[0][:, 0])
        axes = (0,) + tuple(range(2, pred.ndim))
        tp = (pred & truth).sum(axes).cpu().numpy()
        fp = pred.sum(axes).cpu().numpy() - tp
        fn = truth.sum(axes).cpu().numpy() - tp
        self.online_eval_tp.append(tp)
        self.online_eval_fp.append(fp)
        self.online_eval_fn.append(fn)