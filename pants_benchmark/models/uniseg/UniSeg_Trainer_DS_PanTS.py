"""UniSeg_Trainer_DS (the official fine-tuning trainer: SGD 0.01, 100 epochs x 250 iterations) for PanTS. Two things change:
  * the pre-trained weights are read from $PB_WEIGHTS/UniSeg.model instead of the path hard-coded in the official file;
  * the patch is the one UniSeg was pre-trained with, 64 x 192 x 192. The trainer fixes the pooling to [1,2,2], 4 x [2,2,2]
    whatever the planner says, so the planner's patch for 1 mm data (sides not divisible by 16, 32, 32) cannot be used."""
import os

import numpy as np
import torch

from nnunet.training.network_training.UniSeg_Trainer_DS import UniSeg_Trainer_DS


class UniSeg_Trainer_DS_PanTS(UniSeg_Trainer_DS):
    def process_plans(self, plans):
        super().process_plans(plans)
        self.patch_size = np.array([64, 192, 192]).astype(int); self.batch_size = 2; self.do_dummy_2D_aug = False

    def initialize_network(self):
        self.load_pretrain_weight = False
        super().initialize_network()
        # same rule as in the official trainer: all shared layers, without the channel of the task-specific prompt
        pre = torch.load(os.path.join(os.environ['PB_WEIGHTS'], 'UniSeg.model'), map_location='cpu', weights_only=False)['state_dict']
        net = self.network.state_dict(); use = {k: v for k, v in pre.items() if k in net}
        use['tu.0.weight'] = use['tu.0.weight'][:-1]
        bad = [k for k, v in use.items() if v.shape != net[k].shape]       # output layers of another class count, if any
        for k in bad: use.pop(k)
        net.update(use); self.network.load_state_dict(net)
        self.print_to_log_file('UniSeg weights: %d of %d layers loaded, other shape: %s' % (len(use), len(net), bad))
