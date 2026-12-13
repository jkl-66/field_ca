#!/usr/bin/env python3
"""UniSeg: write the patch and pooling of the released UniSeg model into the nnU-Net plan.

UniSeg_Trainer_DS builds the network with the pooling of the released model, so the plan has to say the same.
The preprocessed images are not changed, only the plan file.

usage: python set_plan.py <nnUNet_preprocessed>/Task901_PanTS/nnUNetPlansv2.1_plans_3D.pkl
"""
import pickle
import sys

import numpy as np

plan_file = sys.argv[1]

with open(plan_file, 'rb') as f:
    plans = pickle.load(f)

last_stage = max(plans['plans_per_stage'])          # the full-resolution stage, the one 3d_fullres trains on
stage = plans['plans_per_stage'][last_stage]

stage['patch_size'] = np.array([64, 192, 192])
stage['batch_size'] = 2
stage['do_dummy_2D_data_aug'] = False
stage['num_pool_per_axis'] = [4, 5, 5]
stage['pool_op_kernel_sizes'] = [[1, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]]
stage['conv_kernel_sizes'] = [[1, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]]

with open(plan_file, 'wb') as f:
    pickle.dump(plans, f)

print('patch', stage['patch_size'], 'batch', stage['batch_size'], 'spacing', stage['current_spacing'])
