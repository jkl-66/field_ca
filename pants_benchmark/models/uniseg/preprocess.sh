#!/bin/bash
# UniSeg: labels background / pancreas / lesion, then nnU-Net v1 planning and preprocessing
set -euo pipefail
W=$PB_WORK/3labels/uniseg; NP=$((PB_CPUS > 24 ? 24 : PB_CPUS))
export nnUNet_raw_data_base=$W/raw nnUNet_preprocessed=$W/preprocessed RESULTS_FOLDER=$W/results nnUNet_n_proc_DA=$((PB_CPUS > 4 ? PB_CPUS - 2 : 2))
python "$PB_ROOT/data/build_nnunet_raw.py" --format v1 --labels pancreas_lesion --nifti "$PB_NIFTI" --raw "$nnUNet_raw_data_base"
python "$PB_ROOT/data/nnunet_v1_preprocess.py" --pkg nnunet --task 901 --planner ExperimentPlanner3D_v21 --np $NP
# UniSeg_Trainer_DS fixes the pooling of the network to that of the released model, so the patch has to be the one of the released model
python - "$nnUNet_preprocessed/Task901_PanTS/nnUNetPlansv2.1_plans_3D.pkl" <<'PY'
import pickle, sys
import numpy as np
f = sys.argv[1]; p = pickle.load(open(f, 'rb')); s = p['plans_per_stage'][max(p['plans_per_stage'])]
s.update(patch_size=np.array([64, 192, 192]), batch_size=2, do_dummy_2D_data_aug=False, num_pool_per_axis=[4, 5, 5],
         pool_op_kernel_sizes=[[1, 2, 2]] + [[2, 2, 2]] * 4, conv_kernel_sizes=[[1, 3, 3]] + [[3, 3, 3]] * 5)
pickle.dump(p, open(f, 'wb')); print('patch', s['patch_size'], 'batch', s['batch_size'], 'spacing', s['current_spacing'])
PY
