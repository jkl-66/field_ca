#!/bin/bash
# LHU-Net (xmindflow/LHUNet on nnU-Net v2.6.2).                               run.sh preprocess|train   (called by lib/launch.sh)
set -euo pipefail
W=$PB_WORK/lhunet; DS=Dataset901_PanTS
export nnUNet_raw=$W/raw nnUNet_preprocessed=$W/preprocessed nnUNet_results=$W/results nnUNet_n_proc_DA=$((PB_CPUS > 4 ? PB_CPUS - 2 : 2)) nnUNet_compile=False
export LD_LIBRARY_PATH=$PB_WORK/envs/lhunet/lib:${LD_LIBRARY_PATH:-}
case $1 in
  preprocess)   # stock planner; patch and batch are then set to LHU-Net's, so that prediction tiles with the trained patch
    NP=$((PB_CPUS > 24 ? 24 : PB_CPUS))
    python "$PB_ROOT/data/build_nnunet_raw.py" --format v2 --plain_labels --nifti "$PB_NIFTI" --raw "$nnUNet_raw"
    nnUNetv2_extract_fingerprint -d 901 -np $NP --clean
    nnUNetv2_plan_experiment -d 901
    python -c "
import json, sys
f = sys.argv[1]; p = json.load(open(f)); c = p['configurations']['3d_fullres']; c['patch_size'] = [64, 128, 128]; c['batch_size'] = 2
json.dump(p, open(f, 'w'), indent=4); print('3d_fullres: spacing', c['spacing'], 'patch', c['patch_size'])" "$nnUNet_preprocessed/$DS/nnUNetPlans.json"
    nnUNetv2_preprocess -d 901 -c 3d_fullres -np $NP ;;
  train)
    python "$PB_ROOT/models/lhunet/train.py" ;;
esac
