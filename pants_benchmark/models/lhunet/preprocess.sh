#!/bin/bash
# LHU-Net: labels background / pancreas / lesion, then nnU-Net v2 planning and preprocessing. The trainer sets patch 64 x 128 x 128 and
# batch 2 itself; they are also written into the plan, so that prediction uses the trained patch.
set -euo pipefail
W=$PB_WORK/3labels/lhunet; NP=$((PB_CPUS > 24 ? 24 : PB_CPUS))
export nnUNet_raw=$W/raw nnUNet_preprocessed=$W/preprocessed nnUNet_results=$W/results nnUNet_n_proc_DA=$((PB_CPUS > 4 ? PB_CPUS - 2 : 2)) nnUNet_compile=False
python "$PB_ROOT/data/build_nnunet_raw.py" --format v2 --labels pancreas_lesion --nifti "$PB_NIFTI" --raw "$nnUNet_raw"
nnUNetv2_extract_fingerprint -d 901 -np $NP --clean
nnUNetv2_plan_experiment -d 901
python -c "
import json, sys
f = sys.argv[1]; p = json.load(open(f)); c = p['configurations']['3d_fullres']; c['patch_size'] = [64, 128, 128]; c['batch_size'] = 2
json.dump(p, open(f, 'w'), indent=4); print('3d_fullres: spacing', c['spacing'], 'patch', c['patch_size'])" "$nnUNet_preprocessed/Dataset901_PanTS/nnUNetPlans.json"
nnUNetv2_preprocess -d 901 -c 3d_fullres -np $NP
