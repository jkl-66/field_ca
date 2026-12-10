#!/usr/bin/env python3
"""Put the OFFICIAL PanTS nnU-Net plans and fingerprint into nnUNet_preprocessed/<dataset> (instead of re-planning).

The official run was `nnUNetv2_plan_and_preprocess -d 3 -pl nnUNetPlannerResEncMIso1x1x1 -c 3d_fullres` on the native-spacing
images. Our images come from the 1 mm npz cache, so re-planning would change the patch size, the network topology and the
intensity statistics. Copying the released plans keeps all of them identical to the official model:
  spacing [1, 1, 1], patch [112, 128, 160], batch 2, ResidualEncoderUNet (6 stages), CTNormalization with the official
  foreground statistics (clip [-1000, 456], mean -260.73, std 439.69).
Only `dataset_name` is changed. dataset.json is copied from the raw dataset folder (it is the official one with numTraining set).
usage: python use_official_plans.py --raw RAW_DATASET_DIR --pre PREPROCESSED_DATASET_DIR
"""
import argparse, json, shutil
from pathlib import Path

A = Path(__file__).resolve().parent.parent.parent / 'assets' / 'official_nnunet'
PLANS = 'nnUNetResEncUNetMPlansIso1x1x1'

ap = argparse.ArgumentParser(); ap.add_argument('--raw', required=True); ap.add_argument('--pre', required=True)
a = ap.parse_args()
raw, pre = Path(a.raw), Path(a.pre); pre.mkdir(parents=True, exist_ok=True)
plans = json.loads((A / 'plans.json').read_text())
assert plans['plans_name'] == PLANS and plans['configurations']['3d_fullres']['patch_size'] == [112, 128, 160]
plans['dataset_name'] = raw.name
(pre / (PLANS + '.json')).write_text(json.dumps(plans, indent=1))
shutil.copyfile(A / 'dataset_fingerprint.json', pre / 'dataset_fingerprint.json')
shutil.copyfile(raw / 'dataset.json', pre / 'dataset.json')
print('official plans installed in', pre)
