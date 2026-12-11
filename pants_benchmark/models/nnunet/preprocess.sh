#!/bin/bash
# nnU-Net: official PanTS labels (28), official plans and intensity statistics (assets/official_nnunet) instead of planning again
set -euo pipefail
W=$PB_WORK/nnunet; DS=Dataset901_PanTS; NP=$((PB_CPUS > 24 ? 24 : PB_CPUS))
export nnUNet_raw=$W/raw nnUNet_preprocessed=$W/preprocessed nnUNet_results=$W/results nnUNet_n_proc_DA=$((PB_CPUS > 4 ? PB_CPUS - 2 : 2))
python "$PB_ROOT/data/build_nnunet_raw.py" --format v2 --labels official --nifti "$PB_NIFTI" --raw "$nnUNet_raw"
python "$PB_ROOT/models/nnunet/use_official_plans.py" --raw "$nnUNet_raw/$DS" --pre "$nnUNet_preprocessed/$DS"
nnUNetv2_preprocess -d 901 -plans_name nnUNetResEncUNetMPlansIso1x1x1 -c 3d_fullres -np $NP
