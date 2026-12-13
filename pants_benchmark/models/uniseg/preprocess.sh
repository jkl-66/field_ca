#!/bin/bash
# UniSeg: labels background / pancreas / lesion, then nnU-Net v1 planning and preprocessing
set -euo pipefail
W=$PB_WORK/3labels/uniseg; NP=$((PB_CPUS > 24 ? 24 : PB_CPUS))
export nnUNet_raw_data_base=$W/raw nnUNet_preprocessed=$W/preprocessed RESULTS_FOLDER=$W/results nnUNet_n_proc_DA=$((PB_CPUS > 4 ? PB_CPUS - 2 : 2))
python "$PB_ROOT/data/build_nnunet_raw.py" --format v1 --labels pancreas_lesion --nifti "$PB_NIFTI" --raw "$nnUNet_raw_data_base"
python "$PB_ROOT/data/nnunet_v1_preprocess.py" --pkg nnunet --task 901 --planner ExperimentPlanner3D_v21 --np $NP
# UniSeg_Trainer_DS fixes the pooling of the network to that of the released model, so the patch has to be the one of the released model
python "$PB_ROOT/models/uniseg/set_plan.py" "$nnUNet_preprocessed/Task901_PanTS/nnUNetPlansv2.1_plans_3D.pkl"
