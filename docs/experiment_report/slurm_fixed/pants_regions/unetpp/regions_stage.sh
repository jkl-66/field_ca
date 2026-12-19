#!/bin/bash
set -euo pipefail
model_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repro=$(cd "$model_dir/../.." && pwd)
p="$repro/../field_ca/pants_benchmark"
w="$model_dir/work/28regions"
task=Task902_PanTSRegions
trainer=nnUNetPlusPlusTrainerV2_PanTSRegions
plan=nnUNetPlansv2.1
cpus=${SLURM_CPUS_PER_TASK:-4}

unset PYTHONHOME LD_LIBRARY_PATH TORCH_FORCE_WEIGHTS_ONLY_LOAD
export PATH="$model_dir/work/envs/unetpp/bin:$PATH" PYTHONPATH="$w/source"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export nnUNet_raw_data_base="$w/raw" nnUNet_preprocessed="$w/preprocessed" RESULTS_FOLDER="$w/results"
export nnUNet_n_proc_DA=$((cpus > 4 ? cpus - 2 : 2))

case "${1:?Pass preprocess, train, predict or eval}" in
    preprocess)
        mkdir -p "$w/source"
        cp -a "$p/third_party/UNetPlusPlus/pytorch/nnunet" "$w/source/"
        cp "$p/models/unetpp/"nnUNetPlusPlusTrainerV2_{DS,PanTSRegions}.py "$w/source/nnunet/training/network_training/"
        python "$p/data/build_nnunet_raw.py" --format v1 --id 902 --name PanTSRegions --labels official \
            --nifti "$repro/pants_benchmark/nifti" --raw "$nnUNet_raw_data_base"
        exec python "$p/data/nnunet_v1_preprocess.py" --pkg nnunet --task 902 --planner ExperimentPlanner3D_v21 \
            --np "$cpus" --disk-intensity-stats
        ;;
    train)
        source "$p/lib/until_final.sh"
        out="$RESULTS_FOLDER/nnUNet/3d_fullres/$task/${trainer}__${plan}/all"
        resume=()
        [[ ! -s "$out/model_latest.model" ]] || resume=(-c)
        until_final "$out/model_final_checkpoint.model.pkl" nnUNet_train 3d_fullres "$trainer" "$task" all \
            --use_compressed_data "${resume[@]}"
        ;;
    predict)
        exec nnUNet_predict -i "$nnUNet_raw_data_base/nnUNet_raw_data/$task/imagesTs" \
            -o "$w/test-$SLURM_ARRAY_JOB_ID/shard-$SLURM_ARRAY_TASK_ID/pred" \
            -t "$task" -tr "$trainer" -m 3d_fullres -p "$plan" -f all -chk model_final_checkpoint \
            --disable_tta --all_in_gpu False --part_id "$SLURM_ARRAY_TASK_ID" --num_parts "$SLURM_ARRAY_TASK_COUNT" \
            --num_threads_preprocessing 1 --num_threads_nifti_save 1
        ;;
    eval)
        run_id=${2:?Pass the test array job ID}
        [[ "$run_id" =~ ^[0-9]+$ ]]
        unset PYTHONPATH
        exec bash "$repro/models/uniseg/eval_raw.sh" "$w/test-$run_id" "$cpus" 'UNet++ (28 PanTS regions)' 28
        ;;
    *) exit 2 ;;
esac