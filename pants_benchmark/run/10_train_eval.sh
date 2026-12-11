#!/bin/bash
# One model, end to end: raw -> preprocess -> train (chained segments, each resumes) -> predict (array) -> eval.
# usage: bash pants_benchmark/run/10_train_eval.sh MODEL [STAGE ...]
#   MODEL   nnunet | unetpp | mednext            (stages are implemented in models/MODEL/stage.sh)
#   STAGE   any subset, in order, of: raw preprocess train train_k5 predict eval     (default: raw preprocess train predict eval)
#           train_k5 exists for mednext only (kernel 5 from the finished kernel-3 model; then PB_MEDNEXT_KERNEL=5 for predict/eval)
# Every stage is safe to re-submit: finished work is detected and skipped, training continues from its last checkpoint.
# If the last training segment hits the wall time, predict/eval are cancelled by Slurm; run `... MODEL train predict eval` again.
# Options (environment): PB_AFTER=jobid (start after another job), PB_PARTS=4 (prediction array size),
#   PB_PRE_CPUS=32 PB_PRE_MEM=200G (preprocessing job), PB_TRAIN_CPUS=16 PB_TRAIN_MEM=96G (training job),
#   PB_GPU_TIME=48:00:00 PB_SEGMENTS=4 (override gpu_time / segments of the configuration),
#   PB_V1_UNPACK=1 (unetpp, mednext: unpack preprocessed data to .npy; default is to read the compressed files),
#   PB_MEDNEXT_SIZE=S|B|M|L PB_MEDNEXT_KERNEL=3|5 PB_UNETPP_TRAINER=... PB_NPROC_DA=12 (see models/*/stage.sh).
# Every PB_* variable set when a job is submitted is written into its job script, so a job does not depend on the
# environment of the shell that submitted it.
#   smoke test only: PB_LIMIT=6 PB_SMOKE_EPOCHS=2 PB_SMOKE_ITERS=20 PB_DATASET_ID=991; PB_SMOKE_BATCH=1 for GPUs below 16 GB;
#                    PB_DEVICE=cpu runs the nnU-Net prediction stage without a GPU
set -euo pipefail
cd "$(dirname "$0")/../.."
PB="${PB_PYTHON:-python3} pants_benchmark/pb.py"
MODEL=$1; shift; STAGES=("$@"); [ ${#STAGES[@]} -gt 0 ] || STAGES=(raw preprocess train predict eval)
[ -f pants_benchmark/models/$MODEL/stage.sh ] || { echo "unknown model $MODEL"; exit 2; }
ENV=$MODEL                                   # one environment per model (envs/$MODEL.sh creates it)
GPU_TIME=${PB_GPU_TIME:-$($PB get gpu_time 48:00:00)}; SEG=${PB_SEGMENTS:-$($PB get segments 4)}; PARTS=${PB_PARTS:-4}
S='bash $PB_ROOT/models/'$MODEL'/stage.sh'
prev=${PB_AFTER:-}; dep() { [ -n "$prev" ] && echo "--after $prev" || true; }
for st in "${STAGES[@]}"; do
  case $st in
    raw)        prev=$($PB submit --name pb_${MODEL}_raw --env $ENV --cpus 2 --mem 8G --time 01:00:00 $(dep) -- "$S raw") ;;
    preprocess) prev=$($PB submit --name pb_${MODEL}_pre --env $ENV --cpus ${PB_PRE_CPUS:-32} --mem ${PB_PRE_MEM:-200G} --time 48:00:00 $(dep) -- "$S preprocess") ;;
    train|train_k5)
      for i in $(seq 1 $SEG); do
        if [ $i = 1 ]; then d=$(dep); else d="--afterany $prev"; fi
        prev=$($PB submit --name pb_${MODEL}_${st}_$i --env $ENV --gpu --cpus ${PB_TRAIN_CPUS:-16} --mem ${PB_TRAIN_MEM:-96G} --time $GPU_TIME $d -- "$S $st")
      done ;;
    predict)    prev=$($PB submit --name pb_${MODEL}_pred --env $ENV --gpu --cpus 8 --mem 64G --time 24:00:00 --array 0-$((PARTS-1)) $(dep) -- "PB_PARTS=$PARTS $S predict") ;;
    eval)       prev=$($PB submit --name pb_${MODEL}_eval --env base --cpus 16 --mem 64G --time 04:00:00 $(dep) -- "$S eval") ;;
    *) echo "unknown stage $st"; exit 2 ;;
  esac
  echo "$MODEL $st -> job $prev"
done
