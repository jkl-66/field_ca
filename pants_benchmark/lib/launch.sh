#!/bin/bash
# Complete training of ONE model, started on a login node by train/<model>.sh:
#   1. fetch the model's original code (pinned commit)      2. create its environment      3. download the labels (once) and its pre-trained weights
#   4. submit: data preparation (shared by all models, once) -> preprocessing -> training
# Everything that is already done, or already queued by another model, is skipped or waited for. Running the same script
# again is safe: it continues from the last checkpoint. Clusters limit the run time of one job, so a training job queues one
# successor when it starts; the successor continues the training only if the job reaches the time limit (lib/slurm.py --chain).
set -euo pipefail
M=$1
export PB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(dirname "$PB_ROOT")"; cd "$REPO"
source "${PB_CONFIG:-$PB_ROOT/config.sh}"
export PB_DATA_DIR PB_TRAIN_CSV PB_TEST_CSV PB_WORK PB_NIFTI="${PB_NIFTI:-$PB_WORK/nifti}" PB_THIRD="$PB_ROOT/third_party" PB_WEIGHTS="$PB_WORK/weights"
say() { echo "[$M] $*"; }
# defaults, overridden by models/<M>/job.conf
REPOS=""; PRE_NAME=pants_${M}_pre; PRE_CPUS=32; PRE_MEM=240; PRE_HOURS=48; CPUS=16; MEM=96; GPU_MEM=24; HOURS=72; GPU_TYPE=""
source "$PB_ROOT/models/$M/job.conf"
GPU_TYPE=${PB_GPU_TYPE:-$GPU_TYPE}            # GPU type for the training job (e.g. a800); empty = any GPU with GPU_MEM GB
DATA_CPUS=${PB_DATA_CPUS:-32}
DATA_MEM=${PB_DATA_MEM:-160}
DATA_HOURS=${PB_DATA_HOURS:-48}

[ -d "$PB_DATA_DIR" ] || { say "not found: $PB_DATA_DIR (pants_benchmark/config.sh)"; exit 1; }
command -v sbatch >/dev/null || { say "sbatch not found: run this on a Slurm login node"; exit 1; }
mkdir -p "$PB_WORK"/{status,logs,envs,weights,cache}
if [ -f "$PB_NIFTI/.done" ]; then touch "$PB_WORK/status/pants_data.done"; fi      # prepared cases are shared: any output folder may have made them
if [ -n "$(squeue -h -u "$USER" -n "pants_${M}_train" -o %i)" ]; then say "training is already queued or running:"; squeue -u "$USER" -n "pants_${M}_train"; exit 0; fi

say "1/4 code"
bash "$PB_ROOT/setup/fetch_code.sh" $REPOS
source "$PB_ROOT/lib/env.sh"
say "2/4 environments"
pb_env data; pb_env "$M"
say "3/4 labels and pre-trained weights"
[ -f "$PB_WORK/status/pants_data.done" ] || bash "$PB_ROOT/data/get_labels.sh"
if [ -f "$PB_ROOT/models/$M/weights.sh" ]; then bash "$PB_ROOT/models/$M/weights.sh"; else say "none (trained from scratch)"; fi

say "4/4 jobs"
SL="python3 $PB_ROOT/lib/slurm.py"
# a CPU step shared by name: done -> nothing; already queued (e.g. by another model) -> wait for it; otherwise submit it
step() {   # step NAME ENV CPUS MEM HOURS DEPENDENCY COMMAND   -> sets JOB (empty when the step is already done)
  local name=$1 env=$2 cpus=$3 mem=$4 hours=$5 dep=$6 cmd=$7
  JOB=""
  [ -f "$PB_WORK/status/$name.done" ] && { say "$name: done"; return; }
  JOB=$(squeue -h -u "$USER" -n "$name" -o %i | head -1)
  [ -n "$JOB" ] && { say "$name: already queued as job $JOB"; return; }
  JOB=$($SL --name "$name" --env "$PB_WORK/envs/$env" --cpus "$cpus" --mem "$mem" --hours "$hours" ${dep:+--afterok $dep} \
        -- "$cmd; touch $PB_WORK/status/$name.done")          # not &&: a failing command has to stop the job (set -e)
  say "$name: submitted as job $JOB"
}
step pants_data data "$DATA_CPUS" "$DATA_MEM" "$DATA_HOURS" "" "python $PB_ROOT/data/prepare.py && touch $PB_NIFTI/.done"; DATA=$JOB
step "$PRE_NAME" "$M" "$PRE_CPUS" "$PRE_MEM" "$PRE_HOURS" "$DATA" "bash $PB_ROOT/models/$M/preprocess.sh"; PRE=${JOB:-$DATA}
T=$PB_WORK/status/pants_${M}_train
if [ -f "$T.done" ]; then say "pants_${M}_train: finished already"; exit 0; fi
[ -f "$T.failed" ] && say "pants_${M}_train: failed before; trying again" && rm -f "$T.failed" "$T.links"
$SL --name "pants_${M}_train" --env "$PB_WORK/envs/$M" --gpu-mem "$GPU_MEM" ${GPU_TYPE:+--gpu-type "$GPU_TYPE"} --cpus "$CPUS" --mem "$MEM" --hours "$HOURS" --chain \
    ${PRE:+--afterok $PRE} -- "bash $PB_ROOT/models/$M/train.sh" | sed "s/^/[$M] pants_${M}_train: submitted as job /"
say "logs: $PB_WORK/logs/pants_${M}_*.out      queue: squeue -u $USER"
