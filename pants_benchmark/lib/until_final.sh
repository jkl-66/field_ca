# until_final FILE COMMAND...: run a repository's own training command, unchanged, until it has written its final weights FILE.
# nnU-Net's commands go on after the training and predict the validation cases. With all cases used for training (fold `all`) these
# are all training cases, which would take days of GPU time, so the command is stopped there.
until_final() {
  local final=$1 pid; shift
  if [ -f "$final" ]; then echo "TRAINING ALREADY FINISHED: $final"; return 0; fi
  echo "command: $*"
  setsid "$@" & pid=$!
  trap 'kill -TERM -- -'$pid' 2>/dev/null || true' EXIT
  while kill -0 "$pid" 2>/dev/null; do
    if [ -f "$final" ]; then sleep 120; kill -TERM -- "-$pid" 2>/dev/null || true; sleep 15; kill -KILL -- "-$pid" 2>/dev/null || true; break; fi
    sleep 20
  done
  wait "$pid" || true
  if [ -f "$final" ]; then echo "TRAINING FINISHED: $final"; else echo "the training command stopped without $final"; return 1; fi
}
