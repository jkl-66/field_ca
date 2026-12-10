# Sourced by 05_smoke.sh and 20_launch_all.sh: submit several models so that the two nnU-Net v1 models (unetpp, mednext),
# which share one raw/cropped folder, never preprocess at the same time.
#   pb_chain MODEL ...     uses PB_AFTER (optional job id every chain waits for); prints the lines of 10_train_eval.sh
pb_chain() {
  local after="${PB_AFTER:-}" v1_pre="" out m
  for m in "$@"; do
    case $m in
      unetpp|mednext)
        out=$(PB_AFTER="${v1_pre:-$after}" bash pants_benchmark/run/10_train_eval.sh "$m") || { echo "$out"; echo "submission of $m stopped (see the error above)"; return 1; }
        echo "$out"
        v1_pre=$(echo "$out" | awk '/ preprocess -> job /{print $NF}') ;;
      *) PB_AFTER="$after" bash pants_benchmark/run/10_train_eval.sh "$m" ;;
    esac
  done
}
