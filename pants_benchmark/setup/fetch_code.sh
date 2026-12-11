#!/bin/bash
# Fetch every third-party repository at its pinned commit into pants_benchmark/third_party/<name> (run on a node with internet).
# They are git submodules of this repo; this script initialises them and falls back to plain clones where that fails.
# usage: bash pants_benchmark/setup/fetch_code.sh [NAME ...]      (no NAME = all rows of setup/repos.tsv)
set -uo pipefail
cd "$(dirname "$0")/../.."
T=pants_benchmark/third_party; mkdir -p $T; fail=0
while IFS=$'\t' read -r name url sha _; do
  case "$name" in ''|'#'*) continue ;; esac
  if [ $# -gt 0 ] && [[ ! " $* " =~ " $name " ]]; then continue; fi
  d=$T/$name
  if [ "$(git -C $d rev-parse HEAD 2>/dev/null)" != "$sha" ] || [ -z "$(ls -A $d 2>/dev/null)" ]; then
    git submodule update --init -- $d 2>/dev/null \
      || { rm -rf $d; git clone --quiet --filter=blob:none "$url" $d && git -C $d checkout --quiet "$sha"; }
  fi
  [ -z "$(git -C $d ls-files -d 2>/dev/null | head -1)" ] || git -C $d checkout --quiet -- .        # complete an interrupted checkout
  if [ "$(git -C $d rev-parse HEAD 2>/dev/null)" = "$sha" ]; then echo "ok      $name @ ${sha:0:10}"
  else echo "FAILED  $name (wanted $sha)"; fail=1; fi
done < pants_benchmark/setup/repos.tsv
exit $fail
