# Sourced by lib/launch.sh. pb_env NAME creates $PB_WORK/envs/NAME from models/NAME/env.sh (or data/env.sh) once.
# No conda on the machine is needed: without one, Miniforge is installed under $PB_WORK. Caches stay out of $HOME.
export CONDA_PKGS_DIRS="$PB_WORK/cache/conda" PIP_CACHE_DIR="$PB_WORK/cache/pip" PYTHONNOUSERSITE=1 PYTHONUTF8=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export TMPDIR="$PB_WORK/cache/tmp" CONDA_ENVS_PATH="$PB_WORK/envs" XDG_CACHE_HOME="$PB_WORK/cache"      # nothing large in $HOME or /tmp
mkdir -p "$TMPDIR"
unset PYTHONPATH PYTHONHOME || true
pb_conda() {
  local c
  for c in "$PB_WORK/miniforge/bin/conda" "$(type -P conda || true)" "${CONDA_EXE:-}"; do
    [ -n "$c" ] && [ -x "$c" ] && { echo "$c"; return; }
  done
  local url="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-$(uname -m).sh"
  echo "installing Miniforge into $PB_WORK/miniforge" >&2
  curl -fsSL -o "$PB_WORK/cache/miniforge.sh" "$url" && bash "$PB_WORK/cache/miniforge.sh" -b -p "$PB_WORK/miniforge" >&2
  echo "$PB_WORK/miniforge/bin/conda"
}
pb_env() {
  local name=$1 script prefix="$PB_WORK/envs/$1" stamp log="$PB_WORK/logs/env_$1.log"
  script="$PB_ROOT/models/$name/env.sh"; [ "$name" = data ] && script="$PB_ROOT/data/env.sh"
  stamp=$(cat "$script" "$PB_ROOT/lib/env.sh" | cksum | cut -d' ' -f1)
  if [ "$(cat "$prefix/.ready" 2>/dev/null)" = "$stamp" ]; then echo "  environment $name: ready"; return; fi
  echo "  environment $name: installing (log: $log)"
  # a separate shell, so that `set -e` really stops at the first failing command (it is ignored inside `( ... ) || ...`)
  if ! PB_ENV="$prefix" bash -c '
    set -euo pipefail; source "$PB_ROOT/lib/env.sh"; PY=3.10
    [ -x "$PB_ENV/bin/python" ] || "$(pb_conda)" create -y -q -p "$PB_ENV" --override-channels -c conda-forge "python=$PY" pip
    export PATH="$PB_ENV/bin:$PATH"; source "$1"' _ "$script" > "$log" 2>&1; then
    echo "environment $name failed, last lines of $log:"; tail -25 "$log"; exit 1
  fi
  echo "$stamp" > "$prefix/.ready"; echo "  environment $name: ready"
  "$prefix/bin/python" -c "import sys; print('    python', sys.version.split()[0])"
  "$prefix/bin/python" -c "import torch; print('    torch', torch.__version__)" 2>/dev/null || true
}
