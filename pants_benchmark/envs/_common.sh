# Sourced by the env scripts. usage inside: pb_make_env PREFIX
# Creates a conda environment at PREFIX (python 3.10) with the pinned PyTorch build. Requirements: `conda` on PATH and internet.
# PB_TORCH_INDEX selects the CUDA build of PyTorch (default cu121; e.g. .../whl/cu118 or .../whl/cu124).
set -euo pipefail
PB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PB_THIRD="$PB_ROOT/third_party"
PB_TORCH_INDEX="${PB_TORCH_INDEX:-https://download.pytorch.org/whl/cu121}"
pb_make_env() {
  local prefix="$1"
  [ -n "$prefix" ] || { echo "usage: bash $0 /path/to/env_prefix"; exit 2; }
  command -v conda >/dev/null || { echo "conda not found on PATH"; exit 1; }
  [ -x "$prefix/bin/python" ] || conda create -y -q -p "$prefix" python=3.10 pip
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$prefix"
  python -m pip install -q --upgrade pip
  python -m pip install -q torch==2.5.1 --index-url "$PB_TORCH_INDEX"
}
pb_need() { [ -n "$(ls -A "$PB_THIRD/$1" 2>/dev/null)" ] || { echo "missing $PB_THIRD/$1: run bash pants_benchmark/setup/fetch_code.sh"; exit 1; }; }
pb_done() {
  echo
  echo "environment ready. Add to configs/site.yaml under benchmark.envs:"
  echo "  $1: \"source $(conda info --base)/etc/profile.d/conda.sh && conda activate $2\""
}
