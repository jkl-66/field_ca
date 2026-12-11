# Sourced by the env scripts. usage inside: P=$(pb_prefix NAME "${1:-}"); pb_make_env "$P"
# Creates a conda environment at PREFIX (python 3.10) with the pinned PyTorch build. Requirements: `conda` on PATH and internet.
# PB_TORCH_INDEX selects the CUDA build of PyTorch (default cu121; e.g. .../whl/cu118 or .../whl/cu124).
set -euo pipefail
PB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PB_THIRD="$PB_ROOT/third_party"
PB_TORCH_INDEX="${PB_TORCH_INDEX:-https://download.pytorch.org/whl/cu121}"
pb_prefix() {   # pb_prefix NAME [PREFIX]: the given prefix, or the default <work>/envs/pb_NAME that pb.py looks for
  if [ -n "${2:-}" ]; then echo "$2"; else ${PB_PYTHON:-python3} "$PB_ROOT/pb.py" get env_prefix "$1"; fi
}
pb_make_env() {
  local prefix="$1"
  [ -n "$prefix" ] || { echo "no environment prefix (pb.py could not resolve the work directory?)"; exit 2; }
  mkdir -p "$(dirname "$prefix")"
  command -v conda >/dev/null || { echo "conda not found on PATH"; exit 1; }
  [ -x "$prefix/bin/python" ] || conda create -y -q -p "$prefix" python=3.10 pip
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$prefix"
  python -m pip install -q --upgrade pip
  # torch 2.5.1 on purpose: the nnU-Net v1 forks call torch.load() without weights_only, which fails from torch 2.6 on
  # torchvision (needed by timm, a dependency of the nnU-Net fork) comes from the same index so that both match the CUDA build
  python -m pip install -q torch==2.5.1 torchvision==0.20.1 --index-url "$PB_TORCH_INDEX"
}
pb_need() { [ -n "$(ls -A "$PB_THIRD/$1" 2>/dev/null)" ] || { echo "missing $PB_THIRD/$1: run bash pants_benchmark/setup/fetch_code.sh"; exit 1; }; }
pb_done() {
  echo
  echo "environment $1 ready at $2"
  echo "pb.py uses it automatically when it is at the default place (python3 pants_benchmark/pb.py check)."
  echo "For another place add to configs/site.yaml:  benchmark: {envs: {$1: \"export PATH=$2/bin:\$PATH\"}}"
}
