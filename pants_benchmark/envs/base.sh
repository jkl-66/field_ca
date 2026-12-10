#!/bin/bash
# Environment `base`: data conversion (npz -> NIfTI) and evaluation. CPU only (no PyTorch needed).
# usage: bash pants_benchmark/envs/base.sh [PREFIX]      (default prefix: <work>/envs/pb_base, found by pb.py without configuration)
set -euo pipefail
PB_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
prefix="${1:-$(${PB_PYTHON:-python3} "$PB_ROOT/pb.py" get env_prefix base)}"
command -v conda >/dev/null || { echo "conda not found on PATH"; exit 1; }
mkdir -p "$(dirname "$prefix")"
[ -x "$prefix/bin/python" ] || conda create -y -q -p "$prefix" python=3.10 pip
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$prefix"
python -m pip install -q numpy==1.26.4 scipy==1.15.3 nibabel==5.4.2 SimpleITK==2.5.3 pyyaml pandas
python "$PB_ROOT/eval/pants_eval.py" --selftest | tail -1
python "$PB_ROOT/tests/test_data.py"
echo "environment base ready at $prefix (pb.py uses it automatically at the default place)"
