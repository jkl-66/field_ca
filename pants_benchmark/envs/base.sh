#!/bin/bash
# Environment `base`: data conversion (npz -> NIfTI) and evaluation. CPU only (no PyTorch needed).
# usage: bash pants_benchmark/envs/base.sh /path/to/envs/pb_base
set -euo pipefail
prefix="${1:-}"; [ -n "$prefix" ] || { echo "usage: bash $0 /path/to/env_prefix"; exit 2; }
command -v conda >/dev/null || { echo "conda not found on PATH"; exit 1; }
[ -x "$prefix/bin/python" ] || conda create -y -q -p "$prefix" python=3.10 pip
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$prefix"
python -m pip install -q numpy==1.26.4 scipy==1.15.3 nibabel==5.4.2 SimpleITK==2.5.3 pyyaml pandas
python "$(dirname "$0")/../eval/pants_eval.py" --selftest | tail -1
echo "environment ready. Add to configs/site.yaml under benchmark.envs:"
echo "  base: \"source $(conda info --base)/etc/profile.d/conda.sh && conda activate $prefix\""
