"""Roughness operator: a smooth cylinder is smoother than the same cylinder with 1-voxel spikes and notches."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fieldca.calib import roughness as RG   # noqa: E402


def _cyl(r=12, nz=8):
    """Square prism (side 2r): straight edges, no digitisation steps."""
    M = np.zeros((40, 40, nz), bool); M[20 - r:20 + r, 20 - r:20 + r, :] = True
    return M


def test_smooth_vs_serrated():
    sp = (0.8, 0.8, 2.0)
    M = _cyl()
    s0 = RG.rough(M, sp)
    S = M.copy()
    S[32, 14, :] = True; S[32, 24, :] = True                     # 1-voxel spikes on the x+ side (face-attached)
    S[14, 31, :] = False; S[24, 31, :] = False                   # 1-voxel notches on the y+ side
    s1 = RG.rough(S, sp)
    assert s0['status'] == 'ok' and s1['status'] == 'ok' and s0['n_prot'] == 0 and s0['n_notch'] == 0
    assert s1['n_prot'] == 2 * 6 and s1['n_notch'] == 2 * 6 and s1['defects_cm2'] > 0
    # size-free: a bigger smooth prism is not rougher
    assert RG.rough(_cyl(r=16), sp)['rough_oc'] == 0.0
