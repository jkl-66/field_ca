"""Boundary profile operator on a phantom: a step, an inner rim and a placebo shift."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fieldca.calib import boundary_rim as BR   # noqa: E402


def _phantom(rim=0.0, step=-4.0):
    sh, sp = (80, 80, 30), (0.8, 0.8, 2.0)
    L = np.zeros(sh, np.int16); L[10:70, 10:70, 3:27] = 17
    g = np.ogrid[:80, :80, :30]
    M = ((g[0] - 40) * 0.8) ** 2 + ((g[1] - 40) * 0.8) ** 2 + ((g[2] - 15) * 2.0) ** 2 <= 8.0 ** 2
    L[M] = 28
    C = np.full(sh, 40.0) + np.random.default_rng(0).normal(0, 0.5, sh)
    C[M] += step
    il, _ = BR._layers(M)
    C[il] += rim
    return C, L, M, sp


def test_step_and_rim():
    C, L, M, sp = _phantom(rim=-3.0, step=-4.0)
    s = BR.profile_stats(C, L, M, sp)
    assert abs(s['step'] + 4.0) < 0.5 and abs(s['inner_rim'] + 3.0) < 0.5 and abs(s['outer_rim']) < 0.5, s
    assert s['img_delta'] > 3.0 and s['n_inner'] > 50
    s2 = BR.profile_stats(C, L, M, sp, psf=(1.77, -1.47))
    # unblurred phantom: blur would brighten the inner layer of a darker interior, so the excess is below the observed rim
    assert s2['inner_rim_blur_expected'] > 0 and s2['inner_rim_excess'] < s2['inner_rim']


def test_no_rim_and_shift():
    C, L, M, sp = _phantom(rim=0.0, step=0.0)
    s = BR.profile_stats(C, L, M, sp)
    assert abs(s['step']) < 0.5 and abs(s['inner_rim']) < 0.5
    Ms = BR._shift(M, 0, 5)
    assert Ms.sum() == M.sum() and (np.argwhere(Ms)[:, 0].min() - np.argwhere(M)[:, 0].min()) == 5
