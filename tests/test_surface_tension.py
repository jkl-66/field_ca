"""Field-CA surface tension: zero by default; tips cost more, notches less; occupied voxels unchanged."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_tension_sign_and_default():
    from fieldca.field import field_wrap as fw
    from fieldca.place import params as P
    lab = np.full((16, 16, 16), 17, np.uint8)
    f = fw.label_fields(lab, (1.0, 1.0, 1.0))
    seed = np.zeros(lab.shape, bool); seed[8, 8, 8] = True
    m0 = fw.FieldWrap(lab, f, seed_mask=seed, rng_seed=1)
    assert m0.surface_tension == 0.0 and (P.SURFACE_TENSION in (None, 0) or P.SURFACE_TENSION > 0)
    m = fw.FieldWrap(lab, f, seed_mask=seed, rng_seed=1, surface_tension=1.0)
    R = m._tension_R(m._ca)
    R0 = np.asarray(f['R'])
    assert R[8, 8, 8] == R0[8, 8, 8]                               # occupied: unchanged
    assert np.isclose(R[9, 8, 8] - R0[9, 8, 8], (9 - 1) / 9)       # tip neighbour (1 occupied of 26): costs more
    assert R[0, 0, 0] == R0[0, 0, 0]                               # not on the front: unchanged
    # a voxel in a notch (12 occupied neighbours) costs less
    s2 = np.zeros(lab.shape, bool); s2[7:10, 7:10, 7] = True; s2[7:10, 7:10, 9] = True; s2[7, 7:10, 8] = True
    m2 = fw.FieldWrap(lab, f, seed_mask=s2, rng_seed=1, surface_tension=1.0)
    assert m2._tension_R(m2._ca)[8, 8, 8] < np.asarray(f['R'])[8, 8, 8]
    for _ in range(3): m.step()
    assert m.state.step == 3
