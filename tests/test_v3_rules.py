"""v3 visual-QC rules: FOV margin, duct absorption, export without absolute paths."""
import numpy as np

from fieldca.gen import fov_duct as FD
from fieldca.gen.layout import no_abs_paths


def test_fov_margin_and_required():
    sp = (0.8, 0.8, 3.0)
    m = np.zeros((40, 40, 20), bool); m[10:20, 10:20, 3:8] = True
    mm = FD.fov_margin_mm(m, sp)
    assert mm == [10 * 0.8, 10 * 0.8, 3 * 3.0]
    assert FD.fov_required_mm(sp) == [5.0, 5.0, 6.0]
    assert FD.fov_ok(m, sp)[0]
    m2 = np.zeros_like(m); m2[10:20, 10:20, 0:4] = True            # touches the first slice
    assert not FD.fov_ok(m2, sp)[0]
    m3 = np.zeros_like(m); m3[10:20, 10:20, 1:4] = True            # one slice (3 mm) from the face < 6 mm
    assert not FD.fov_ok(m3, sp)[0]


def test_seed_ok():
    sp = (1.0, 1.0, 5.0)
    idx = np.array([[20, 20, 2], [20, 20, 1], [4, 20, 5], [5, 20, 5]])
    ok = FD.seed_ok(idx, (40, 40, 10), sp, r_eq_mm=0.0)
    assert ok.tolist() == [True, False, False, True]            # z: 2 slices x 5 mm = 10 mm -> 2 voxels; x: 5 voxels
    # r_eq 10 mm: z needs ceil((10 + 10) / 5) = 4 voxels from both faces of 10 slices -> only z in 4..5
    assert FD.seed_ok(np.array([[20, 20, 5], [20, 20, 3]]), (40, 40, 10), sp, r_eq_mm=10.0).tolist() == [True, False]


def test_absorb_duct_enclosed_not_tunnel():
    sp = (1.0, 1.0, 1.0)
    g = np.indices((30, 30, 30)) - 15
    ball = (g ** 2).sum(0) <= 7 ** 2
    lab = np.zeros((30, 30, 30), np.uint8); lab[5:25, 5:25, 5:25] = 19
    lab[14:16, 12:18, 14:16] = 21                                  # duct segment fully inside the lesion
    mask = ball & (lab != 21)
    out, n, it = FD.absorb_duct(mask, lab, sp)
    assert n == int((lab == 21).sum()) and not FD.duct_in_extent(out, lab, sp).any()
    lab2 = np.zeros((30, 30, 30), np.uint8); lab2[5:25, 5:25, 5:25] = 19
    lab2[14:16, 2:28, 14:16] = 21                                  # duct tunnelling through, open at both ends
    mask2 = ball & (lab2 != 21)
    out2, n2, _ = FD.absorb_duct(mask2, lab2, sp)
    assert n2 == 0 and (out2 == mask2).all()                       # not enclosed: kept (TRAIN 7 % have such duct)
    assert FD.duct_envelope(mask2, lab2, sp).any()                 # but reported by the envelope operator


def test_no_abs_paths():
    ok = dict(host_id='PanTS_00000001', staging_case='smoke/cases/S0000_PanTS_00000001', note='C6 0.74', rel='a/b')
    assert no_abs_paths(ok) is ok
    for bad in ('/opt/x/y', 'C:/x', 'C:\\x', '\\\\srv\\share'):
        try:
            no_abs_paths(dict(a=[dict(b=bad)]))
        except ValueError:
            continue
        raise AssertionError('not rejected: %r' % bad)


def test_field_density_zero_flux_and_fallbacks():
    from fieldca.gen import interior_field as IF
    sp = (1.0, 1.0, 2.0)
    g = np.indices((24, 24, 12)).astype(float)
    T = ((g[0] - 12) ** 2 + (g[1] - 12) ** 2 + ((g[2] - 6) * 2) ** 2) <= 8 ** 2
    u, info = IF.density(T, sp, 'hypo', 'case_x', seed_full=None, params=dict(kappa=1.0, sig_r=0.5, ell=3.0))
    assert (u[~T] == 0).all() and 0 <= u.min() and u.max() <= 1 and info['seed_source'] == 'deepest_voxel'
    u2, _ = IF.density(T, sp, 'hypo', 'case_x', seed_full=None, params=dict(kappa=1.0, sig_r=0.5, ell=3.0))
    assert np.array_equal(u, u2)                                   # deterministic per case name
    _, i3 = IF.density(T, sp, 'hypo', 'case_x', seed_full=[12, 9, 6], params=None)
    assert i3['seed_source'] == 'growth_seed'
    _, i4 = IF.density(T, sp, 'hypo', 'case_x', seed_full=[0, 0, 0], params=None)
    assert i4['seed_source'] == 'deepest_voxel'                    # seed outside the mask -> deepest voxel
    uc, _ = IF.density(T, sp, 'cyst', 'case_x')
    assert (uc[T] == 1).all() and (uc[~T] == 0).all()
    it = dict(cells={'hypo|Venous': dict(centre_minus_periphery=dict(n=69, median=-2.0))},
              classes={'hypo': dict(centre_minus_periphery=dict(n=102, median=-2.2))})
    assert IF.a_target(it, 'hypo', 'Venous')[0] == -2.0
    assert IF.a_target(it, 'hypo', 'Arterial')[0] == -2.2          # no cell -> class pooled
