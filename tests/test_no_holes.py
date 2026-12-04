"""USER RULE 2026-12-03: no holes inside the tumour label (fieldca.gen.fov_duct.close_label / hole_stats / label_ok)."""
import numpy as np

from fieldca.gen import fov_duct as FD
from fieldca.gen import labels28 as L28
from fieldca.place import params as P


def _ball(sh=(30, 30, 20), c=(15, 15, 10), r=7):
    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in sh], indexing='ij')
    return (zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2 <= r * r


def test_protect_matches_params():
    assert tuple(FD.PROTECT) == tuple(P.VASC_PROTECT) and FD.HARD_HU == P.HARD_HU


def test_enclosed_duct_and_organ_absorbed():
    m = _ball(); lab = np.where(m, 18, 0).astype(np.int16)
    hole = np.zeros_like(m); hole[14:17, 14:17, 9:12] = True
    lab[hole] = 21; lab[15, 15, 10] = 1                         # duct island with an organ voxel inside
    m2, add, info = FD.close_label(m & ~hole, lab)
    assert info['reject'] is None and (m2 == m).all() and add.sum() == hole.sum()
    assert info['added_labels'] == {1: 1, 21: int(hole.sum()) - 1}
    assert FD.label_ok(FD.hole_stats(m2, lab))
    ip = FD.inpaint_mask(m2, add, lab, np.zeros(m.shape, np.float32))
    assert ip[hole].all() and (ip <= m2).all() and ip.sum() > hole.sum()  # one-voxel dilation inside the tumour


def test_duct_tunnel_2d_hole_absorbed():
    m = _ball(); lab = np.where(m, 18, 0).astype(np.int16)
    tun = np.zeros_like(m); tun[15, 15, :] = True; lab[tun] = 21    # duct crossing the lesion along z: 2D holes only
    m0 = m & ~tun
    assert FD.hole_stats(m0, lab)['holes3d_vox'] == 0 and FD.hole_stats(m0, lab)['holes2d_nonprotected_vox'] > 0
    m2, add, info = FD.close_label(m0, lab)
    assert FD.label_ok(FD.hole_stats(m2, lab))
    # every tunnel voxel with tumour around it in its slice is absorbed; only the two pole voxels (whole cross-section) are
    # boundary voxels where the duct ends
    assert (add & tun).sum() == (tun & m).sum() - 2 and not (tun & m & ~m2).sum() > 2


def test_encased_vessel_allowed_enclosed_fragment_rejected():
    m = _ball(); lab = np.where(m, 18, 0).astype(np.int16)
    ves = np.zeros_like(m); ves[14:17, 14:17, :] = True; lab[ves] = 26           # SMA passing through: 2D holes, protected
    m2, add, info = FD.close_label(m & ~ves, lab)
    st = FD.hole_stats(m2, lab)
    assert info['reject'] is None and st['holes2d_nonprotected_vox'] == 0 and st['holes2d_vox'] > 0 and FD.label_ok(st)
    frag = np.zeros_like(m); frag[14:17, 14:17, 9:12] = True
    lab2 = np.where(m, 18, 0).astype(np.int16); lab2[frag] = 26                  # vessel fragment fully enclosed in 3D
    m3, add3, info3 = FD.close_label(m & ~frag, lab2)
    assert info3['reject'] is not None and not add3[frag].any()


def test_islands_dropped_and_gate():
    m = _ball(); lab = np.where(m, 18, 0).astype(np.int16)
    m1 = m.copy(); m1[2, 2, 2] = True                               # one-voxel island
    assert FD.hole_stats(m1, lab)['n_cc26'] == 2 and not FD.label_ok(FD.hole_stats(m1, lab))
    m2, add, info = FD.close_label(m1, lab)
    assert info['islands_dropped_vox'] == 1 and FD.hole_stats(m2, lab)['n_cc26'] == 1


def test_check_edit_extra_ok():
    host = np.zeros((4, 4, 4), np.int16); host[1, 1, 1] = 1; syn = host.copy(); syn[1, 1, 1] = 28
    assert not L28.check_edit(host, syn)['ok']
    ok = np.zeros(host.shape, bool); ok[1, 1, 1] = True
    assert L28.check_edit(host, syn, extra_ok=ok)['ok']
