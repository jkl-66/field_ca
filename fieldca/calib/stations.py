"""Vessel stations (TEASAR / iso centreline, 160 stations per branch, rotation-minimising frames, wall radii), copied verbatim from
GEN_V9_TUBE_20261201/tube_gate_v2.py (stations); used by the cuff descriptors."""
import numpy as np
from scipy.spatial import cKDTree
from fieldca.metrics import angle_metrics as am
from fieldca.metrics import angle_sdf as AS


def stations(vm, tm, zooms):
    """Branches with stations, frames and predicted-wall radii, as in angle_sdf.vessel_angles (no tumour contact)."""
    skel = AS.teasar_graph(vm, zooms)
    if skel is None: return None
    paths, junctions = am.branch_paths(skel)
    rmax_all = float(min(25.0, np.max(np.maximum(2.5, 4.0 * skel['radius'] + 1.0)) + 2.0 * float(skel['radius'].max()) + 2.0))
    margin = int(np.ceil((rmax_all + 3.0) / min(zooms))) + 2
    idx = np.nonzero(vm)
    lo = [max(0, int(a.min()) - margin) for a in idx]
    hi = [min(vm.shape[i], int(idx[i].max()) + margin + 1) for i in range(3)]
    sl3 = tuple(slice(lo[i], hi[i]) for i in range(3))
    fv, _ = AS.make_fields(np.ascontiguousarray(vm[sl3]), np.ascontiguousarray(tm[sl3]), lo, zooms, 'multi')
    if max(zooms) > 1.5 * min(zooms) and max(zooms) < AS.ISO_MAX_SLICE:
        sk2 = AS.iso_skeleton(fv, vm, zooms)
        if sk2 is not None:
            p2, j2 = am.branch_paths(sk2)
            if p2: skel, paths = sk2, p2
    if not paths: return None
    ktree = cKDTree(skel['mm'])
    br = []
    for order in paths:
        pts, grid = am.resample(skel['mm'][order], am.N_S)
        if pts is None: continue
        pts = AS.smooth_branch(pts, AS.SMOOTH_MM)
        _, near = ktree.query(pts)
        radius = skel['radius'][near]
        rmax = np.minimum(25.0, np.maximum.reduce([np.full(len(radius), 2.5), 4.0 * radius + 1.0, np.full(len(radius), 2.0 * radius.max() + 2.0)]))
        tv, nv, bv = am.rm_frames(pts)
        for _ in range(2):
            _, rad = AS.wall(fv, pts, nv, bv, rmax)
            shift = AS.centroid_shift(rad, nv, bv)
            ln = np.linalg.norm(shift, axis=1)
            req = np.sqrt(np.nanmean(np.where(np.isfinite(rad), rad, np.nan) ** 2, axis=1))
            cap = 0.5 * np.maximum(np.nan_to_num(req), min(zooms))
            shift *= np.minimum(1.0, cap / np.maximum(ln, 1e-9))[:, None]
            pts = AS.smooth_branch(pts + shift, AS.SMOOTH_MM)
            tv, nv, bv = am.rm_frames(pts)
        _, rad = AS.wall(fv, pts, nv, bv, rmax)
        br.append(dict(pts=pts, grid=grid, tv=tv, nv=nv, bv=bv, rad=rad, rmax=rmax))
    return br
