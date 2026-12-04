"""Concrete encasement angles per case and vessel (user, 2026-11-24: continuity question + "能算具体角度就把具体的算出来").
Geometry identical to angle_ray.py: skeleton, 160 stations per branch, rotation-minimising frames, 180 x 2-degree rays in the
plane ORTHOGONAL to the centreline, vessel wall by ray casting, contact if the outward ray from the wall enters the tumour
within tau, junction stations zeroed.
Per station the 180 contact flags give
  total  = 2 deg x number of contact bins          (current PanVasc definition; E_max_total = max over stations)
  contig = 2 deg x longest circular run of contact  (one continuous arc)
  gap4   = contig after closing gaps <= 2 bins (4 deg) (single-ray aliasing does not split an arc)
At the E_max_total station: branch, position along the branch (mm), centre (voxel index -> CT slice), vessel tilt
(angle between the centreline and the axial plane; 90 = running cranio-caudally), every contact arc with start / end angle
measured from the patient's ANTERIOR direction projected into the cross-section (posterior-left etc. labels from the arc centre
direction in RAS world space), and the AXIAL-plane angle at the same point (same ray method with rays in the axial plane).
Longitudinal extent along each branch: longest run of consecutive stations with total > 180 and with any contact, in mm.
E_max_axial = max over stations of the axial-plane total angle (what a reader measuring on axial slices would see).
usage: arc_ray.py OUT_JSON NPROC ARM=PRED_DIR [ARM=PRED_DIR ...]   (GT always included)"""
import json
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np

from fieldca.metrics import angle_metrics as am
from fieldca import site as _site
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

TE = _site.inp('test_set').parent
STEP = 0.1
TAUS = (1.0, 2.0)


def world_label(w):
    """Label a direction in nibabel RAS+ world space (+x = patient right, +y = anterior, +z = superior)."""
    names = (('right', 'left'), ('anterior', 'posterior'), ('superior', 'inferior'))
    order = np.argsort(-np.abs(w))
    parts = []
    for k in order[:2]:
        if abs(w[k]) >= 0.38:   # > ~22 degrees off the plane of the other axes
            parts.append(names[k][0] if w[k] > 0 else names[k][1])
    return '-'.join(parts) if parts else 'oblique'


def contact_flags(stations, nvec, bvec, radius, vessel_mask, tum, lo, zooms, tmax, excluded):
    surface = am.radial_surface(stations, nvec, bvec, vessel_mask, zooms, radius)
    thetas = np.arange(am.N_THETA) * am.DELTA_THETA
    valid = np.isfinite(surface).all(axis=2)
    surf = np.where(valid[..., None], surface, 0.0)
    ts = np.arange(0.0, tmax + 1e-9, STEP)
    dmat = np.full((len(stations), am.N_THETA), np.inf)
    if tum.any():
        z = np.asarray(zooms, float)
        off = np.asarray(lo, float)
        for s0 in range(0, len(stations), 32):
            sl = slice(s0, min(s0 + 32, len(stations)))
            dirs = (np.cos(thetas)[None, :, None] * nvec[sl][:, None, :]
                    + np.sin(thetas)[None, :, None] * bvec[sl][:, None, :])
            pts = surf[sl][:, :, None, :] + ts[None, None, :, None] * dirs[:, :, None, :]
            coords = np.moveaxis(pts / z - off, -1, 0).reshape(3, -1)
            inside = map_coordinates(tum, coords, order=1, mode='constant', cval=0.0).reshape(pts.shape[:3]) > 0.5
            hit = inside.any(axis=2)
            d = ts[np.argmax(inside, axis=2)]
            dmat[sl] = np.where(hit & valid[sl], d, np.inf)
    dmat[excluded, :] = np.inf
    return dmat


def runs_circular(row):
    """Lengths of circular runs of True in a 1-D boolean array."""
    n = len(row)
    if row.all():
        return [n]
    if not row.any():
        return []
    k = int(np.argmin(row))
    r = np.roll(row, -k)
    lengths, cur = [], 0
    for v in r:
        if v:
            cur += 1
        elif cur:
            lengths.append(cur); cur = 0
    if cur:
        lengths.append(cur)
    return lengths


def arcs_circular(row):
    """Circular runs of True as (start_bin, length)."""
    n = len(row)
    if row.all():
        return [(0, n)]
    if not row.any():
        return []
    k = int(np.argmin(row))
    out, start, cur = [], None, 0
    for i in range(n):
        j = (i + k) % n
        if row[j]:
            if cur == 0:
                start = j
            cur += 1
        elif cur:
            out.append((start, cur)); cur = 0
    if cur:
        out.append((start, cur))
    return out


def close_gaps(row, g=2):
    """Fill circular gaps of <= g consecutive False bins that lie between True bins."""
    if row.all() or not row.any():
        return row.copy()
    inv = ~row
    out = row.copy()
    n = len(row)
    k = int(np.argmax(row))
    r = np.roll(inv, -k)
    i = 0
    while i < n:
        if r[i]:
            j = i
            while j < n and r[j]:
                j += 1
            if j - i <= g:
                for q in range(i, j):
                    out[(q + k) % n] = True
            i = j
        else:
            i += 1
    return out


def longest_station_run(flag, groups, ds):
    """Longest run of consecutive True stations within one branch, in mm (sum of station spacings)."""
    best = 0.0
    for g in groups:
        cur = 0.0
        for i in g:
            if flag[i]:
                cur += ds[i]
                best = max(best, cur)
            else:
                cur = 0.0
    return float(best)


def vessel_angles(tumor_mask, vessel_mask, zooms, aff):
    if not vessel_mask.any():
        return 'empty_vessel'
    if not tumor_mask.any():
        return 'empty_tumor'
    skel = am.skeleton_graph(vessel_mask, zooms)
    if skel is None:
        return 'empty_skeleton'
    paths, junctions = am.branch_paths(skel)
    if not paths:
        return 'no_branches'
    junction_mm = skel['mm'][list(junctions)] if junctions else np.zeros((0, 3))
    station_list, ds_list, groups, along = [], [], [], []
    for order in paths:
        res = am.resample(skel['mm'][order], am.N_S)
        if res[0] is None:
            continue
        pts, grid = res
        start = sum(len(p) for p in station_list)
        groups.append(np.arange(start, start + len(pts)))
        station_list.append(pts)
        ds_list.append(np.gradient(grid))
        along.append(grid)
    if not station_list:
        return 'no_stations'
    stations = np.vstack(station_list)
    ds = np.concatenate(ds_list)
    along = np.concatenate(along)
    _, nearest = cKDTree(skel['mm']).query(stations, workers=1)
    radius = skel['radius'][nearest]
    excluded = np.zeros(len(stations), bool)
    if len(junction_mm):
        jd, _ = cKDTree(junction_mm).query(stations, workers=1)
        excluded = jd < radius
    tvec, nvec, bvec = am.rm_frames(stations)
    tmax = max(TAUS)
    rmax = float(np.max(np.maximum(2.5, 4.0 * radius + 1.0)))
    margin = int(np.ceil((rmax + tmax + 1.0) / min(zooms))) + 2
    idx = np.nonzero(vessel_mask)
    lo = [max(0, int(a.min()) - margin) for a in idx]
    hi = [min(vessel_mask.shape[i], int(idx[i].max()) + margin + 1) for i in range(3)]
    tum = np.ascontiguousarray(tumor_mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).astype(np.float32)
    # orthogonal-plane contact
    dmat = contact_flags(stations, nvec, bvec, radius, vessel_mask, tum, lo, zooms, tmax, excluded)
    # voxel-mm axes -> RAS world (rotation part of the affine, columns normalised)
    Rm = np.asarray(aff, float)[:3, :3] / np.asarray(zooms, float)[None, :]
    to_world = lambda v: Rm @ v
    to_vox = lambda w: np.linalg.solve(Rm, w)
    u_A = to_vox(np.array([0.0, 1.0, 0.0])); u_A /= np.linalg.norm(u_A)
    u_S = to_vox(np.array([0.0, 0.0, 1.0])); u_S /= np.linalg.norm(u_S)
    u_R = to_vox(np.array([1.0, 0.0, 0.0])); u_R /= np.linalg.norm(u_R)
    # axial-plane contact: rays in the plane spanned by world R and A through each station
    nax = np.repeat(u_R[None], len(stations), 0); bax = np.repeat(u_A[None], len(stations), 0)
    dax = contact_flags(stations, nax, bax, radius, vessel_mask, tum, lo, zooms, tmax, excluded)
    out = {}
    for tau in TAUS:
        c = dmat <= tau + 1e-9
        tot = c.sum(1) * 2.0
        con = np.array([2.0 * max(runs_circular(r)) if r.any() else 0.0 for r in c])
        gap = np.array([2.0 * max(runs_circular(close_gaps(r))) if r.any() else 0.0 for r in c])
        cax = dax <= tau + 1e-9
        tot_ax = cax.sum(1) * 2.0
        con_ax = np.array([2.0 * max(runs_circular(r)) if r.any() else 0.0 for r in cax])
        i = int(np.argmax(tot))
        rec = dict(emax_total=float(tot.max()), emax_contig=float(con.max()), emax_gap4=float(gap.max()),
                   emax_axial_total=float(tot_ax.max()), emax_axial_contig=float(con_ax.max()),
                   long_gt180_mm=longest_station_run(tot > 180, groups, ds), long_contact_mm=longest_station_run(tot > 0, groups, ds),
                   long_contig_gt180_mm=longest_station_run(con > 180, groups, ds),
                   n_contact_stations=int((tot > 0).sum()), n_multi_arc=int(sum(len(runs_circular(r)) >= 2 for r in c)))
        if tot.max() > 0:
            br = next(k for k, g in enumerate(groups) if i in set(g.tolist()))
            ctr_vox = stations[i] / np.asarray(zooms, float)
            t_w = to_world(tvec[i]); t_w /= np.linalg.norm(t_w)
            tilt = float(np.degrees(np.arcsin(min(1.0, abs(t_w[2])))))     # 90 = cranio-caudal vessel
            # reference direction: anterior projected into the cross-section (superior if the vessel runs antero-posteriorly)
            ref = u_A - np.dot(u_A, tvec[i]) * tvec[i]
            ref_name = 'anterior'
            if np.linalg.norm(ref) < 0.3:
                ref = u_S - np.dot(u_S, tvec[i]) * tvec[i]; ref_name = 'superior'
            th_ref = float(np.degrees(np.arctan2(np.dot(ref, bvec[i]), np.dot(ref, nvec[i]))))
            sign = 1.0 if np.dot(tvec[i], u_S) <= 0 else -1.0                 # view every section from cranial
            arcs = []
            for s0, ln in arcs_circular(c[i]):
                a0 = (sign * (s0 * 2.0 - th_ref)) % 360.0
                a1 = (sign * ((s0 + ln) * 2.0 - th_ref)) % 360.0
                if sign < 0:
                    a0, a1 = a1, a0
                mid = np.radians((s0 + ln / 2.0) * 2.0)
                cdir = to_world(np.cos(mid) * nvec[i] + np.sin(mid) * bvec[i])
                arcs.append(dict(span_deg=2.0 * ln, from_deg=round(float(a0), 1), to_deg=round(float(a1), 1),
                                 centre=world_label(cdir / np.linalg.norm(cdir))))
            arcs.sort(key=lambda a: -a['span_deg'])
            rec.update(at_emax=dict(branch=int(br), along_mm=round(float(along[i]), 1), voxel=[int(round(x)) for x in ctr_vox],
                                    tilt_deg=round(tilt, 1), ref=ref_name, n_arcs=len(arcs), arcs=arcs,
                                    contig_deg=float(con[i]), axial_total_deg=float(tot_ax[i]), axial_contig_deg=float(con_ax[i])))
        out['%.1f' % tau] = rec
    return out


def one(args):
    c, arms = args
    cid = c['case_id']
    try:
        g, zooms, units, aff = am.load_label(c['label'])
        g = am.remap_native(g)
        sources = [('GT', g)]
        for arm, d in arms:
            p, pz, pu, paff = am.load_label(Path(d) / (cid + '.nii.gz'))
            if tuple(pz) != tuple(zooms) or not np.allclose(paff, aff, atol=1e-4):
                raise RuntimeError('geometry mismatch ' + arm)
            sources.append((arm, p))
        out = {'zooms': list(zooms)}
        for arm, arr in sources:
            tm = arr == am.TUMOR
            out[arm] = {}
            for label, name in am.VESSELS.items():
                r = vessel_angles(tm, arr == label, zooms, aff)
                out[arm][name] = {'error': r} if isinstance(r, str) else r
        return cid, dict(status='OK', **out)
    except Exception as e:
        import traceback
        return cid, dict(status='ERROR', error=repr(e), tb=traceback.format_exc()[-600:])


def main():
    out_f, nproc = Path(sys.argv[1]), int(sys.argv[2])
    arms = [(a.split('=')[0], a.split('=')[1]) for a in sys.argv[3:] if '=' in a]
    cases = json.loads((TE / 'TEST_SET.json').read_text())['cases']
    if '--smoke' in sys.argv:
        cases = cases[:2]
    with Pool(nproc) as pool:
        res = dict(pool.imap_unordered(one, [(c, arms) for c in cases], chunksize=1))
    out_f.write_text(json.dumps(dict(method='ray-contact concrete angles', taus=TAUS, arms=['GT'] + [a for a, _ in arms], cases=res)))
    print('ARC_DONE', len(res), sum(1 for v in res.values() if v['status'] != 'OK'))


if __name__ == '__main__':
    main()
