"""Tumor-vessel encasement angle: PanVasc 3D (tau-threshold) and CURVAS 2D.

Two independent, deterministic definitions, intended for A/B comparison on the
151-case PanTS test set:

1. ``panvasc`` -- PanVasc, MICCAI 2026 ShapeMI, section 2.2 Eq. (7):
   A(s_i) = sum_j 1[D(s_i, theta_j) <= tau] * dtheta,  dtheta = 2*pi/n_theta
   with n_theta = 180 (2 degree bins), n_s = 160 centreline stations,
   default tau = 2 mm (1/2/3 mm sensitivity), junction stations zeroed,
   E_max = max_i A(s_i), AUEC = integral A(s) ds in degree*mm.

2. ``curvas`` -- CURVAS-PDACVI ``vi_metrics.py`` logic: per 2D slice,
   vessel_edge = vessel & ~binary_erosion(vessel, 3x3),
   contact = vessel_edge overlapping tumour or its 4 diagonal neighbours,
   degrees = contact / edge_count * 360, then max over slices for
   axial / coronal / sagittal directions.

Approximations relative to the original definitions are documented in
``APPROXIMATIONS`` below and reported in the output JSON.

Only numpy / scipy / scikit-image / networkx are used (available in
nnunet_pants_test_20261024/env_v1); no trimesh or pyvista.
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

APPROXIMATIONS = [
    'Tumour surface uses marching-cubes vertices directly (no butterfly subdivision); '
    'vertices are deterministically subsampled to --max-tumor-points, so vessel-surface '
    'to tumour-surface distances are point-to-nearest-surface-sample.',
    'The vessel surface point for a station and angular bin is found by ray casting in the '
    'plane orthogonal to the centreline tangent: the radius where a trilinearly interpolated '
    'distance transform of the vessel mask crosses 0.5 voxel (12 bisection steps). This '
    'is unioned with barycentric-sampled mesh vertices binned by (station, angle): the ray '
    'cast fills empty angular bins, the mesh vertices retain contact confined to a truncated '
    'segment end cap that a perpendicular-plane ray cannot reach.',
    'Centreline is the 3D skeleton (skimage.morphology.skeletonize) on a bounding-box crop; '
    'junctions are skeleton nodes with >=3 neighbours in 26-connectivity, and branches are '
    'the connected components after removing junction nodes (no spline smoothing).',
    'Stations are resampled at n_s=160 evenly spaced arc-length positions per branch by '
    'linear interpolation; AUEC uses the trapezoidal rule within each branch and sums branches.',
    'Rotation-minimizing frame is approximated by parallel transport with Rodrigues '
    'rotation between consecutive tangents.',
    'Angles are quantised to 2 degree bins exactly as the paper; a non-contacting vessel '
    'yields A(s) == 0, and rays that never leave the mask within max(2.5 mm, 4r+1 mm) are '
    'treated as no surface (distance infinite).',
    'CURVAS direction keys are assigned from the affine: ax = the array axis with the largest '
    'superior-inferior component, cor = largest anterior-posterior, sag = largest left-right.',
    'Spacing is taken from the NIfTI zooms; if the CT/label unit is not mm it is treated '
    'as mm and recorded in the output under units.',
]

REMAP = {5: 1, 26: 2, 27: 3, 19: 4, 18: 5, 20: 6, 28: 7}
VESSELS = {1: 'celiac_axis', 2: 'SMA', 3: 'regional_veins'}
TUMOR = 7
N_THETA = 180
DELTA_THETA = 2 * np.pi / N_THETA
N_S = 160
NEIGHBOURS = [(dx, dy, dz)
              for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
              if (dx, dy, dz) != (0, 0, 0)]


def load_label(path):
    import nibabel as nib
    img = nib.load(str(path))
    arr = np.ascontiguousarray(np.asarray(img.dataobj).astype(np.int16))
    units = img.header.get_xyzt_units()[0]
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    return arr, zooms, units, np.asarray(img.affine, dtype=np.float64)


def remap_native(arr):
    out = np.zeros(arr.shape, dtype=np.int16)
    for old, new in REMAP.items():
        out[arr == old] = new
    return out


def crop(mask, margin=1):
    idx = np.nonzero(mask)
    if len(idx[0]) == 0:
        return None, None
    lo = [max(0, int(a.min()) - margin) for a in idx]
    hi = [min(mask.shape[i], int(idx[i].max()) + margin + 1) for i in range(3)]
    sl = tuple(slice(lo[i], hi[i]) for i in range(3))
    return np.ascontiguousarray(mask[sl]), lo


def surface_points(mask, zooms, max_points, margin=1):
    """Marching-cubes vertices in original-grid millimetres."""
    from skimage import measure
    sub, lo = crop(mask, margin)
    if sub is None:
        return np.zeros((0, 3))
    padded = np.pad(sub.astype(np.float32), 1)
    verts, _, _, _ = measure.marching_cubes(padded, level=0.5, spacing=zooms)
    verts = verts - np.asarray(zooms, dtype=np.float64)  # undo 1-voxel pad
    verts = verts + np.asarray(lo, dtype=np.float64) * np.asarray(zooms, dtype=np.float64)
    if len(verts) > max_points:
        keep = np.linspace(0, len(verts) - 1, max_points).astype(np.int64)
        verts = verts[keep]
    return verts


def skeleton_graph(mask, zooms):
    """Return skeleton node coordinates (mm), adjacency, and local radius (mm)."""
    from scipy import ndimage
    from skimage.morphology import skeletonize
    import networkx as nx
    sub, lo = crop(mask, margin=1)
    if sub is None:
        return None
    skel = skeletonize(sub.astype(bool))
    coords = np.argwhere(skel)
    if len(coords) == 0:
        return None
    radius_map = ndimage.distance_transform_edt(sub.astype(bool), sampling=zooms)
    radius = radius_map[coords[:, 0], coords[:, 1], coords[:, 2]]
    index = {tuple(c): i for i, c in enumerate(coords)}
    graph = nx.Graph()
    graph.add_nodes_from(range(len(coords)))
    for i, c in enumerate(coords):
        for d in NEIGHBOURS:
            j = index.get((c[0] + d[0], c[1] + d[1], c[2] + d[2]))
            if j is not None:
                graph.add_edge(i, j)
    mm = (coords + np.asarray(lo)) * np.asarray(zooms)
    return {'graph': graph, 'mm': mm, 'radius': radius, 'coords': coords}


def branch_paths(skel):
    """Split the skeleton into ordered paths between junction nodes."""
    import networkx as nx
    graph = skel['graph']
    junctions = {n for n, deg in graph.degree() if deg >= 3}
    remaining = graph.subgraph(set(graph.nodes) - junctions)
    paths = []
    for comp in nx.connected_components(remaining):
        if len(comp) < 3:
            continue
        sub = remaining.subgraph(comp)
        endpoints = [n for n in sub.nodes if sub.degree(n) <= 1]
        start = endpoints[0] if endpoints else next(iter(sub.nodes))
        order = [start]
        seen = {start}
        current = start
        while True:
            nxt = [n for n in sub.neighbors(current) if n not in seen]
            if not nxt:
                break
            current = nxt[0]
            order.append(current)
            seen.add(current)
        if len(order) >= 3:
            paths.append(order)
    return paths, junctions


def resample(path_mm, n_s):
    pts = np.asarray(path_mm, dtype=np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    if total <= 1e-9:
        return None, None
    grid = np.linspace(0.0, total, n_s)
    out = np.stack([np.interp(grid, s, pts[:, k]) for k in range(3)], axis=1)
    return out, grid


def rm_frames(stations):
    """Rotation-minimising frame: T_i, N_i, B_i."""
    n = len(stations)
    tangents = np.zeros((n, 3))
    tangents[1:-1] = stations[2:] - stations[:-2]
    tangents[0] = stations[1] - stations[0]
    tangents[-1] = stations[-1] - stations[-2]
    norms = np.linalg.norm(tangents, axis=1)
    norms[norms < 1e-12] = 1.0
    tangents /= norms[:, None]
    normals = np.zeros((n, 3))
    seed = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(seed, tangents[0])) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    v = seed - np.dot(seed, tangents[0]) * tangents[0]
    normals[0] = v / np.linalg.norm(v)
    for i in range(1, n):
        t_prev, t_cur = tangents[i - 1], tangents[i]
        axis = np.cross(t_prev, t_cur)
        sin_a = np.linalg.norm(axis)
        cos_a = float(np.clip(np.dot(t_prev, t_cur), -1.0, 1.0))
        vec = normals[i - 1]
        if sin_a > 1e-12:
            axis /= sin_a
            vec = (vec * cos_a + np.cross(axis, vec) * sin_a
                   + axis * np.dot(axis, vec) * (1.0 - cos_a))
        vec = vec - np.dot(vec, t_cur) * t_cur
        norm = np.linalg.norm(vec)
        normals[i] = vec / norm if norm > 1e-12 else normals[i - 1]
    binormals = np.cross(tangents, normals)
    return tangents, normals, binormals


def radial_surface(stations, normals, binormals, vessel_mask, zooms, radius, chunk=64):
    """Vessel surface point for every station and every 2-degree angular bin.

    For each station the mask is ray-cast in the plane orthogonal to the
    centreline tangent: the surface is the r where the mask's signed distance
    crosses 0.5 voxel (12 bisection steps on a trilinearly interpolated EDT).
    This gives full angular coverage, unlike binning sparse mesh vertices.
    """
    from scipy.ndimage import map_coordinates
    from scipy import ndimage
    r_max_global = float(np.max(np.maximum(2.5, 4.0 * radius + 1.0)))
    margin = int(np.ceil(r_max_global / min(zooms))) + 2
    sub, lo = crop(vessel_mask, margin=margin)
    edt = ndimage.distance_transform_edt(sub.astype(bool), sampling=zooms)
    off = np.asarray(lo, dtype=np.float64)
    thetas = np.arange(N_THETA) * DELTA_THETA
    cos_t = np.cos(thetas)[None, :, None]
    sin_t = np.sin(thetas)[None, :, None]
    n = len(stations)
    surface = np.empty((n, N_THETA, 3))
    r_max = np.maximum(2.5, 4.0 * radius + 1.0)
    for s0 in range(0, n, chunk):
        sl = slice(s0, min(s0 + chunk, n))
        st = stations[sl]
        dirs = cos_t * normals[sl][:, None, :] + sin_t * binormals[sl][:, None, :]
        lo_r = np.zeros(dirs.shape[:2])
        hi_r = np.broadcast_to(r_max[sl][:, None], dirs.shape[:2]).copy()

        def inside(r):
            pts = st[:, None, :] + r[..., None] * dirs
            coords = np.stack([pts[..., 0] / zooms[0] - off[0],
                               pts[..., 1] / zooms[1] - off[1],
                               pts[..., 2] / zooms[2] - off[2]])
            return map_coordinates(edt, coords, order=1, mode='constant', cval=0.0) > 0.5

        still_inside = inside(hi_r)
        for _ in range(12):
            mid = 0.5 * (lo_r + hi_r)
            inner = inside(mid)
            lo_r = np.where(inner, mid, lo_r)
            hi_r = np.where(inner, hi_r, mid)
        r = np.where(still_inside, np.inf, hi_r)
        pts = st[:, None, :] + np.where(np.isfinite(r), r, 0.0)[..., None] * dirs
        pts[~np.isfinite(r)] = np.inf
        surface[sl] = pts
    return surface


def panvasc_vessel(tumor_verts, vessel_mask, zooms, taus, max_tumor_points):
    """PanVasc 3D encasement profile for one vessel label."""
    from scipy.spatial import cKDTree
    if not vessel_mask.any():
        return None, 'empty_vessel'
    if len(tumor_verts) == 0:
        return None, 'empty_tumor'
    skel = skeleton_graph(vessel_mask, zooms)
    if skel is None:
        return None, 'empty_skeleton'
    paths, junctions = branch_paths(skel)
    if not paths:
        return None, 'no_branches'
    junction_mm = skel['mm'][list(junctions)] if junctions else np.zeros((0, 3))

    station_list, ds_list, groups = [], [], {}
    for order in paths:
        res = resample(skel['mm'][order], N_S)
        if res[0] is None:
            continue
        pts, grid = res
        start = sum(len(p) for p in station_list)
        groups[len(groups)] = np.arange(start, start + len(pts))
        station_list.append(pts)
        ds_list.append(np.gradient(grid))
    if not station_list:
        return None, 'no_stations'
    stations = np.vstack(station_list)
    ds = np.concatenate(ds_list)

    # local radius per station: nearest skeleton voxel
    skel_tree = cKDTree(skel['mm'])
    _, nearest = skel_tree.query(stations, workers=-1)
    radius = skel['radius'][nearest]

    # junction exclusion: within 1.0 * local radius of a junction node
    excluded = np.zeros(len(stations), dtype=bool)
    if len(junction_mm):
        jtree = cKDTree(junction_mm)
        jdist, _ = jtree.query(stations, workers=-1)
        excluded = jdist < radius

    _, nvec, bvec = rm_frames(stations)
    surface = radial_surface(stations, nvec, bvec, vessel_mask, zooms, radius)
    tree = cKDTree(tumor_verts)
    valid = np.isfinite(surface).all(axis=2)
    dmat = np.full((len(stations), N_THETA), np.inf)
    if valid.any():
        dq, _ = tree.query(surface[valid], workers=-1)
        dmat[valid] = dq
    # union with mesh vertices: covers contact confined to a truncated segment end
    vessel_verts = surface_points(vessel_mask, zooms, max(max_tumor_points, 400000))
    if len(vessel_verts):
        st_tree = cKDTree(stations)
        dv, ns = st_tree.query(vessel_verts, workers=-1)
        rel = vessel_verts - stations[ns]
        th = np.arctan2(np.einsum('ij,ij->i', rel, bvec[ns]),
                        np.einsum('ij,ij->i', rel, nvec[ns]))
        vb = np.clip(np.floor((th + np.pi) / DELTA_THETA).astype(np.int64), 0, N_THETA - 1)
        dt, _ = tree.query(vessel_verts, workers=-1)
        np.minimum.at(dmat, (ns, vb), dt)
    dmat[excluded, :] = np.inf

    out = {}
    for tau in taus:
        a = (dmat <= tau).sum(axis=1).astype(np.float64) * 2.0
        emax = float(a.max()) if len(a) else 0.0
        auec = 0.0
        for idx in groups.values():
            if len(idx) > 1:
                sub_a, sub_ds = a[idx], ds[idx]
                auec += float(np.sum((sub_a[:-1] + sub_a[1:]) / 2.0 * sub_ds[1:]))
        out['%.1f' % tau] = {'emax_deg': emax, 'auec_deg_mm': auec}
    out['n_stations'] = int(len(stations))
    out['n_branches'] = int(len(groups))
    out['excluded_stations'] = int(excluded.sum())
    return out, None


def axis_names(affine):
    """Map array axes to anatomical slice directions (sag / cor / ax)."""
    mapping = {0: 'sag', 1: 'cor', 2: 'ax'}  # world x=sag, y=cor, z=ax
    mat = np.abs(np.asarray(affine, dtype=np.float64)[:3, :3])
    names = {}
    for ax in range(3):
        names[ax] = mapping[int(np.argmax(mat[:, ax]))]
    if len(set(names.values())) != 3:
        names = {0: 'sag', 1: 'cor', 2: 'ax'}
    return names


def curvas_vessel(vessel_mask, tumor_mask, affine):
    """CURVAS 2D slice-wise encasement angle for one vessel label."""
    from scipy import ndimage
    if not vessel_mask.any() or not tumor_mask.any():
        return None, 'empty_masks'
    kernel = np.ones((3, 3), dtype=bool)
    diagonal = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    names = axis_names(affine)
    best = {}
    for axis in range(3):
        name = names[axis]
        peak = 0.0
        n_slices = vessel_mask.shape[axis]
        for k in range(n_slices):
            vs = np.take(vessel_mask, k, axis=axis).astype(bool)
            if not vs.any():
                continue
            edge = vs & ~ndimage.binary_erosion(vs, structure=kernel)
            edge_count = int(edge.sum())
            if edge_count == 0:
                continue
            ts = np.take(tumor_mask, k, axis=axis).astype(bool)
            if not ts.any():
                continue
            near = ts.copy()
            for dy, dx in diagonal:
                near |= np.roll(np.roll(ts, dy, axis=0), dx, axis=1)
            contact = int((edge & near).sum())
            deg = contact / edge_count * 360.0
            if deg > peak:
                peak = deg
        best[name] = float(peak)
    best['max'] = float(max(best.values()))
    return best, None


def case_metrics(pred_arr, gt_arr, zooms, affine, taus, methods, max_tumor_points):
    result = {'zooms': list(zooms)}
    for tag, arr in (('pred', pred_arr), ('gt', gt_arr)):
        block = {}
        tumor_mask = arr == TUMOR
        if 'panvasc' in methods:
            tumor_verts = surface_points(tumor_mask, zooms, max_tumor_points)
            pv = {}
            for label, name in VESSELS.items():
                m, err = panvasc_vessel(tumor_verts, arr == label, zooms, taus, max_tumor_points)
                pv[name] = m if m is not None else {'error': err}
            overall = {}
            vessel_names = [v for v in VESSELS.values()]
            for tau in taus:
                key = '%.1f' % tau
                emaxs = [pv[v][key]['emax_deg'] for v in vessel_names
                         if isinstance(pv[v], dict) and key in pv[v]]
                auecs = [pv[v][key]['auec_deg_mm'] for v in vessel_names
                         if isinstance(pv[v], dict) and key in pv[v]]
                overall[key] = {
                    'max_emax_deg': float(max(emaxs)) if emaxs else None,
                    'sum_auec_deg_mm': float(sum(auecs)) if auecs else None,
                }
            pv['overall'] = overall
            block['panvasc'] = pv
        if 'curvas' in methods:
            cv = {}
            for label, name in VESSELS.items():
                m, err = curvas_vessel(arr == label, tumor_mask, affine)
                cv[name] = m if m is not None else {'error': err}
            vals = [cv[v]['max'] for v in cv if 'max' in cv[v]]
            cv['overall'] = {'max_deg': float(max(vals)) if vals else None}
            block['curvas'] = cv
        result[tag] = block
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cases', required=True, help='TEST_SET.json')
    ap.add_argument('--pred-dir', required=True, help='directory with <case>.nii.gz predictions')
    ap.add_argument('--arm', choices=['A', 'B'], required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--out', required=True)
    ap.add_argument('--methods', default='panvasc,curvas')
    ap.add_argument('--tau', default='1,2,3')
    ap.add_argument('--max-tumor-points', type=int, default=200000)
    ap.add_argument('--gt-as-pred', action='store_true',
                    help='self-test: use remapped GT as the prediction (no files written)')
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    taus = [float(t) for t in args.tau.split(',') if t.strip()]
    out_path = Path(args.out)
    existing = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text())
        except Exception:
            existing = {}
    cases = json.loads(Path(args.cases).read_text())['cases']
    selected = [c for i, c in enumerate(cases) if i % args.shards == args.shard]
    if args.gt_as_pred:
        pred_dir = None
    else:
        pred_dir = Path(args.pred_dir)

    results = dict(existing.get('cases', {}))
    for idx, c in enumerate(selected, 1):
        cid = c['case_id']
        if cid in results and results[cid].get('status') == 'OK':
            print('SKIP %s' % cid, flush=True)
            continue
        started = time.time()
        try:
            gt_native, zooms, units, affine = load_label(c['label'])
            gt = remap_native(gt_native)
            if pred_dir is None:
                pred = gt.copy()
            else:
                pred, pzoom, punits, paffine = load_label(pred_dir / (cid + '.nii.gz'))
                if tuple(pzoom) != tuple(zooms):
                    raise RuntimeError('pred/gt zoom mismatch')
                if not np.allclose(paffine, affine, atol=1e-4):
                    raise RuntimeError('pred/gt affine mismatch')
            metrics = case_metrics(pred, gt, zooms, affine, taus, methods, args.max_tumor_points)
            metrics['units'] = units
            metrics['status'] = 'OK'
            metrics['seconds'] = round(time.time() - started, 2)
            results[cid] = metrics
            print('OK %s %.1fs' % (cid, metrics['seconds']), flush=True)
        except Exception as exc:  # per-case isolation
            results[cid] = {'status': 'ERROR', 'error': repr(exc),
                            'traceback': traceback.format_exc(),
                            'seconds': round(time.time() - started, 2)}
            print('ERROR %s %r' % (cid, exc), flush=True)
        payload = {'schema': 'panvasc-curvas-angles-v1', 'arm': args.arm,
                   'shard': args.shard, 'shards': args.shards,
                   'taus': taus, 'methods': methods,
                   'gt_as_pred': bool(args.gt_as_pred),
                   'approximations': APPROXIMATIONS,
                   'cases': results}
        tmp = out_path.with_suffix(out_path.suffix + '.tmp')
        with open(tmp, 'w') as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write('\n')
        os.replace(tmp, out_path)
    ok = sum(1 for r in results.values() if r.get('status') == 'OK')
    print('DONE %d/%d ok' % (ok, len(results)), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
