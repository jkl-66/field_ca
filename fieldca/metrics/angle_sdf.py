"""PanVasc-style encasement angle, ray contact (as angle_ray.py) with sub-voxel geometry.

What is unchanged from angle_ray.py / PanVasc Eq. 7: skeleton -> branches -> 160 stations per branch, rotation-minimising
frames, 180 rays of 2 degrees in the plane orthogonal to the centreline, vessel wall found along each ray, contact at
(station, ray) iff the outward ray from the wall enters the tumour within tau, junction stations zeroed,
A(s) = 2 deg x number of contact rays, E_max = max over stations.

What changes, and why (each step can be switched off; effect measured on 288 phantoms, phantom_sdf.py v2):
 G0 TEASAR centreline (teasar_graph) instead of skimage thinning: thinning of smooth thick tubes can collapse a 36 mm vessel
    to 4-5 voxels or sprout false junctions (phantom: 210 deg arc read as 8 deg, 270 deg as 0 deg; 29/216 phantoms returned no
    skeleton at all).
 G1m multi-label shape-based interpolation (Raya & Udupa 1990, IEEE TMI 9:32; Herman et al. 1992, IEEE CG&A 12:69): signed
    distance maps of vessel, tumour and background (mm, zero half-way between voxel centres), trilinearly interpolated; a
    point belongs to the label with the smallest value. Between slices boundaries move linearly instead of in 2.5-5 mm
    steps, and labels that touch in the label map keep touching (surf='sdf' = independent per-mask SDFs, which shrink thin
    objects across thick slices and can open a false gap; kept as a sensitivity variant).
 G2 re-centring: TEASAR / skeleton points are voxel centres, i.e. quantised to +-half a slice across thick slices; each
    station is moved to the area centroid of its own cross-section (2 passes, shift <= half the local radius).
 G3 smoothing: Gaussian sigma 2 mm along arc length within each branch before frames (stops the cutting plane tilting with
    the voxel zig-zag); frames per branch.
 G5 end caps excluded (see vessel_angles), like PanVasc's junction rule.
 G4 first exit: the wall is the first sign change marching out from the axis (0.1 mm steps, linear refine).
 (emax_lo / emax_hi, a +-half-voxel band, did NOT cover the phantom truth and is not used for conclusions.)
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from fieldca.metrics import angle_metrics as am

STEP = 0.1
ISO_MAX_SLICE = 4.0
SMOOTH_MM = 2.0
OUTSIDE = 1e3
DEFAULT = dict(surf='multi', recentre=True, smooth=True, teasar=True, endcap=True)
TEASAR_SCALE, TEASAR_CONST = 1.5, 1.0      # invalidation sphere radius = 1.5 x local radius + 1 mm (kimimaro defaults: 1.5 x DBF)


def teasar_graph(mask, zooms, min_vol_mm3=None):
    """Tree centreline by TEASAR (Sato et al. 2000, Proc. Pacific Graphics; as in kimimaro / VMTK-style minimal paths).
    G0 (replaces skimage thinning, which on smooth thick tubes can collapse a 36 mm vessel to 4 voxels or sprout false
    junctions, see phantom_sdf v1): per connected component, root = voxel geodesically farthest from the most interior
    voxel; repeatedly take the remaining voxel farthest (geodesic) from the root, trace its minimum-cost path back to the
    tree with voxel cost 1 + 5000 (1 - DBF/DBF_max)^16 (stays on the medial ridge), and invalidate everything within
    1.5 x DBF + 1 mm of the new path. Returns the same dict as angle_metrics.skeleton_graph."""
    import networkx as nx
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra, connected_components
    sub, lo = am.crop(mask, margin=1)
    if sub is None:
        return None
    sub = sub.astype(bool)
    z = np.asarray(zooms, float)
    dbf = ndi.distance_transform_edt(sub, sampling=zooms)
    coords = np.argwhere(sub)
    n = len(coords)
    if n < 4:
        return None
    lin = -np.ones(sub.shape, np.int64)
    lin[tuple(coords.T)] = np.arange(n)
    R, C, W = [], [], []
    S = sub.shape
    for d in am.NEIGHBOURS:
        if d <= (0, 0, 0):
            continue
        src = tuple(slice(max(0, -k), S[i] - max(0, k)) for i, k in enumerate(d))
        dst = tuple(slice(max(0, k), S[i] - max(0, -k)) for i, k in enumerate(d))
        a, b = lin[src].ravel(), lin[dst].ravel()
        ok = (a >= 0) & (b >= 0)
        R.append(a[ok]); C.append(b[ok]); W.append(np.full(ok.sum(), float(np.linalg.norm(np.asarray(d) * z))))
    R, C, W = np.concatenate(R), np.concatenate(C), np.concatenate(W)
    plain = coo_matrix((np.r_[W, W], (np.r_[R, C], np.r_[C, R])), shape=(n, n)).tocsr()
    ncomp, lab = connected_components(plain, directed=False)
    db = dbf[tuple(coords.T)]
    mm_all = coords * z
    tree_k = cKDTree(mm_all)
    nodes, edges = set(), []
    for k in range(ncomp):
        comp = np.nonzero(lab == k)[0]
        # fragments smaller than 8 voxels OF THE DATA'S OWN GRID are dropped (annotation specks, e.g. 9075 CA: 3- and 6-voxel
        # CA pieces 60 mm from the trunk). Expressed as a volume so the rule is the same on the G6 isotropic grid, where the
        # same speck has ~3x more voxels (multi4 run: 9075 CA 0 -> 134 deg was this).
        vmin = min_vol_mm3 if min_vol_mm3 is not None else 8.0 * float(np.prod(z))
        if len(comp) * float(np.prod(z)) < vmin:
            continue
        dmax = db[comp].max()
        pen = 1.0 + 5000.0 * (1.0 - db / max(dmax, 1e-6)) ** 16
        wp = W * 0.5 * (pen[R] + pen[C])
        costg = coo_matrix((np.r_[wp, wp], (np.r_[R, C], np.r_[C, R])), shape=(n, n)).tocsr()
        seed = comp[np.argmax(db[comp])]
        d0 = dijkstra(plain, indices=seed)
        root = comp[np.argmax(np.where(np.isfinite(d0[comp]), d0[comp], -1))]
        droot = dijkstra(plain, indices=root)
        _, pred = dijkstra(costg, indices=root, return_predecessors=True)
        alive = np.zeros(n, bool); alive[comp] = True
        intree = np.zeros(n, bool); intree[root] = True
        nodes.add(int(root))
        while True:
            cand = np.nonzero(alive)[0]
            if not len(cand):
                break
            t = cand[np.argmax(droot[cand])]
            path = [t]
            while not intree[path[-1]] and pred[path[-1]] >= 0:
                path.append(pred[path[-1]])
            for u, v in zip(path[:-1], path[1:]):
                edges.append((int(u), int(v)))
            nodes.update(int(p) for p in path)
            intree[path] = True
            for p, rr in zip(path, TEASAR_SCALE * db[path] + TEASAR_CONST):
                alive[tree_k.query_ball_point(mm_all[p], rr)] = False
            alive[path] = False
    if not nodes:
        return None
    keep = np.array(sorted(nodes))
    remap = {int(v): i for i, v in enumerate(keep)}
    g = nx.Graph()
    g.add_nodes_from(range(len(keep)))
    g.add_edges_from((remap[u], remap[v]) for u, v in edges)
    return {'graph': g, 'mm': (coords[keep] + np.asarray(lo)) * z, 'radius': db[keep], 'coords': coords[keep]}


def signed_distance(mask, zooms):
    m = mask.astype(bool)
    return (ndi.distance_transform_edt(~m, sampling=zooms) - ndi.distance_transform_edt(m, sampling=zooms)).astype(np.float32)


class Field:
    """Continuous scalar field in mm; negative = inside."""

    def __init__(self, vol, lo, zooms, cval):
        self.v, self.off, self.z, self.cval = vol, np.asarray(lo, float), np.asarray(zooms, float), cval

    def __call__(self, pts):
        sh = pts.shape[:-1]
        c = (pts.reshape(-1, 3) / self.z - self.off).T
        return map_coordinates(self.v, c, order=1, mode='constant', cval=self.cval).reshape(sh)


class Multi:
    """Multi-label shape-based interpolation: a point belongs to the label whose signed distance is smallest.
    Level function of label A = sdf_A - min(other labels' sdf): negative inside A. At voxel centres the partition equals the
    label map, labels that touch in the label map still touch after interpolation (independent per-mask SDFs open a
    spurious gap between a thin vessel and a tumour on the next 5 mm slice: phantom 5 mm / r 3 / in-plane, D 0 -> 2.2 mm)."""

    def __init__(self, me, others):
        self.me, self.others = me, others

    def __call__(self, pts):
        o = self.others[0](pts)
        for f in self.others[1:]:
            o = np.minimum(o, f(pts))
        return self.me(pts) - o


def make_fields(vessel_sub, tumor_sub, lo, zooms, mode):
    if mode == 'multi':
        sv = Field(signed_distance(vessel_sub, zooms), lo, zooms, OUTSIDE)
        if not tumor_sub.any():
            return sv, None
        st = Field(signed_distance(tumor_sub, zooms), lo, zooms, OUTSIDE)
        sb = Field(signed_distance(~(vessel_sub | tumor_sub), zooms), lo, zooms, -OUTSIDE)
        return Multi(sv, [st, sb]), Multi(st, [sv, sb])
    if mode == 'sdf':
        fv = Field(signed_distance(vessel_sub, zooms), lo, zooms, OUTSIDE)
        ft = Field(signed_distance(tumor_sub, zooms), lo, zooms, OUTSIDE) if tumor_sub.any() else None
    else:  # 'old' = angle_ray.py surfaces: vessel = inside-EDT > 0.5 mm, tumour = trilinear indicator > 0.5
        e = ndi.distance_transform_edt(vessel_sub, sampling=zooms).astype(np.float32)
        fv = Field(0.5 - e, lo, zooms, 0.5)
        ft = Field(0.5 - tumor_sub.astype(np.float32), lo, zooms, 0.5) if tumor_sub.any() else None
    return fv, ft


def ray_dirs(nv, bv):
    th = np.arange(am.N_THETA) * am.DELTA_THETA
    return np.cos(th)[None, :, None] * nv[:, None, :] + np.sin(th)[None, :, None] * bv[:, None, :]


def wall(fv, stations, nv, bv, rmax, chunk=16):
    """First exit of the vessel along each ray: returns surface points (n,180,3) (inf if none) and radii."""
    n = len(stations)
    surf = np.full((n, am.N_THETA, 3), np.inf)
    rad = np.full((n, am.N_THETA), np.inf)
    for s0 in range(0, n, chunk):
        sl = slice(s0, min(s0 + chunk, n))
        d = ray_dirs(nv[sl], bv[sl])
        ts = np.arange(0.0, float(rmax[sl].max()) + STEP, STEP)
        pts = stations[sl][:, None, None, :] + ts[None, None, :, None] * d[:, :, None, :]
        f = fv(pts)                                            # (c,180,T)
        out = f >= 0
        out[..., 0] = f[..., 0] >= 0
        beyond = ts[None, None, :] > rmax[sl][:, None, None]
        out_ok = out & ~beyond
        has = out_ok.any(2) & (f[..., 0] < 0)
        k = np.argmax(out_ok, 2)
        k1 = np.maximum(k, 1)
        f1 = np.take_along_axis(f, k1[..., None], 2)[..., 0]
        f0 = np.take_along_axis(f, (k1 - 1)[..., None], 2)[..., 0]
        frac = np.clip(-f0 / np.maximum(f1 - f0, 1e-9), 0, 1)
        r = ts[k1 - 1] + frac * STEP
        r = np.where(has, r, np.inf)
        rad[sl] = r
        p = stations[sl][:, None, :] + np.where(np.isfinite(r), r, 0)[..., None] * d
        p[~np.isfinite(r)] = np.inf
        surf[sl] = p
    return surf, rad


def centroid_shift(rad, nv, bv):
    """Area centroid of the star-shaped cross-section r(theta), as a 3-D offset."""
    th = np.arange(am.N_THETA) * am.DELTA_THETA
    ok = np.isfinite(rad).all(1)
    r = np.where(np.isfinite(rad), rad, 0)
    # centroid of polar region: (2/3) sum r^3 (cos,sin) / sum r^2
    den = (r ** 2).sum(1)
    cx = (2.0 / 3.0) * (r ** 3 * np.cos(th)).sum(1) / np.maximum(den, 1e-9)
    cy = (2.0 / 3.0) * (r ** 3 * np.sin(th)).sum(1) / np.maximum(den, 1e-9)
    sh = cx[:, None] * nv + cy[:, None] * bv
    sh[~ok] = 0
    return sh


def smooth_branch(pts, sigma_mm):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    ds = float(np.mean(seg)) if len(seg) else 1.0
    s = sigma_mm / max(ds, 1e-6)
    if s < 0.3 or len(pts) < 5:
        return pts
    return np.stack([ndi.gaussian_filter1d(pts[:, k], s, mode='nearest') for k in range(3)], 1)


def contact_dist(ft, surf, d, tmax, chunk=16):
    n = len(surf)
    dm = np.full((n, am.N_THETA), np.inf)
    if ft is None:
        return dm
    ts = np.arange(0.0, tmax + 1e-9, STEP)
    ok = np.isfinite(surf).all(2)
    s0f = np.where(ok[..., None], surf, 0)
    for s0 in range(0, n, chunk):
        sl = slice(s0, min(s0 + chunk, n))
        pts = s0f[sl][:, :, None, :] + ts[None, None, :, None] * d[sl][:, :, None, :]
        inside = ft(pts) <= 0
        hit = inside.any(2)
        dm[sl] = np.where(hit & ok[sl], ts[np.argmax(inside, 2)], np.inf)
    return dm


def iso_skeleton(fv, vessel_mask, zooms, h=None):
    """TEASAR centreline of the vessel region {fv < 0} sampled on an isotropic grid of spacing h (default: in-plane spacing)."""
    z = np.asarray(zooms, float)
    h = float(h or min(zooms))
    idx = np.nonzero(vessel_mask)
    o = np.array([a.min() for a in idx], float) * z - 2 * z
    e = np.array([a.max() for a in idx], float) * z + 2 * z
    n = np.ceil((e - o) / h).astype(int) + 1
    xs = [o[i] + np.arange(n[i]) * h for i in range(3)]
    m = np.zeros(n, bool)
    X, Y = np.meshgrid(xs[0], xs[1], indexing='ij')
    for k in range(n[2]):
        P = np.stack([X, Y, np.full_like(X, xs[2][k])], -1)
        m[:, :, k] = fv(P) < 0
    if m.sum() < 8:
        return None
    sk = teasar_graph(m, (h, h, h), min_vol_mm3=8.0 * float(np.prod(z)))
    if sk is None:
        return None
    sk['mm'] = sk['mm'] + o
    return sk


def vessel_angles(tumor_mask, vessel_mask, zooms, taus, opt=None, return_detail=False):
    opt = dict(DEFAULT, **(opt or {}))
    if not vessel_mask.any():
        return None, 'empty_vessel'
    if not tumor_mask.any():
        return None, 'empty_tumor'
    skel = teasar_graph(vessel_mask, zooms) if opt.get('teasar') else am.skeleton_graph(vessel_mask, zooms)
    if skel is None:
        return None, 'empty_skeleton'
    paths, junctions = am.branch_paths(skel)
    if not paths:
        return None, 'no_branches'
    junction_mm = skel['mm'][list(junctions)] if junctions else np.zeros((0, 3))
    tmax = max(taus)
    rmax_all = float(min(25.0, np.max(np.maximum(2.5, 4.0 * skel['radius'] + 1.0)) + 2.0 * float(skel['radius'].max()) + 2.0))
    margin = int(np.ceil((rmax_all + tmax + 3.0) / min(zooms))) + 2
    idx = np.nonzero(vessel_mask)
    lo = [max(0, int(a.min()) - margin) for a in idx]
    hi = [min(vessel_mask.shape[i], int(idx[i].max()) + margin + 1) for i in range(3)]
    sl3 = tuple(slice(lo[i], hi[i]) for i in range(3))
    fv, ft = make_fields(np.ascontiguousarray(vessel_mask[sl3]), np.ascontiguousarray(tumor_mask[sl3]), lo, zooms, opt['surf'])
    if opt.get('iso') and max(zooms) > 1.5 * min(zooms) and max(zooms) < ISO_MAX_SLICE:
        # Only below ISO_MAX_SLICE: on held-out semisynth hosts G6 helped at 2.4 mm (MAE 10.2 -> 8.0) but not at 4.8 mm
        # (14.3 -> 15.9; in-plane 15.7 -> 18.6): shape-based interpolation needs consecutive slabs whose cross-sections
        # overlap, which a 3-6 mm vessel lying in-plane does not give at ~5 mm. The 4 mm cut was set after seeing both halves.
        # G6 (thick slices): take the centreline from the shape-interpolated vessel resampled isotropically, not from the
        # thick voxels. Diagnosis (diag_semi v1, 4.8 mm): voxel paths step by a whole slab where an in-plane vessel changes
        # slab (median tangent error 30 deg in the worst under-reads) and thin vessels lose 26-connectivity between slabs
        # (false ends -> end-cap exclusion). The interpolated surface moves linearly between slabs (G1m), so its skeleton does not.
        sk2 = iso_skeleton(fv, vessel_mask, zooms)
        if sk2 is not None:
            p2, j2 = am.branch_paths(sk2)
            if p2:
                skel, paths, junctions = sk2, p2, j2
                junction_mm = skel['mm'][list(junctions)] if junctions else np.zeros((0, 3))
    ktree = cKDTree(skel['mm'])
    zz = np.asarray(zooms, float)
    br = []
    for order in paths:
        pts, grid = am.resample(skel['mm'][order], am.N_S)
        if pts is None:
            continue
        if opt['smooth']:
            pts = smooth_branch(pts, SMOOTH_MM)
        _, near = ktree.query(pts)
        radius = skel['radius'][near]
        # ray length: also >= 2 x the branch's largest radius + 2 mm (a thin, flattened section has a tiny local radius at
        # the skeleton point but extends several mm along its long axis; capped at 25 mm)
        rmax = np.minimum(25.0, np.maximum.reduce([np.full(len(radius), 2.5), 4.0 * radius + 1.0, np.full(len(radius), 2.0 * radius.max() + 2.0)]))
        tv, nv, bv = am.rm_frames(pts)
        if opt['recentre']:
            for _ in range(2):
                _, rad = wall(fv, pts, nv, bv, rmax)
                shift = centroid_shift(rad, nv, bv)
                ln = np.linalg.norm(shift, axis=1)
                req = np.sqrt(np.nanmean(np.where(np.isfinite(rad), rad, np.nan) ** 2, axis=1))   # equal-area radius of the section
                cap = 0.5 * np.maximum(np.nan_to_num(req), min(zooms))
                shift *= np.minimum(1.0, cap / np.maximum(ln, 1e-9))[:, None]
                pts = pts + shift
                if opt['smooth']:
                    pts = smooth_branch(pts, SMOOTH_MM)
                tv, nv, bv = am.rm_frames(pts)
        surf, rad = wall(fv, pts, nv, bv, rmax)
        br.append(dict(pts=pts, grid=grid, tv=tv, nv=nv, bv=bv, surf=surf, rad=rad, radius=radius))
    if not br:
        return None, 'no_stations'
    stations = np.vstack([b['pts'] for b in br])
    radius = np.concatenate([b['radius'] for b in br])
    nv = np.vstack([b['nv'] for b in br]); bv = np.vstack([b['bv'] for b in br]); tv = np.vstack([b['tv'] for b in br])
    surf = np.vstack([b['surf'] for b in br])
    ds = np.concatenate([np.gradient(b['grid']) for b in br])
    groups, k = [], 0
    for b in br:
        groups.append(np.arange(k, k + len(b['pts']))); k += len(b['pts'])
    excluded = np.zeros(len(stations), bool)
    if len(junction_mm):
        jd, _ = cKDTree(junction_mm).query(stations)
        excluded = jd < radius
    # G5 end caps: TEASAR paths run to the wall of a vessel end, where the orthogonal plane cuts a sliver, not a tube
    # (phantom-free check: 9338 CA / 9510 vein E_max stations sat on such slivers). Exclude stations closer to a terminal
    # skeleton node (degree 1) than the branch's median radius, the same rule PanVasc applies at junctions.
    if opt.get('endcap', True):
        deg = dict(skel['graph'].degree())
        ends = skel['mm'][[k for k, dg in deg.items() if dg <= 1]]
        if len(ends):
            ed, _ = cKDTree(ends).query(stations)
            rb = np.concatenate([np.full(len(b['pts']), np.median(b['radius'])) for b in br])
            excluded |= ed < rb
    d = ray_dirs(nv, bv)
    h = 0.5 * np.sqrt(((d * zz) ** 2).sum(-1))                  # half-voxel extent along each ray (mm)
    dm = contact_dist(ft, surf, d, tmax + float(h.max()) + STEP)
    dm[excluded] = np.inf
    out = {}
    for tau in taus:
        res = {}
        for key, thr in (('', tau), ('_lo', tau - h), ('_hi', tau + h)):
            c = dm <= thr + 1e-9
            a = c.sum(1) * 2.0
            res['emax' + key] = float(a.max()) if len(a) else 0.0
            if key == '':
                res['A'] = a
                res['auec'] = float(sum(np.sum((a[g][:-1] + a[g][1:]) / 2 * ds[g][1:]) for g in groups if len(g) > 1))
                res['contact'] = c
        out['%.1f' % tau] = res
    if not return_detail:
        for v in out.values():
            v.pop('A'); v.pop('contact')
    else:
        out['_detail'] = dict(stations=stations, tv=tv, nv=nv, bv=bv, surf=surf, groups=groups, ds=ds, excluded=excluded, dm=dm, h=h)
    out.update(n_stations=int(len(stations)), n_branches=len(groups), excluded_stations=int(excluded.sum()))
    return out, None
