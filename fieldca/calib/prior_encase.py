"""TRAIN-only priors for the encasement synthesis (C6). Same geometry code as perivasc.py (angle_sdf multi-label, iso=1).
Per real TRAIN case (MANIFEST real_train, 872) and GT vessel (CA / SMA / veins) in contact with GT tumour:
  stations: contact angle A (tau 2 mm), equal-area radius req, narrowing = req / median req of non-contact stations of the same
            branch within 20 mm (>= 8 such stations), exactly as perivasc.py
  pair:     E_max, longitudinal contact extent (mm), extent with A > 180
  ends:     branch ends lying within 3 mm of the tumour and > 5 mm from any other branch (vessel interrupted in the tumour)
  cuff:     composition of the 0-3 mm shell outside the contact wall (vessel voxels 26-adjacent to tumour): tumour / pancreas /
            other (fat, unlabeled), to check that tumour occupies the perivascular cuff where it touches
usage: prior_encase.py OUT.json NPROC"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

from fieldca.metrics import angle_metrics as am
from fieldca.metrics import angle_sdf as AS
from fieldca.metrics.arc_ray import longest_station_run
from fieldca import site as _site

MAN = str(_site.inp('panvasc_manifest'))
VN = {1: 'CA', 2: 'SMA', 3: 'veins'}
PANC = (17, 18, 19, 20)


def one(c):
    cid = c['case_id']
    try:
        native, zooms, _, _ = am.load_label(c['label'])
        gt = am.remap_native(native)
        sp = np.asarray(zooms, float)
        t = gt == am.TUMOR
        out = {'zooms': sp.tolist(), 'tumour_ml': float(t.sum() * np.prod(sp) / 1000), 'v': {}}
        if not t.any():
            return cid, dict(status='OK', **out)
        dtum = ndi.distance_transform_edt(~t, sampling=sp)
        for v, vn in VN.items():
            vm = gt == v
            if vm.sum() < 50 or dtum[vm].min() > 3.0:
                continue
            m, err = AS.vessel_angles(t, vm, tuple(zooms), [2.0], dict(iso=True), return_detail=True)
            if m is None:
                out['v'][vn] = {'error': err}; continue
            d = m['_detail']
            st, surf, exc, groups, ds = d['stations'], d['surf'], d['excluded'], d['groups'], d['ds']
            A = (d['dm'] <= 2.0 + 1e-9).sum(1) * 2.0
            r = np.linalg.norm(np.where(np.isfinite(surf), surf, np.nan) - st[:, None, :], axis=2)
            with np.errstate(invalid='ignore'):
                req = np.sqrt(np.nanmean(r ** 2, axis=1))
            okst = np.isfinite(surf).all(2).mean(1) > 0.9
            rows = []
            for g in groups:
                s = np.cumsum(ds[g])
                use = okst[g] & ~exc[g]
                nc = use & (A[g] == 0)
                for j in range(len(g)):
                    if not use[j] or A[g[j]] == 0:
                        continue
                    near = nc & (np.abs(s - s[j]) <= 20.0) & (np.abs(s - s[j]) > 1.0)
                    if near.sum() < 8:
                        continue
                    rows.append([float(A[g[j]]), float(req[g[j]] / np.median(req[g][near])), float(req[g[j]])])
            # branch ends inside the tumour
            ends_in = 0
            for gi, g in enumerate(groups):
                others = np.vstack([st[h] for hi, h in enumerate(groups) if hi != gi]) if len(groups) > 1 else np.zeros((0, 3))
                for e in (g[0], g[-1]):
                    p = np.round(st[e] / sp).astype(int)
                    p = np.clip(p, 0, np.array(t.shape) - 1)
                    far = (len(others) == 0) or np.min(np.linalg.norm(others - st[e], axis=1)) > 5.0
                    if dtum[tuple(p)] <= 3.0 and far:
                        ends_in += 1
            # perivascular cuff composition outside the contact wall
            cw = vm & ndi.binary_dilation(t, np.ones((3, 3, 3), bool))
            cuff = {}
            if cw.any():
                idx = np.nonzero(vm)
                mg = (8.0 / sp).astype(int) + 2
                lo = [max(0, int(idx[i].min()) - mg[i]) for i in range(3)]
                hi = [min(vm.shape[i], int(idx[i].max()) + mg[i] + 1) for i in range(3)]
                sl = tuple(slice(lo[i], hi[i]) for i in range(3))
                dv, fi = ndi.distance_transform_edt(~vm[sl], sampling=sp, return_indices=True)
                shell = (dv > 0) & (dv <= 3.0)
                own = cw[sl][fi[0], fi[1], fi[2]]
                sel = shell & own & ~np.isin(gt[sl], (1, 2, 3))
                g_, n_ = gt[sl][sel], native[sl][sel]
                n = max(int(sel.sum()), 1)
                cuff = dict(n=int(sel.sum()), tumour=float((g_ == 7).sum() / n), pancreas=float(np.isin(n_, PANC).sum() / n),
                            other=float(((g_ != 7) & ~np.isin(n_, PANC)).sum() / n))
            out['v'][vn] = dict(emax=float(A.max()), long_contact_mm=longest_station_run(A > 0, groups, ds),
                                long_gt180_mm=longest_station_run(A > 180, groups, ds), rows=rows, n_branch=len(groups),
                                ends_in_tumour=ends_in, cuff=cuff)
        return cid, dict(status='OK', **out)
    except Exception as e:
        import traceback
        return cid, dict(status='ERROR', error=repr(e), tb=traceback.format_exc()[-600:])


if __name__ == '__main__':
    rows = json.load(open(MAN))['real_train']
    if '--smoke' in sys.argv:
        rows = rows[:6]
    with Pool(int(sys.argv[2])) as p:
        res = dict(p.imap_unordered(one, rows, chunksize=1))
    Path(sys.argv[1]).write_text(json.dumps(res))
    print('PRIOR_DONE', len(res), sum(v['status'] != 'OK' for v in res.values()))
