"""Stage C (2026-12-05): cyst edge width from PanTS TRAIN cysts (partial-volume model). Measurement + one-parameter fit.
Prior: a cyst is fluid of one HU f behind a thin wall; the image is the fluid / parenchyma step blurred by the scanner and the
label sits on the visible edge (label = image extent, edge centre x0 = 0). Model image inside the label:
    I(depth) = p + (f - p) * Phi(depth / sigma)
p = the cyst's own ring HU (pancreas 1-5 mm outside the label, raw median), depth = EDT inside the cyst's own TRAIN label.
f per phase = median over TRAIN cysts with a core (>= 20 voxels at depth >= CORE_MM) of the core's raw median HU.
Fit: sigma minimises the median over TRAIN cysts of |model HU_med - observed HU_med| (raw label median), grid SIGMAS.
Reported: f per phase (n), fitted sigma, residual by size bin (tiny < 0.5 ml, small 0.5-2, large >= 2), and on cysts with
a core the observed vs model depth profile (0.5 mm bins). Compare: the solid edge model (pancreas side sigma 2.1, x0 -1.6 mm).
usage: python -m fieldca.calib.cyst_edge OUT.json [NPROC]"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.special import ndtr

from fieldca import site as _site

PANC, TUM = (17, 18, 19, 20), 28
CORE_MM = 3.0
SIGMAS = tuple(np.round(np.arange(0.2, 3.01, 0.1), 2))
BINS = np.arange(0.0, 6.01, 0.5)


def _case(item):
    from scipy import ndimage as ndi
    from fieldca.calib import lesion_signs as LS
    cid, ctp, lbp, comps = item
    try:
        ct, lab, sp = LS.load(ctp, lbp)
        z = np.argwhere(lab == TUM); m = np.ceil(10 / np.asarray(sp)).astype(int)
        lo = np.maximum(z.min(0) - m, 0); hi = np.minimum(z.max(0) + 1 + m, lab.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        C, L = ct[sl].astype(np.float32), lab[sl]
        cc, _ = ndi.label(L == TUM, np.ones((3, 3, 3)))
        out = []
        for comp in comps:
            M = cc == comp
            din = ndi.distance_transform_edt(M, sampling=sp); dout = ndi.distance_transform_edt(~M, sampling=sp)
            ring = ~M & (dout > 1) & (dout <= 5) & np.isin(L, PANC)
            if ring.sum() < 10: continue
            d = din[M]; v = C[M]
            core = M & (din >= CORE_MM)
            prof = [float(np.median(v[(d > a) & (d <= b)])) if ((d > a) & (d <= b)).sum() >= 10 else None for a, b in zip(BINS[:-1], BINS[1:])]
            out.append(dict(case=cid, comp=comp, ml=float(M.sum() * np.prod(sp) / 1000), hu_med=float(np.median(v)),
                            ring=float(np.median(C[ring])), core=float(np.median(C[core])) if core.sum() >= 20 else None,
                            depth=[float(x) for x in np.sort(d)], profile=prof))
        return out
    except Exception as e:
        return [dict(case=cid, error=repr(e))]


def model_med(depth, p, f, s):
    return float(np.median(p + (f - p) * ndtr(np.asarray(depth) / s)))


def main(out, nproc=16):
    from fieldca.calib.attenuation import train_rows, size_bin
    from fieldca.calib.targets_table import LABEL_ANOMALIES
    T = train_rows()
    MAN = {r['case_id']: r for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    by, ph = {}, {}
    for r in T['rows']:
        if r['case'] not in MAN or (r['case'], r['comp']) in LABEL_ANOMALIES or r['cls'] != 'cyst': continue
        by.setdefault(r['case'], []).append(r['comp']); ph[r['case']] = r['phase']
    with Pool(nproc) as p:
        R = [x for rs in p.map(_case, [(c, MAN[c]['ct'], MAN[c]['label'], cs) for c, cs in sorted(by.items())], chunksize=1) for x in rs]
    L = [dict(r, phase=ph[r['case']]) for r in R if 'error' not in r]
    f = {}
    for p_ in ('Non-contrast', 'Arterial', 'Venous'):
        cs = [l['core'] for l in L if l['phase'] == p_ and l['core'] is not None]
        if len(cs) >= 3: f[p_] = dict(f=float(np.median(cs)), n=len(cs))
    L = [l for l in L if l['phase'] in f]
    res = dict(method=__doc__.split('usage')[0], f=f, n=len(L), grid={})
    for s in SIGMAS:
        e = [model_med(l['depth'], l['ring'], f[l['phase']]['f'], s) - l['hu_med'] for l in L]
        res['grid'][str(s)] = float(np.median(np.abs(e)))
    sb = min(res['grid'], key=res['grid'].get); s = float(sb); res['sigma'] = s
    bins = {}
    for l in L:
        l['model'] = model_med(l['depth'], l['ring'], f[l['phase']]['f'], s)
        l['model_solid_edge'] = float(np.median(l['ring'] + (f[l['phase']]['f'] - l['ring']) * ndtr((np.asarray(l['depth']) - 1.6) / 2.1)))
        bins.setdefault(size_bin(l['ml']), []).append(l)
    res['by_size'] = {}
    for k, ll in bins.items():
        r_ = np.array([l['model'] - l['hu_med'] for l in ll]); r2 = np.array([l['model_solid_edge'] - l['hu_med'] for l in ll])
        res['by_size'][k] = dict(n=len(ll), obs_med=float(np.median([l['hu_med'] for l in ll])), model_med=float(np.median([l['model'] for l in ll])),
                                 resid_median=float(np.median(r_)), resid_q25_q75=[float(np.percentile(r_, 25)), float(np.percentile(r_, 75))],
                                 solid_edge_resid_median=float(np.median(r2)))
    pr = [l for l in L if l['core'] is not None]
    mids = (BINS[:-1] + BINS[1:]) / 2
    res['profile'] = dict(n=len(pr), depth_mm=[float(x) for x in mids],
                          obs_minus_core=[float(np.median([l['profile'][i] - l['core'] for l in pr if l['profile'][i] is not None])) if any(l['profile'][i] is not None for l in pr) else None for i in range(len(mids))],
                          model_minus_core=[float(np.median([(l['ring'] - f[l['phase']]['f']) * (1 - ndtr(m_ / s)) for l in pr])) for m_ in mids])
    for l in L: l.pop('depth', None)
    res['lesions'] = L
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(res, indent=1))
    print('n cysts', len(L), 'fluid f', f)
    print('grid', {k: round(v, 1) for k, v in res['grid'].items()})
    print('fitted sigma', s)
    for k, v in res['by_size'].items(): print(k, v)
    print('profile (obs - core, model - core) by depth', [(m_, None if a is None else round(a, 1), round(b, 1)) for m_, a, b in zip(res['profile']['depth_mm'], res['profile']['obs_minus_core'], res['profile']['model_minus_core'])], 'n', len(pr))


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
