"""Which secondary signs separate REAL TRAIN iso lesions from same-size pseudo-lesions in healthy TRAIN pancreas (the null set
of fieldca.calib.lesion_signs used for the iso cut), and which of them the generator reproduces (measurement only).

Rows: iso lesions of fieldca.calib.attenuation.train_rows (the class / phase of the attenuation table); null = the same
pseudo-lesions as lesion_signs mode null (identical balls: same rng crc32(case), volume quantiles and k = 3; only rows that
attenuation keeps, i.e. HU-phase-checked cases with a delta).
Operators (one function for lesion, null and synthetic; the crop and gland EDT of lesion_signs.case_arrays):
  texture     fieldca.calib.interior.measure_lesion: sd_core_over_par, acf_fwhm_mm (core at depth >= D; small balls have
              no core), and lesion_signs grain_ratio / sd_ratio
  bulge       lesion_signs bulge (max gland EDT over the lesion / p90 of gland EDT > 20 mm away)
  duct        along the gland axis (head 19 centroid -> tail 20 centroid; the duct drains tail -> head, so 'upstream' is
              the tail side): duct_up_mm / duct_down_mm = max duct (21) diameter (2 x EDT) in gland voxels 5-40 mm beyond the
              lesion on the tail / head side (projection on the axis); duct_up_minus_down_mm; duct_touch = a duct voxel
              face-adjacent to the lesion
  atrophy     thick_up_mm / thick_down_mm = 2 x p90 of the gland EDT (gland = 17-21 + 28) over gland voxels 5-40 mm beyond
              the lesion on the tail / head side; thick_ratio = up / down (< 1: thinner upstream)
  contact     vessel_touch = a CA / SMA / vein (5, 26, 27) voxel within the 1-voxel dilation of the lesion
Comparison: per iso lesion, the k = 5 null pseudo-lesions of the same phase nearest in log volume; lesion - median(matched
null) per sign; median over lesions with bootstrap 95 % CI (2000); 'shown' = CI excludes 0; shares for the binary signs.
usage: python -m fieldca.calib.iso_signs train OUT.json [NPROC] [LIMIT (smoke: first LIMIT lesion and null cases)]
       python -m fieldca.calib.iso_signs syn OUT.json RUN [RUN ...]     (synthetic iso lesions of rendered runs)"""
import json, sys, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from fieldca import site as _site

PANC, DUCT, TUM, VES = (17, 18, 19, 20), 21, 28, (5, 26, 27)
KNN = 5
SIGNS = ('sd_core_over_par', 'acf_fwhm_mm', 'grain_ratio', 'sd_ratio', 'edge_grad', 'bulge', 'duct_up_mm', 'duct_down_mm',
         'duct_up_minus_down_mm', 'thick_up_mm', 'thick_down_mm', 'thick_ratio')
BINARY = ('duct_touch', 'vessel_touch')


def sign_ops(ct, lab, sp, m_full, arrays=None, Dcore=None):
    from scipy import ndimage as ndi
    from fieldca.calib import lesion_signs as LS
    from fieldca.calib import interior as IN
    sl, C, L, G, lap, grad, D, case = arrays or LS.case_arrays(ct, lab, sp)
    m = m_full[sl]
    r = {k: v for k, v in LS.lesion_ops(C, L, m, sp, D, G | m, lap, grad).items()
         if k in ('grain_ratio', 'sd_ratio', 'edge_grad', 'bulge', 'delta', 'HU_med')}
    lab28 = lab if bool((lab[m_full] == TUM).all()) else np.where(m_full, TUM, lab).astype(lab.dtype)   # null: the pseudo-lesion
    it = IN.measure_lesion(ct, lab28, m_full, sp, Dcore)          # is excluded from the parenchyma reference like a real label
    r.update(sd_core_over_par=it.get('sd_core_over_par'), acf_fwhm_mm=it.get('acf_fwhm_mm'), sd_intr=it.get('sd_intr'), interior_status=it.get('status'))
    r['ml'] = float(m.sum() * np.prod(sp) / 1000)
    gl = G | m
    head, tail = L == 19, L == 20
    sp_ = np.asarray(sp)
    if head.sum() >= 20 and tail.sum() >= 20:
        ax = np.argwhere(tail).mean(0) * sp_ - np.argwhere(head).mean(0) * sp_
        ax = ax / max(np.linalg.norm(ax), 1e-6)
        P = np.argwhere(gl) * sp_ @ ax
        Pm = np.argwhere(m) * sp_ @ ax
        t_hi, t_lo = float(Pm.max()), float(Pm.min())
        gidx = np.argwhere(gl)
        up = gidx[(P > t_hi + 5) & (P <= t_hi + 40)]
        dn = gidx[(P < t_lo - 5) & (P >= t_lo - 40)]
        Dg = ndi.distance_transform_edt(gl, sampling=sp)
        duct = L == DUCT
        Dd = ndi.distance_transform_edt(duct, sampling=sp) if duct.any() else np.zeros(L.shape)
        f = lambda idx, A, fn: (fn(A[tuple(idx.T)]) if len(idx) >= 20 else None)
        r['thick_up_mm'] = f(up, Dg, lambda v: 2.0 * float(np.percentile(v, 90)))
        r['thick_down_mm'] = f(dn, Dg, lambda v: 2.0 * float(np.percentile(v, 90)))
        r['duct_up_mm'] = f(up, Dd, lambda v: 2.0 * float(v.max()))
        r['duct_down_mm'] = f(dn, Dd, lambda v: 2.0 * float(v.max()))
        r['thick_ratio'] = (r['thick_up_mm'] / r['thick_down_mm']) if (r['thick_up_mm'] and r['thick_down_mm']) else None
        r['duct_up_minus_down_mm'] = (r['duct_up_mm'] - r['duct_down_mm']) if (r['duct_up_mm'] is not None and r['duct_down_mm'] is not None) else None
    dil = ndi.binary_dilation(m, np.ones((3, 3, 3)))
    r['duct_touch'] = bool((ndi.binary_dilation(m) & ~m & (L == DUCT)).any())
    r['vessel_touch'] = bool((dil & np.isin(L, VES)).any())
    return r


def _lesion_case(item):
    from scipy import ndimage as ndi
    from fieldca.calib import lesion_signs as LS
    cid, ctp, lbp, comps, Dcore = item
    try:
        ct, lab, sp = LS.load(ctp, lbp)
        arr = LS.case_arrays(ct, lab, sp)
        cc, _ = ndi.label(lab == TUM, np.ones((3, 3, 3)))
        return cid, {c: sign_ops(ct, lab, sp, cc == c, arr, Dcore) for c in comps}
    except Exception as e:
        return cid, dict(error=repr(e))


def _null_case(item):
    """Regenerates the lesion_signs null balls (same code path, same rng) and measures the keep-listed pseudo indices."""
    from scipy import ndimage as ndi
    from fieldca.calib import lesion_signs as LS
    cid, ctp, lbp, vol_q, k, keep, Dcore = item
    try:
        ct, lab, sp = LS.load(ctp, lbp)
        arr = LS.case_arrays(ct, lab, sp)
        sl, C, L = arr[0], arr[1], arr[2]
        rng = np.random.default_rng(zlib.crc32(cid.encode()))
        pan = np.isin(L, PANC)
        dp = ndi.distance_transform_edt(pan, sampling=sp)
        out = {}
        for j in range(k):
            ml = float(np.interp(rng.uniform(5, 95), np.linspace(0, 100, len(vol_q)), vol_q))
            rad = (3 * ml * 1000 / (4 * np.pi)) ** (1 / 3)
            cand = np.argwhere(pan & (dp >= min(rad, 2.0)))
            if not len(cand): break
            c = cand[rng.integers(len(cand))] * np.asarray(sp)
            g = np.ogrid[tuple(slice(0, s) for s in L.shape)]
            m = (sum(((gi * s) - ci) ** 2 for gi, s, ci in zip(g, sp, c)) <= rad ** 2) & pan
            if m.sum() < 3 or j not in keep: continue
            mf = np.zeros(lab.shape, bool); mf[sl] = m
            out[j] = sign_ops(ct, lab, sp, mf, arr, Dcore)
        return cid, out
    except Exception as e:
        return cid, dict(error=repr(e))


def boot_med(x, n=2000, seed=0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 5: return dict(n=int(len(x)), median=None, ci95=None)
    b = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), 1)
    return dict(n=int(len(x)), median=float(np.median(x)), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def boot_share(x, n=2000, seed=0):
    x = np.asarray([v for v in x if v is not None], float)
    if not len(x): return dict(n=0, share=None, ci95=None)
    b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return dict(n=int(len(x)), share=float(x.mean()), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def compare(L_rows, N_rows):
    """Paired same-size: lesion minus the median of its KNN nearest-volume null of the same phase."""
    res = {}
    for ph in sorted({r['phase'] for r in L_rows}) + ['all']:
        A = [r for r in L_rows if ph == 'all' or r['phase'] == ph]
        d = dict(n_lesion=len(A))
        for k in SIGNS + BINARY:
            diffs, lv, nv = [], [], []
            for r in A:
                x = r['v'].get(k)
                if x is None: continue
                N = [n for n in N_rows if n['phase'] == r['phase'] and n['v'].get(k) is not None]
                if len(N) < KNN: continue
                N.sort(key=lambda n: abs(np.log(max(n['ml'], 1e-3) / max(r['ml'], 1e-3))))
                y = [float(n['v'][k]) for n in N[:KNN]]
                diffs.append(float(x) - float(np.median(y))); lv.append(float(x)); nv += y
            e = boot_med(diffs)
            d[k] = dict(diff=e, lesion=boot_med(lv) if k in SIGNS else boot_share(lv), null=boot_med(nv) if k in SIGNS else boot_share(nv),
                        shown=None if e['ci95'] is None else bool(e['ci95'][0] > 0 or e['ci95'][1] < 0))
        res[ph] = d
    return res


def train(out, nproc=16, limit=0):
    from fieldca.calib.attenuation import train_rows
    from fieldca.calib.lesion_signs import items
    from fieldca.calib.lesion_targets import core_depth
    T = train_rows(); Dcore = core_depth(_site.inp('psf_train'))['depth_mm']
    iso = [r for r in T['rows'] if r.get('cls') == 'iso']
    MAN = {r['case_id']: r for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    byc = {}
    for r in iso:
        if r['case'] in MAN: byc.setdefault(r['case'], []).append(r['comp'])
    keep = {}
    for n in T['null']:
        keep.setdefault(n['case'], set()).add(int(n['pseudo']))
    nit = [(c, ctp, lbp, vq, k, keep[c], Dcore) for (c, ctp, lbp, vq, k) in items('null', 3) if c in keep]
    if limit:                                                       # smoke run of the code path only (not a result)
        byc = dict(sorted(byc.items())[:limit]); nit = nit[:limit]
    with Pool(nproc) as p:
        LV = dict(p.map(_lesion_case, [(c, MAN[c]['ct'], MAN[c]['label'], comps, Dcore) for c, comps in sorted(byc.items())], chunksize=1))
        NV = dict(p.map(_null_case, nit, chunksize=1))
    L_rows = [dict(case=r['case'], comp=r['comp'], phase=r['phase'], ml=r['ml'], delta_calib=r.get('delta'), v=LV[r['case']][r['comp']])
              for r in iso if r['case'] in LV and 'error' not in LV[r['case']] and r['comp'] in LV[r['case']]]
    N_rows = [dict(case=n['case'], pseudo=n['pseudo'], phase=n['phase'], ml=n['ml'], v=NV[n['case']][int(n['pseudo'])])
              for n in T['null'] if n['case'] in NV and 'error' not in NV[n['case']] and int(n['pseudo']) in NV[n['case']]]
    mism = [(r['case'], r['comp']) for r in L_rows if r['delta_calib'] is not None and r['v'].get('delta') is not None
            and abs(r['delta_calib'] - r['v']['delta']) > 1.0]           # component-numbering / operator check vs lesion_calib
    res = dict(n_iso=len(iso), delta_mismatch_vs_calib=mism, n_iso_measured=len(L_rows), n_null=len(T['null']), n_null_measured=len(N_rows), knn=KNN,
               core_depth_mm=Dcore, compare=compare(L_rows, N_rows), lesions=L_rows, null=N_rows,
               errors=dict(lesion=[c for c, v in LV.items() if 'error' in v], null=[c for c, v in NV.items() if 'error' in v]))
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    print(report(res))


def _syn_one(d):
    from scipy import ndimage as ndi
    from fieldca.calib import lesion_signs as LS
    from fieldca.calib.lesion_targets import core_depth
    d = Path(d)
    try:
        meta = json.loads((d / 'meta_v2.json').read_text()); s = meta['slot']
        ct, lab, sp = LS.load(d / 'ct_v2.nii.gz', d / 'label_v2.nii.gz')
        cc, _ = ndi.label(lab == TUM, np.ones((3, 3, 3)))
        m = cc == int(np.argmax(np.bincount(cc.ravel())[1:]) + 1)
        return dict(run=d.parent.parent.name, case=d.name, cls=s['att_class'], phase=s['phase'], ml=float(m.sum() * np.prod(sp) / 1000),
                    v=sign_ops(ct, lab, sp, m, None, core_depth(_site.inp('psf_train'))['depth_mm']))
    except Exception as e:
        return dict(run=d.parent.parent.name, case=d.name, error=repr(e))


def syn(out, *runs):
    ds = [d for r in runs for d in sorted((Path(r) / 'cases').glob('S*')) if (d / 'ct_v2.nii.gz').exists()]
    with Pool(min(16, max(len(ds), 1))) as p:
        rows = p.map(_syn_one, ds, chunksize=1)
    Path(out).write_text(json.dumps(dict(rows=rows), indent=1, default=float))
    for r in rows:
        if 'error' in r: print('ERROR', r['run'], r['case'], r['error']); continue
        v = r['v']
        print('%-22s %-26s %-5s %-12s ml %5.1f ' % (r['run'][:22], r['case'][:26], r['cls'], r['phase'], r['ml']) +
              ' '.join('%s %s' % (k, '-' if v.get(k) is None else (round(v[k], 2) if not isinstance(v[k], bool) else v[k])) for k in SIGNS + BINARY))


def report(res):
    L = ['ISO SIGNS TRAIN: iso %d (measured %d) vs null %d (measured %d), %d nearest-volume null per lesion, same phase; '
         'delta mismatch vs lesion_calib (> 1 HU) %d' % (res['n_iso'], res['n_iso_measured'], res['n_null'], res['n_null_measured'],
                                                      res['knn'], len(res.get('delta_mismatch_vs_calib', [])))]
    f = lambda s: '-' if s.get('median') is None else '%.3f [%.3f, %.3f] n%d' % (s['median'], s['ci95'][0], s['ci95'][1], s['n'])
    g = lambda s: '-' if s.get('share') is None else '%.2f [%.2f, %.2f] n%d' % (s['share'], s['ci95'][0], s['ci95'][1], s['n'])
    for ph, d in res['compare'].items():
        L.append('== %s (iso n %d)' % (ph, d['n_lesion']))
        for k in SIGNS:
            L.append('  %-22s diff %-30s shown %-5s | iso %-28s null %s' % (k, f(d[k]['diff']), d[k]['shown'], f(d[k]['lesion']), f(d[k]['null'])))
        for k in BINARY:
            L.append('  %-22s iso share %-24s null share %s' % (k, g(d[k]['lesion']), g(d[k]['null'])))
    return '\n'.join(L)


if __name__ == '__main__':
    if sys.argv[1] == 'train': train(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16, int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    else: syn(sys.argv[2], *sys.argv[3:])
