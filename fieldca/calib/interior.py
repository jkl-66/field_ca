"""Lesion interior descriptors (design item 'field-based internal density', step A, 2026-12-04): measured identically on REAL
TRAIN lesions and on rendered synthetic lesions, so the current DiffTumor-dev render is the baseline.

Lesion set (train mode): LESION_TARGETS.json 'lesions' with a qualifying core (>= MIN_CORE_VOX voxels at depth >= D, D = the
forward-model blur depth of fieldca.calib.lesion_targets: -x0 + 2.326 sigma of the TRAIN tumour|pancreas edge fit, 5.59 mm).
Per lesion (26-connected component of label 28):
  depth            din = Euclidean distance to the label surface (mm); r_max = max din (max inscribed radius)
  A.1 radial       5 bins of normalised depth din / r_max ([0, .2), ... [.8, 1]); only voxels with din >= D (outside the edge
                   model's blur zone); a bin needs >= 10 voxels; value = median HU of the bin - median HU of the core
                   (core = din >= D). centre_minus_periphery = deepest non-empty bin - shallowest non-empty bin (HU; > 0: centre
                   brighter). Needs >= 2 non-empty bins.
  A.2 heterogeneity robust SD (1.4826 MAD) of the core HU after removing the radial trend (each voxel minus its bin median),
                   sd_core; noise SD of the same scan = robust SD of normal parenchyma (labels 17-20, >= 10 mm from any lesion,
                   >= 2 mm inside the gland, -50..250 HU), sd_par; intrinsic heterogeneity sd_intr = sqrt(max(sd_core^2 -
                   sd_par^2, 0)) (noise added in quadrature). The parenchyma also carries its own texture (lobulation, fat
                   interdigitation), so a pure-noise reference is reported beside it: the aorta lumen (label 3, >= 3 mm inside,
                   slices within 20 mm of the lesion's z range), sd_aorta, sd_intr_aorta = sqrt(max(sd_core^2 - sd_aorta^2, 0)).
                   correlation length: the core is low-passed with the render's own low-pass (Gaussian 1 mm in-plane, 1 mm in z
                   when z <= 1.5 mm, fieldca.gen.render_c7.compose_c7 host_lp), radially detrended as above, and its in-plane
                   masked autocorrelation (per slice, pooled over slices) is averaged in 0.5 mm lag bins; FWHM = 2 x the lag
                   at which it first falls to 0.5 (mm). The same operator on the parenchyma and on the aorta lumen gives the
                   scan's own baselines (low-pass of white noise alone gives a non-zero FWHM: 3.3 mm for 1 mm Gaussian). Needs >= 100 core voxels (and >= 100 parenchyma
                   voxels).
Aggregation per class x phase with >= 10 measured lesions, and per class (phases pooled): median with bootstrap 95 % CI
(2000 resamples of lesions).
usage: python -m fieldca.calib.interior train OUT.json [NPROC]
       python -m fieldca.calib.interior syn RUN_DIR OUT.json [NPROC]       (cases/*/ct_v2.nii.gz + label_v2.nii.gz + meta_v2.json)"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from fieldca import site as _site

PANC = (17, 18, 19, 20)
NB = 5
MIN_CORE_VOX, MIN_ACF_VOX, MIN_BIN_VOX, MIN_N = 20, 100, 10, 10
LAG_BIN = 0.5


def rsd(x):
    x = np.asarray(x, float)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else None


def lowpass(C, sp):
    from scipy import ndimage as ndi
    return ndi.gaussian_filter(C, [1.0 / sp[0], 1.0 / sp[1], (1.0 / sp[2]) if sp[2] <= 1.5 else 0.0], mode='nearest')


def acf_fwhm(X, m, sp, max_lag_mm=12.0):
    """In-plane masked autocorrelation of X over mask m (pooled over slices, axis 2 = slice axis). Returns (fwhm_mm, curve)."""
    num = den = None; ss = 0.0; nn = 0
    mu = float(X[m].mean())
    for z in range(m.shape[2]):
        mz = m[:, :, z]
        if mz.sum() < 5: continue
        x = np.where(mz, X[:, :, z] - mu, 0.0); mf = mz.astype(float)
        s = (2 * mz.shape[0], 2 * mz.shape[1])
        Fx, Fm = np.fft.rfft2(x, s), np.fft.rfft2(mf, s)
        a = np.fft.irfft2(Fx * np.conj(Fx), s); b = np.fft.irfft2(Fm * np.conj(Fm), s)
        num = a if num is None else num + a; den = b if den is None else den + b
        ss += float((x ** 2).sum()); nn += int(mz.sum())
    if num is None or nn < MIN_ACF_VOX: return None, None
    var = ss / nn
    i = np.fft.fftfreq(num.shape[0], 1.0 / num.shape[0]); j = np.fft.fftfreq(num.shape[1], 1.0 / num.shape[1])
    lag = np.sqrt((i[:, None] * sp[0]) ** 2 + (j[None, :] * sp[1]) ** 2)
    ok = den > 20
    r = np.where(ok, num / np.maximum(den, 1) / max(var, 1e-9), np.nan)
    edges = np.arange(0, max_lag_mm + LAG_BIN, LAG_BIN)
    curve = []
    for a_, b_ in zip(edges[:-1], edges[1:]):
        s_ = ok & (lag >= a_) & (lag < b_)
        curve.append(float(np.nanmean(r[s_])) if s_.any() else None)
    curve[0] = 1.0                                     # lag 0 bin contains the zero lag
    xc = (edges[:-1] + edges[1:]) / 2; xc[0] = 0.0
    for k in range(1, len(curve)):
        if curve[k] is not None and curve[k] <= 0.5:
            k0 = k - 1
            while curve[k0] is None: k0 -= 1
            y0, y1 = curve[k0], curve[k]
            h = xc[k0] + (y0 - 0.5) / max(y0 - y1, 1e-9) * (xc[k] - xc[k0])
            return float(2 * h), curve
    return None, curve


def measure_lesion(C, L, t, sp, D):
    from scipy import ndimage as ndi
    zz = np.argwhere(t); mm = np.ceil(14 / np.asarray(sp)).astype(int)
    lo = np.maximum(zz.min(0) - mm, 0); hi = np.minimum(zz.max(0) + 1 + mm, t.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    M, Cc = t[sl], C[sl]
    din = ndi.distance_transform_edt(M, sampling=sp)
    rmax = float(din.max()); core = M & (din >= D)
    r = dict(n_vox=int(M.sum()), ml=float(M.sum() * np.prod(sp) / 1000), r_max_mm=rmax, n_core=int(core.sum()))
    if core.sum() < MIN_CORE_VOX:
        r['status'] = 'no_core'; return r
    u = din / max(rmax, 1e-6)
    bidx = np.minimum((u * NB).astype(int), NB - 1)
    cmed = float(np.median(Cc[core]))
    prof = []; bmed = np.zeros(NB)
    for b in range(NB):
        s = core & (bidx == b)
        bmed[b] = float(np.median(Cc[s])) if s.sum() else cmed
        prof.append(float(bmed[b] - cmed) if s.sum() >= MIN_BIN_VOX else None)
    ne = [k for k, v in enumerate(prof) if v is not None]
    r.update(core_HU=cmed, radial=prof, centre_minus_periphery=(prof[ne[-1]] - prof[ne[0]]) if len(ne) >= 2 else None,
             radial_bins_used=ne)
    det = Cc - bmed[bidx]
    r['sd_core'] = rsd(det[core]); r['sd_core_raw'] = rsd(Cc[core])
    lp = lowpass(Cc.astype(np.float64), sp) - bmed[bidx]
    r['acf_fwhm_mm'], r['acf_curve'] = acf_fwhm(lp, core, sp)
    # parenchyma of the same scan
    g = np.isin(L, PANC)
    if g.any():
        gz = np.argwhere(g); gm = np.ceil(12 / np.asarray(sp)).astype(int)
        glo = np.maximum(gz.min(0) - gm, 0); ghi = np.minimum(gz.max(0) + 1 + gm, g.shape)
        gs = tuple(slice(a, b) for a, b in zip(glo, ghi))
        G, LL, CG = g[gs], L[gs], C[gs]
        dl = ndi.distance_transform_edt(LL != 28, sampling=sp)
        dg = ndi.distance_transform_edt(G, sampling=sp)
        par = G & (dl >= 10) & (dg >= 2) & (CG > -50) & (CG < 250)
        r['n_par'] = int(par.sum())
        if par.sum() >= MIN_ACF_VOX:
            r['sd_par'] = rsd(CG[par])
            r['sd_intr'] = float(np.sqrt(max(r['sd_core'] ** 2 - r['sd_par'] ** 2, 0.0)))
            r['acf_fwhm_par_mm'], _ = acf_fwhm(lowpass(CG.astype(np.float64), sp), par, sp)
    a = L == 3
    zl = np.argwhere(t)[:, 2]; kz = int(np.ceil(20 / sp[2]))
    z0, z1 = max(int(zl.min()) - kz, 0), min(int(zl.max()) + kz + 1, L.shape[2])
    a[:, :, :z0] = False; a[:, :, z1:] = False
    if a.sum() >= MIN_ACF_VOX:
        az = np.argwhere(a); alo = np.maximum(az.min(0) - 2, 0); ahi = np.minimum(az.max(0) + 3, a.shape)
        asl = tuple(slice(x, y) for x, y in zip(alo, ahi))
        A_, CA_ = a[asl], C[asl]
        lum = A_ & (ndi.distance_transform_edt(A_, sampling=sp) >= 3.0)
        r['n_aorta'] = int(lum.sum())
        if lum.sum() >= MIN_ACF_VOX:
            r['sd_aorta'] = rsd(CA_[lum])
            r['sd_intr_aorta'] = float(np.sqrt(max(r['sd_core'] ** 2 - r['sd_aorta'] ** 2, 0.0)))
            r['acf_fwhm_aorta_mm'], _ = acf_fwhm(lowpass(CA_.astype(np.float64), sp), lum, sp)
    if r.get('sd_par'): r['sd_core_over_par'] = r['sd_core'] / max(r['sd_par'], 1e-6)
    r['status'] = 'ok'
    return r


def _one_train(item):
    import nibabel as nib
    from scipy import ndimage as ndi
    case, ctp, lbp, comps, D = item
    try:
        li = nib.load(lbp); lab = np.asarray(li.dataobj).astype(np.int16); sp = tuple(float(s) for s in li.header.get_zooms()[:3])
        ct = np.asarray(nib.load(ctp).dataobj).astype(np.float32)
        cc, _ = ndi.label(lab == 28, np.ones((3, 3, 3)))
        return case, {c: measure_lesion(ct, lab, cc == c, sp, D) for c in comps}
    except Exception as e:
        return case, dict(error=repr(e))


def _one_syn(item):
    import nibabel as nib
    from scipy import ndimage as ndi
    d, D = item
    d = Path(d)
    try:
        meta = json.loads((d / 'meta_v2.json').read_text())
        li = nib.load(str(d / 'label_v2.nii.gz')); lab = np.asarray(li.dataobj).astype(np.int16)
        sp = tuple(float(s) for s in li.header.get_zooms()[:3])
        ct = np.asarray(nib.load(str(d / 'ct_v2.nii.gz')).dataobj).astype(np.float32)
        cc, n = ndi.label(lab == 28, np.ones((3, 3, 3)))
        big = int(np.argmax(np.bincount(cc.ravel())[1:]) + 1)
        r = measure_lesion(ct, lab, cc == big, sp, D)
        r.update(case=d.name, cls=meta['slot']['att_class'], phase=meta['slot']['phase'], cat=meta['slot']['cat'])
        return r
    except Exception as e:
        return dict(case=d.name, error=repr(e))


def boot_median(x, n=2000, seed=0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x): return dict(n=0, median=None, ci95=None)
    b = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), 1)
    return dict(n=int(len(x)), median=float(np.median(x)), q25_q75=[float(v) for v in np.percentile(x, [25, 75])],
                ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


KEYS = ('centre_minus_periphery', 'sd_core', 'sd_core_raw', 'sd_par', 'sd_intr', 'sd_core_over_par', 'sd_aorta', 'sd_intr_aorta',
        'acf_fwhm_mm', 'acf_fwhm_par_mm', 'acf_fwhm_aorta_mm', 'core_HU', 'ml')


def summarise(R):
    out = {k: boot_median([r.get(k) for r in R]) for k in KEYS}
    out['radial'] = [boot_median([r['radial'][b] for r in R if r.get('radial')]) for b in range(NB)]
    out['acf_excess_mm'] = boot_median([r['acf_fwhm_mm'] - r['acf_fwhm_par_mm'] for r in R
                                        if r.get('acf_fwhm_mm') is not None and r.get('acf_fwhm_par_mm') is not None])
    out['n'] = len(R)
    return out


def aggregate(rows):
    from fieldca.calib.attenuation import CLASSES, PHASES
    ok = [r for r in rows if r.get('status') == 'ok']
    res = dict(n=len(rows), n_ok=len(ok), cells={}, classes={})
    for c in CLASSES:
        res['classes'][c] = summarise([r for r in ok if r['cls'] == c])
        for ph in PHASES:
            R = [r for r in ok if r['cls'] == c and r['phase'] == ph]
            if len(R) >= MIN_N: res['cells']['%s|%s' % (c, ph)] = summarise(R)
    return res


def main_train(out, nproc=16):
    from fieldca.calib.lesion_targets import core_depth
    lt = json.loads(_site.inp('lesion_targets').read_text())
    D = core_depth(_site.inp('psf_train'))['depth_mm']
    MAN = {r['case_id']: r for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    by_case = {}
    for r in lt['lesions']:
        if r['case'] in MAN and (r.get('m') or {}).get('core_HU') is not None: by_case.setdefault(r['case'], []).append(r['comp'])
    with Pool(nproc) as p:
        meas = dict(p.map(_one_train, [(c, MAN[c]['ct'], MAN[c]['label'], cs, D) for c, cs in sorted(by_case.items())], chunksize=1))
    rows = []
    for r in lt['lesions']:
        if r['case'] not in by_case or r['comp'] not in by_case[r['case']]: continue
        m = meas.get(r['case'], {}); v = m.get(r['comp']) if 'error' not in m else dict(status='error', error=m['error'])
        rows.append(dict(v, case=r['case'], comp=r['comp'], cls=r['cls'], phase=r['phase'], grade=r['grade']))
    res = aggregate(rows); res['core_depth_mm'] = D; res['lesions'] = rows
    Path(out).write_text(json.dumps(res, indent=1, default=float)); print(report(res))


def main_syn(run, out, nproc=8):
    from fieldca.calib.lesion_targets import core_depth
    D = core_depth(_site.inp('psf_train'))['depth_mm']
    ds = [d for d in sorted((Path(run) / 'cases').iterdir()) if (d / 'ct_v2.nii.gz').exists()]
    with Pool(nproc) as p:
        rows = p.map(_one_syn, [(str(d), D) for d in ds], chunksize=1)
    res = aggregate(rows); res['core_depth_mm'] = D; res['run'] = Path(run).name; res['lesions'] = rows
    Path(out).write_text(json.dumps(res, indent=1, default=float)); print(report(res))
    for r in rows:
        print('  %s %s %s %s ml %.2f cmp %s sd_core %s sd_par %s sd_intr %s fwhm %s / par %s' % (
            r.get('case'), r.get('cls'), r.get('phase'), r.get('status'), r.get('ml') or 0, _r(r.get('centre_minus_periphery')),
            _r(r.get('sd_core')), _r(r.get('sd_par')), _r(r.get('sd_intr')), _r(r.get('acf_fwhm_mm')), _r(r.get('acf_fwhm_par_mm'))))


def _r(v):
    return None if v is None else round(v, 1)


def report(res):
    def f(s):
        return '%s [%s, %s] n%d' % (_r(s['median']), *(['-', '-'] if s['ci95'] is None else [_r(x) for x in s['ci95']]), s['n'])
    L = ['INTERIOR: lesions %d ok %d' % (res['n'], res['n_ok'])]
    for grp in ('cells', 'classes'):
        for k, s in res[grp].items():
            L.append('  %-20s n %3d  centre-periph %s | sd_core %s sd_par %s sd_intr %s | fwhm %s par %s excess %s' % (
                k, s['n'], f(s['centre_minus_periphery']), f(s['sd_core']), f(s['sd_par']), f(s['sd_intr']),
                f(s['acf_fwhm_mm']), f(s['acf_fwhm_par_mm']), f(s['acf_excess_mm'])))
            L.append('  %-20s sd_core/par %s | sd_aorta %s sd_intr_aorta %s | fwhm_aorta %s' % (
                '', f(s['sd_core_over_par']), f(s['sd_aorta']), f(s['sd_intr_aorta']), f(s['acf_fwhm_aorta_mm'])))
            L.append('  %-20s radial bins periphery->centre (HU vs core median) %s' % ('', [_r(b['median']) for b in s['radial']]))
    return '\n'.join(L)


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        main_train(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
    else:
        main_syn(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 8)
