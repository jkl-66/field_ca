"""Stage B2 (2026-12-04): tests of the factorised texture model  out = N_host + (1 - u) S_host + u T  on PanTS TRAIN only.
Measurement only.

ONE operator for every region (`region_stats`): smooth trend = normalised-convolution Gaussian (sigma TREND_MM in-plane, and
through-plane when z <= 1.5 mm) of the HU inside the region; residual = HU - trend; sd = robust SD (1.4826 MAD) of the
residual; acf_raw = in-plane masked ACF FWHM of the residual (interior.acf_fwhm); acf_lp = the same after the 1 mm low-pass
of interior.lowpass applied by normalised convolution inside the region (the INTERIOR_TRAIN / iso_signs convention).
Regions, per TRAIN lesion with a blur-free core (INTERIOR_TRAIN 'ok') and per TRAIN null pseudo-lesion (healthy pancreas
ball, regenerated as iso_signs / lesion_signs, ml >= MIN_ML, N_NULL per phase, crc32 order):
  core    label voxels at depth >= D (5.59 mm, the forward-model blur depth)
  aorta   label 3, >= 3 mm inside, slices within 20 mm of the object's z range (scan noise reference 1)
  liver   the dataset's 'liver' label if present, >= 5 mm inside, same slices (scan noise reference 2)
  par     pancreas 17-20, >= 2 mm inside the gland, >= 10 mm from any lesion / the null ball, -50..250 HU
P-A ratio core_sd / aorta_sd (and / liver_sd), par_sd / aorta_sd. P-C acf of core, null core, par, aorta.
P-B (mode 'phases'): image delta of solid TRAIN lesions (attenuation.train_rows, hypo / iso / hyper) and the pancreas
ring HU of the same lesion (HU_med + delta); E_panc = ring HU - NC reference (TRAIN NC null pseudo-lesion ring median,
a POPULATION reference: PanTS has one phase per case here); d0 from NC lesions, rho = 1 - (delta - d0) / E_panc from
Venous lesions; Arterial prediction = d0 draw + (1 - rho draw) x E_panc(case) for every Arterial lesion; KS vs observed.
usage: python -m fieldca.calib.b2_texture measure OUT.json [NPROC]
       python -m fieldca.calib.b2_texture phases OUT.json"""
import json, sys, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from fieldca import site as _site

TREND_MM, MIN_ML, N_NULL, MIN_VOX = 3.0, 3.0, 30, 100
PHASES = ('Non-contrast', 'Arterial', 'Venous')


def _nc(X, R, sig):
    from scipy import ndimage as ndi
    num = ndi.gaussian_filter(np.where(R, X, 0.0), sig, mode='constant')
    den = ndi.gaussian_filter(R.astype(float), sig, mode='constant')
    return num / np.maximum(den, 1e-6)


def region_stats(C, R, sp):
    from fieldca.calib.interior import rsd, acf_fwhm
    if R.sum() < MIN_VOX: return None
    z = np.argwhere(R); m = np.ceil(8 / np.asarray(sp)).astype(int)
    lo = np.maximum(z.min(0) - m, 0); hi = np.minimum(z.max(0) + 1 + m, R.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    X, M = C[sl].astype(np.float64), R[sl]
    zs = lambda s: (s / sp[2]) if sp[2] <= 1.5 else 0.0
    res = X - _nc(X, M, [TREND_MM / sp[0], TREND_MM / sp[1], zs(TREND_MM)])
    lp = _nc(res, M, [1.0 / sp[0], 1.0 / sp[1], zs(1.0)])
    return dict(n=int(M.sum()), sd=rsd(res[M]), acf_raw=acf_fwhm(res, M, sp)[0], acf_lp=acf_fwhm(lp, M, sp)[0])


def _regions(ct, lab, obj, sp, D, liver_id):
    from scipy import ndimage as ndi
    out = {}
    z = np.argwhere(obj); m = np.ceil(14 / np.asarray(sp)).astype(int)
    lo = np.maximum(z.min(0) - m, 0); hi = np.minimum(z.max(0) + 1 + m, obj.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    core = np.zeros(obj.shape, bool); core[sl] = obj[sl] & (ndi.distance_transform_edt(obj[sl], sampling=sp) >= D)
    out['core'] = region_stats(ct, core, sp)
    zl = z[:, 2]; kz = int(np.ceil(20 / sp[2])); z0, z1 = max(int(zl.min()) - kz, 0), min(int(zl.max()) + kz + 1, obj.shape[2])
    for name, lid, depth in (('aorta', 3, 3.0), ('liver', liver_id, 5.0)):
        if lid is None: continue
        a = np.zeros(obj.shape, bool); a[:, :, z0:z1] = lab[:, :, z0:z1] == lid
        if a.sum() < MIN_VOX: continue
        az = np.argwhere(a); alo = np.maximum(az.min(0) - 2, 0); ahi = np.minimum(az.max(0) + 3, a.shape)
        asl = tuple(slice(x, y) for x, y in zip(alo, ahi))
        r = np.zeros(obj.shape, bool); r[asl] = a[asl] & (ndi.distance_transform_edt(a[asl], sampling=sp) >= depth)
        out[name] = region_stats(ct, r, sp)
    g = np.isin(lab, (17, 18, 19, 20)) & ~obj
    if g.any():
        gz = np.argwhere(g); gm = np.ceil(12 / np.asarray(sp)).astype(int)
        glo = np.maximum(gz.min(0) - gm, 0); ghi = np.minimum(gz.max(0) + 1 + gm, g.shape)
        gs = tuple(slice(a, b) for a, b in zip(glo, ghi))
        excl = (lab[gs] == 28) | obj[gs]
        par = np.zeros(obj.shape, bool)
        par[gs] = g[gs] & (ndi.distance_transform_edt(~excl, sampling=sp) >= 10) & (ndi.distance_transform_edt(g[gs], sampling=sp) >= 2) \
            & (ct[gs] > -50) & (ct[gs] < 250)
        out['par'] = region_stats(ct, par, sp)
    return out


def _lesion_case(item):
    from scipy import ndimage as ndi
    from fieldca.calib import lesion_signs as LS
    cid, ctp, lbp, comps, D, liver_id = item
    try:
        ct, lab, sp = LS.load(ctp, lbp)
        cc, _ = ndi.label(lab == 28, np.ones((3, 3, 3)))
        return cid, {c: _regions(ct, lab, cc == c, sp, D, liver_id) for c in comps}
    except Exception as e:
        return cid, dict(error=repr(e))


def _null_case(item):
    from scipy import ndimage as ndi
    from fieldca.calib import lesion_signs as LS
    cid, ctp, lbp, vol_q, k, want, D, liver_id = item
    try:
        ct, lab, sp = LS.load(ctp, lbp)
        arr = LS.case_arrays(ct, lab, sp); sl, L = arr[0], arr[2]
        rng = np.random.default_rng(zlib.crc32(cid.encode()))         # identical consumption to iso_signs._null_case
        pan = np.isin(L, LS.PANC); dp = ndi.distance_transform_edt(pan, sampling=sp)
        out = {}
        for j in range(k):
            ml = float(np.interp(rng.uniform(5, 95), np.linspace(0, 100, len(vol_q)), vol_q))
            rad = (3 * ml * 1000 / (4 * np.pi)) ** (1 / 3)
            cand = np.argwhere(pan & (dp >= min(rad, 2.0)))
            if not len(cand): break
            c = cand[rng.integers(len(cand))] * np.asarray(sp)
            g = np.ogrid[tuple(slice(0, s) for s in L.shape)]
            m = (sum(((gi * s) - ci) ** 2 for gi, s, ci in zip(g, sp, c)) <= rad ** 2) & pan
            if m.sum() < 3 or j not in want: continue
            mf = np.zeros(lab.shape, bool); mf[sl] = m
            out[j] = _regions(ct, lab, mf, sp, D, liver_id)
        return cid, out
    except Exception as e:
        return cid, dict(error=repr(e))


def boot(x, n=2000, seed=0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 3: return dict(n=int(len(x)), median=float(np.median(x)) if len(x) else None)
    b = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), 1)
    return dict(n=int(len(x)), median=float(np.median(x)), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def _liver_id():
    try:
        d = json.loads((_site.inp('official_model') / 'dataset.json').read_text())['labels']
        v = d.get('liver'); return int(v) if isinstance(v, int) else None
    except Exception:
        return None


def measure(out, nproc=16):
    from fieldca.calib.attenuation import train_rows
    from fieldca.calib.lesion_signs import items
    from fieldca.calib.lesion_targets import core_depth
    D = core_depth(_site.inp('psf_train'))['depth_mm']; lid = _liver_id()
    T = train_rows()
    INT = [l for l in json.loads(_site.inp('interior_train').read_text())['lesions'] if l.get('status') == 'ok']
    ph = {(r['case'], r['comp']): (r['cls'], r['phase']) for r in T['rows']}
    MAN = {r['case_id']: r for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    byc = {}
    for l in INT:
        if (l['case'], l['comp']) in ph and l['case'] in MAN: byc.setdefault(l['case'], []).append(l['comp'])
    sel = {}
    for p in PHASES:
        nl = sorted((n for n in T['null'] if n['phase'] == p and (n.get('ml') or 0) >= MIN_ML),
                    key=lambda n: zlib.crc32(('%s|%s' % (n['case'], n['pseudo'])).encode()))[:N_NULL]
        for n in nl: sel.setdefault(n['case'], {})[int(n['pseudo'])] = p
    nit = [(c, ctp, lbp, vq, k, sel[c], D, lid) for (c, ctp, lbp, vq, k) in items('null', 3) if c in sel]
    with Pool(nproc) as pool:
        LV = dict(pool.map(_lesion_case, [(c, MAN[c]['ct'], MAN[c]['label'], cs, D, lid) for c, cs in sorted(byc.items())], chunksize=1))
        NV = dict(pool.map(_null_case, nit, chunksize=1))
    rows = []
    for c, d in LV.items():
        if 'error' in d: continue
        for comp, v in d.items():
            cls, p = ph[(c, comp)]; rows.append(dict(kind='lesion', case=c, comp=comp, cls=cls, phase=p, v=v))
    for c, d in NV.items():
        if 'error' in d: continue
        for j, v in d.items():
            rows.append(dict(kind='null', case=c, comp=j, cls='null', phase=sel[c][j], v=v))
    g = lambda r, reg, k: (r['v'].get(reg) or {}).get(k)
    ratio = lambda r, a, b: (g(r, a, 'sd') / g(r, b, 'sd')) if (g(r, a, 'sd') and g(r, b, 'sd')) else None
    summ = {}
    for key in sorted({(r['cls'], r['phase']) for r in rows} | {('solid', p) for p in PHASES}):
        rr = [r for r in rows if r['phase'] == key[1] and (r['cls'] == key[0] or (key[0] == 'solid' and r['cls'] in ('hypo', 'iso', 'hyper')))]
        summ['%s|%s' % key] = dict(
            core_over_aorta=boot([ratio(r, 'core', 'aorta') for r in rr]), core_over_liver=boot([ratio(r, 'core', 'liver') for r in rr]),
            par_over_aorta=boot([ratio(r, 'par', 'aorta') for r in rr]), core_over_par=boot([ratio(r, 'core', 'par') for r in rr]),
            **{'acf_%s_%s' % (k, reg): boot([g(r, reg, 'acf_' + k) for r in rr]) for k in ('raw', 'lp') for reg in ('core', 'par', 'aorta', 'liver')})
    res = dict(method=__doc__.split('usage')[0], liver_label=lid, core_depth_mm=D, n_rows=len(rows), summary=summ, rows=rows,
               errors=dict(lesion=[c for c, v in LV.items() if 'error' in v], null=[c for c, v in NV.items() if 'error' in v]))
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    f = lambda s: '-' if s.get('median') is None else ('%.2f [%.2f, %.2f] n%d' % (s['median'], *s['ci95'], s['n']) if 'ci95' in s else '%.2f n%d' % (s['median'], s['n']))
    print('liver label', lid)
    for k, s in summ.items():
        print('%-20s core/aorta %s | core/liver %s | par/aorta %s | core/par %s' % (k, f(s['core_over_aorta']), f(s['core_over_liver']), f(s['par_over_aorta']), f(s['core_over_par'])))
        print('%-20s ACF lp: core %s par %s aorta %s liver %s | raw: core %s par %s aorta %s' % ('', f(s['acf_lp_core']), f(s['acf_lp_par']), f(s['acf_lp_aorta']),
              f(s['acf_lp_liver']), f(s['acf_raw_core']), f(s['acf_raw_par']), f(s['acf_raw_aorta'])))


def phases(out):
    from scipy.stats import ks_2samp
    from fieldca.calib.attenuation import train_rows
    T = train_rows()
    solid = [r for r in T['rows'] if r['cls'] in ('hypo', 'iso', 'hyper') and r.get('delta') is not None and r.get('HU_med') is not None
             and (r['case'], r['comp']) != ('PanTS_00003161', 2)]
    for r in solid: r['ring'] = r['HU_med'] + r['delta']
    ncnull = [n['HU_med'] + n['delta'] for n in T['null'] if n['phase'] == 'Non-contrast' and n.get('HU_med') is not None and n.get('delta') is not None]
    ref = float(np.median(ncnull)); ref_q = [float(np.percentile(ncnull, q)) for q in (5, 25, 75, 95)]
    nc = np.array([r['delta'] for r in solid if r['phase'] == 'Non-contrast'])
    d0 = float(np.median(nc))
    ven = [r for r in solid if r['phase'] == 'Venous']
    Ev = np.array([r['ring'] - ref for r in ven]); dv = np.array([r['delta'] for r in ven])
    okv = Ev > 10
    rho = 1 - (dv[okv] - d0) / Ev[okv]
    art = [r for r in solid if r['phase'] == 'Arterial']
    Ea = np.array([r['ring'] - ref for r in art]); da = np.array([r['delta'] for r in art])
    rng = np.random.default_rng(0)
    pred = np.concatenate([rng.choice(nc, len(Ea)) + (1 - rng.choice(rho, len(Ea))) * Ea for _ in range(50)])
    ks = ks_2samp(pred, da)
    qs = (5, 25, 50, 75, 95)
    mix = None
    try:
        from sklearn.mixture import GaussianMixture
        X = rho.reshape(-1, 1); bic = {k: float(GaussianMixture(k, random_state=0).fit(X).bic(X)) for k in (1, 2, 3)}
        g2 = GaussianMixture(2, random_state=0).fit(X)
        mix = dict(bic=bic, two=dict(means=g2.means_.ravel().tolist(), weights=g2.weights_.tolist(), sd=np.sqrt(g2.covariances_.ravel()).tolist()))
    except Exception as e:
        mix = dict(error=repr(e))
    res = dict(nc_ref_HU=ref, nc_ref_q5_q25_q75_q95=ref_q, n_nc_null=len(ncnull), d0=boot(nc), n_nc=len(nc),
               E_ven=boot(Ev), E_art=boot(Ea), rho_ven=boot(rho), rho_q=[float(np.percentile(rho, q)) for q in qs], n_rho=int(okv.sum()),
               n_ven_excluded_E_le_10=int((~okv).sum()), art_obs_q=[float(np.percentile(da, q)) for q in qs],
               art_pred_q=[float(np.percentile(pred, q)) for q in qs], n_art=len(da), ks=dict(stat=float(ks.statistic), p=float(ks.pvalue)),
               rho_mixture=mix)
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    if sys.argv[1] == 'measure': measure(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
    elif sys.argv[1] == 'phases': phases(sys.argv[2])
