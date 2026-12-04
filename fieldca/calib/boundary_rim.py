"""Boundary profile of TRAIN iso lesions against a same-scan placebo: is there a faint contour (step) and an inner-edge rim?
Measurement only (lead request 2026-12-03; repo version of the lead's visqc rim.py with a working placebo and voxel layers).

Lesions: every TRAIN iso lesion of LESION_TARGETS (class / phase of fieldca.calib.attenuation) with ml >= 0.5; component
numbering 26-connected as in lesion_calib / lesion_signs.
Operator (one function for real lesion, placebo and synthetic lesion; crop = lesion bbox + 30 mm, + max extent for placebos):
  tissue    soft tissue -50..250 HU in pancreas 17-20, plus the lesion's own voxels (real / synthetic); for a placebo the
            inside counts only pancreas soft tissue (a shifted mask may cover fat, vessel or another label)
  din/dout  EDT inside / outside the mask (mm); innermost and outermost voxel layers have din / dout = one voxel spacing,
            so 0.5 mm bins around 0 are empty by construction (the reason the lead's |sd| <= 0.75 band had few lesions)
  ref       median of tissue outside at dout in [2, 5] mm (the outer pancreas ring)
  profile   median per 0.5 mm bin of signed distance (-din inside, +dout outside) in [-4, 4] mm, minus ref
  step      median(inside, din in [1.5, 3]) - median(outside, dout in [1.5, 3])          (< 0: interior darker)
  inner_rim median(innermost layer) - median(inside, din in [1.5, 3])                   (< 0: darker inner edge)
            innermost layer = mask voxels with an in-plane 4-neighbour outside the mask, on the mask's z-interior slices
            (first and last slice excluded: top / bottom faces are through-plane partial volume, not a rim)
  outer_rim median(outermost layer) - median(outside, dout in [1.5, 3])                 (in-plane 4-neighbour layer outside
            the z-interior mask voxels)
  img_delta median(pancreas ring dout in (1, 5] mm) - median(whole mask)   (lesion_signs class operator, for reference)
  inner_rim_blur_expected  the inner rim that blur of this lesion's own step gives with the TRAIN tumour|pancreas edge
            (psf_fit convention p(sd) = Phi((sd - x0) / sigma), sigma 1.77, x0 -1.47 mm), evaluated on the lesion's voxel
            sets: step x (F(layer) - F(inside band)) / (F(inside band) - F(outside band)). A darker interior (step < 0)
            makes the innermost layer BRIGHTER by blur; only inner_rim_excess = inner_rim - expected is a rim beyond blur.
            The placebo (no step) does not control for this; both comparisons are reported.
  inner_rim_pan (and _excess) the same on the innermost-layer voxels whose in-plane 4-neighbour outside is pancreas: the
            lesion / parenchyma interface only (a placebo's inside is pancreas only, so this is the like-for-like rim;
            layer voxels facing fat, duct or vessel carry their partial volume). inner_rim_nonpan: the remaining layer voxels
            (no pancreas 4-neighbour outside), reported to compare the fat / vessel side of synthetic and real lesions.
Placebo (same scan, same operator): the lesion mask translated along +-x, +-y, +-z, no wrap-around, two families:
  translate  by 10 / 15 / 20 mm (the lead's literal reading; a lesion wider than ~5 mm along that axis then lies within
             5 mm of itself, so acceptance is low: 0.03 in the smoke run)
  gap        by the lesion extent along that axis + 10 / 15 / 20 mm (a 10 / 15 / 20 mm gap between lesion and placebo)
36 candidates; accepted if the whole mask stays in the crop, >= 50 % of it lies in pancreas 17-20 and no voxel is within
5 mm of any lesion label (including the lesion itself). Ambiguity stated: '10/15/20 mm' read as both families; every
accepted candidate meets the same rules and enters the per-lesion placebo. Per lesion the placebo value is the median over its accepted candidates. Paired real - placebo,
per phase, median with bootstrap 95 % CI (2000); acceptance rate reported.
usage: python -m fieldca.calib.boundary_rim train OUT_DIR [NPROC] [LIMIT] [CLASSES comma list or all; default iso]
       python -m fieldca.calib.boundary_rim syn OUT.json RUN [RUN ...]        (iso lesions of rendered runs; no placebo)
       python -m fieldca.calib.boundary_rim panels OUT.png RUN [RUN ...]   (synthetic iso next to real iso)"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from fieldca import site as _site

PANC, TUM = (17, 18, 19, 20), 28
BINS = np.arange(-4.0, 4.01, 0.5)
SHIFTS_MM, MIN_GLAND, MIN_DIST_MM, MIN_VOX, MIN_ML = (10.0, 15.0, 20.0), 0.5, 5.0, 15, 0.5
STATS = ('step', 'inner_rim', 'outer_rim', 'img_delta', 'inner_rim_blur_expected', 'inner_rim_excess', 'inner_rim_pan',
         'inner_rim_pan_excess', 'inner_rim_nonpan')
S26 = np.ones((3, 3, 3), bool)
K4 = np.zeros((3, 3, 1), bool); K4[1, :, 0] = K4[:, 1, 0] = True


def _layers(M):
    """Innermost / outermost in-plane (4-neighbour) voxel layers on the z-interior slices of the mask (its first and last
    slice excluded: those are top / bottom faces, through-plane partial volume, not a rim)."""
    from scipy import ndimage as ndi
    zs = np.flatnonzero(M.any((0, 1)))
    Mz = np.zeros_like(M)
    if len(zs) >= 3: Mz[:, :, zs[1]:zs[-1]] = M[:, :, zs[1]:zs[-1]]
    inner = Mz & ~ndi.binary_erosion(M, K4)
    outer = ndi.binary_dilation(Mz, K4) & ~M
    return inner, outer


def profile_stats(C, L, M, sp, placebo=False, psf=None):
    from scipy import ndimage as ndi
    from scipy.special import ndtr
    soft = (C > -50) & (C < 250)
    pan = np.isin(L, PANC)
    ok_in = soft & ((pan & (L != TUM)) if placebo else (pan | M))
    ok_out = soft & pan & ~M & (L != TUM)
    din = ndi.distance_transform_edt(M, sampling=sp); dout = ndi.distance_transform_edt(~M, sampling=sp)
    med = lambda s: float(np.median(C[s])) if s.sum() >= MIN_VOX else None
    ref = med(ok_out & (dout >= 2.0) & (dout <= 5.0))
    prof = []
    for a in BINS[:-1]:
        b = a + 0.5
        s = (M & ok_in & (-din >= a) & (-din < b)) if b <= 0 else (~M & ok_out & (dout >= a) & (dout < b))
        v = med(s); prof.append(None if (v is None or ref is None) else v - ref)
    inn = med(M & ok_in & (din >= 1.5) & (din <= 3.0)); out = med(ok_out & (dout >= 1.5) & (dout <= 3.0))
    il, ol = _layers(M)
    li, lo = med(il & ok_in), med(ol & ok_out)
    ilp = il & ndi.binary_dilation(pan & ~M & (L != TUM), K4)        # innermost layer facing pancreas (not fat / vessel / duct)
    lip = med(ilp & ok_in)
    iln = il & ~ilp                                                    # innermost layer facing fat / duct / vessel / organ only
    lin = med(iln & ok_in)
    ring = med(ok_out & (dout > 1.0) & (dout <= 5.0)); whole = med(M & ok_in) if placebo else med(M)
    d = lambda a, b: None if (a is None or b is None) else a - b
    r = dict(prof=prof, ref=ref, step=d(inn, out), inner_rim=d(li, inn), outer_rim=d(lo, out), img_delta=d(ring, whole),
             n_inner=int((il & ok_in).sum()), n_outer=int((ol & ok_out).sum()),
             inner_rim_pan=d(lip, inn), n_inner_pan=int((ilp & ok_in).sum()),
             inner_rim_nonpan=d(lin, inn), n_inner_nonpan=int((iln & ok_in).sum()))
    if psf is not None and r['step'] is not None and r['inner_rim'] is not None:
        # inner rim that blur alone gives for this lesion's step: TRAIN edge p(sd) = Phi((sd - x0) / sigma) towards the
        # surround (psf_fit.edge convention, same EDT signed distance), evaluated on this lesion's own voxel sets
        sg, x0 = psf
        F = lambda sel, sdv: float(np.median(ndtr((sdv[sel] - x0) / sg)))
        sdi, sdo = -din, dout
        f_lay = F(il & ok_in, sdi); f_in = F(M & ok_in & (din >= 1.5) & (din <= 3.0), sdi); f_out = F(ok_out & (dout >= 1.5) & (dout <= 3.0), sdo)
        if abs(f_in - f_out) > 0.05:
            r['inner_rim_blur_expected'] = r['step'] * (f_lay - f_in) / (f_in - f_out)
            r['inner_rim_excess'] = r['inner_rim'] - r['inner_rim_blur_expected']
            if r['inner_rim_pan'] is not None:
                r['inner_rim_pan_excess'] = r['inner_rim_pan'] - r['step'] * (F(ilp & ok_in, sdi) - f_in) / (f_in - f_out)
    return r


def _shift(M, ax, k):
    out = np.zeros_like(M)
    src = [slice(None)] * 3; dst = [slice(None)] * 3
    if k > 0: src[ax], dst[ax] = slice(0, -k), slice(k, None)
    else: src[ax], dst[ax] = slice(-k, None), slice(0, k)
    out[tuple(dst)] = M[tuple(src)]
    return out


def _crop(m, sp, pad_mm=30.0):
    idx = np.argwhere(m); pad = np.ceil(pad_mm / np.asarray(sp)).astype(int)
    lo = np.maximum(idx.min(0) - pad, 0); hi = np.minimum(idx.max(0) + pad + 1, m.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def _one_train(item):
    from scipy import ndimage as ndi
    from fieldca.calib import lesion_signs as LS
    l, ctp, lbp, psf = item
    try:
        ct, lab, sp = LS.load(ctp, lbp)
        cc, n = ndi.label(lab == TUM, S26)
        if l['comp'] > n: return dict(case=l['case'], comp=l['comp'], err='comp > n')
        m = cc == l['comp']
        ext = (np.ptp(np.argwhere(m), 0) + 1) * np.asarray(sp)               # lesion extent per axis (mm)
        sl = _crop(m, sp, pad_mm=float(ext.max()) + max(SHIFTS_MM) + 10.0)
        C, L, M = ct[sl], lab[sl], m[sl]
        real = profile_stats(C, L, M, sp, psf=psf)
        near = ndi.distance_transform_edt(L != TUM, sampling=sp) < MIN_DIST_MM
        pl, tried = [], {'translate': 0, 'gap': 0}; acc = {'translate': 0, 'gap': 0}
        rej = {'outside_crop': 0, 'near_lesion': 0, 'gland_lt_50pct': 0}
        for fam in ('translate', 'gap'):
            for g in SHIFTS_MM:
                for ax in range(3):
                    for sg in (1, -1):
                        tried[fam] += 1
                        dmm = g if fam == 'translate' else float(ext[ax]) + g
                        k = int(round(dmm / sp[ax])) * sg
                        if k == 0 or abs(k) >= M.shape[ax]: rej['outside_crop'] += 1; continue
                        Ms = _shift(M, ax, k)
                        if Ms.sum() != M.sum(): rej['outside_crop'] += 1; continue
                        if (Ms & near).any(): rej['near_lesion'] += 1; continue
                        if np.isin(L[Ms], PANC).mean() < MIN_GLAND: rej['gland_lt_50pct'] += 1; continue
                        st = profile_stats(C, L, Ms, sp, placebo=True); st.update(family=fam, shift_mm=dmm, axis=ax, sign=sg)
                        pl.append(st); acc[fam] += 1
        P = None
        if pl:
            P = {k: (lambda v: float(np.median(v)) if v else None)([p[k] for p in pl if p.get(k) is not None]) for k in STATS}
            P['prof'] = [(lambda v: float(np.median(v)) if v else None)([p['prof'][i] for p in pl if p['prof'][i] is not None])
                         for i in range(len(BINS) - 1)]
            P['n'] = len(pl)
        return dict(case=l['case'], comp=l['comp'], cls=l['cls'], phase=l['phase'], ml=l['ml'], z_mm=sp[2], xy_mm=sp[0], real=real,
                    placebo=P, placebo_tried=sum(tried.values()), placebo_accepted=len(pl), placebo_tried_by_family=tried,
                    placebo_accepted_by_family=acc, placebo_rejected=rej)
    except Exception as e:
        return dict(case=l['case'], comp=l.get('comp'), err=repr(e))


def boot_med(x, n=2000, seed=0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 5: return dict(n=int(len(x)), median=None, ci95=None)
    b = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), 1)
    return dict(n=int(len(x)), median=float(np.median(x)), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def summarise(R):
    out = {}
    for ph in ('Non-contrast', 'Arterial', 'Venous', 'all'):
        g = [r for r in R if 'err' not in r and (ph == 'all' or r['phase'] == ph)]
        if not g: continue
        gp = [r for r in g if r['placebo']]
        d = dict(n=len(g), n_with_placebo=len(gp),
                 placebo_rejected={k: int(sum(r['placebo_rejected'][k] for r in g)) for k in ('outside_crop', 'near_lesion', 'gland_lt_50pct')},
                 placebo_acceptance=float(sum(r['placebo_accepted'] for r in g) / max(sum(r['placebo_tried'] for r in g), 1)),
                 placebo_acceptance_by_family={f: float(sum(r['placebo_accepted_by_family'][f] for r in g) /
                                                        max(sum(r['placebo_tried_by_family'][f] for r in g), 1)) for f in ('translate', 'gap')})
        for k in STATS:
            pd = [r['real'][k] - r['placebo'][k] for r in gp if r['real'].get(k) is not None and r['placebo'].get(k) is not None]
            e = boot_med(pd)
            d[k] = dict(real=boot_med([r['real'].get(k) for r in g]), placebo=boot_med([r['placebo'][k] for r in gp]), paired=e,
                        shown=None if e['ci95'] is None else bool(e['ci95'][0] > 0 or e['ci95'][1] < 0))
        nb = len(BINS) - 1
        med = lambda rows, key: [(lambda v: float(np.median(v)) if len(v) >= 5 else None)(
            [r[key]['prof'][i] for r in rows if r[key] and r[key]['prof'][i] is not None]) for i in range(nb)]
        d['profile_real'], d['profile_placebo'] = med(g, 'real'), med(gp, 'placebo')
        d['real_q5_q25_q50_q75_q95'] = {k: (lambda v: [float(x) for x in np.percentile(v, [5, 25, 50, 75, 95])] if len(v) >= 5 else None)(
            [r['real'][k] for r in g if r['real'].get(k) is not None]) for k in STATS}
        out[ph] = d
    return out


def _psf():
    from fieldca.calib.lesion_targets import core_depth
    c = core_depth(_site.inp('psf_train'))
    return (float(c['sigma']), float(c['x0']))


def train(out_dir, nproc=16, limit=0, classes='iso'):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    LT = json.loads(_site.inp('lesion_targets').read_text())['lesions']
    REAL = {r['case_id']: (r['ct'], r['label']) for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    cl = set(str(classes).split(','))
    les = [l for l in LT if (l['cls'] in cl or 'all' in cl) and l['ml'] >= MIN_ML and l['case'] in REAL]
    if limit: les = les[:limit]                                     # smoke run of the code path only (not a result)
    psf = _psf()
    with Pool(nproc) as p:
        R = p.map(_one_train, [(l, *REAL[l['case']], psf) for l in les], chunksize=1)
    iso = [r for r in R if r.get('cls', 'iso') == 'iso']
    res = dict(n_iso_ml_ge_0p5=len([l for l in les if l['cls'] == 'iso']), n_lesions=len(les), classes=sorted(cl),
               n_err=sum('err' in r for r in R), summary=summarise(iso) if iso else {}, rows=R,
               summary_by_class={c: summarise([r for r in R if r.get('cls') == c]) for c in sorted({r.get('cls') for r in R if 'err' not in r})},
               operator=__doc__.split('Placebo')[0].strip())
    (out / 'BOUNDARY_RIM_TRAIN.json').write_text(json.dumps(res, indent=1, default=float))
    txt = report(res); (out / 'BOUNDARY_RIM_TRAIN.txt').write_text(txt); print(txt)


def _syn_one(d):
    from scipy import ndimage as ndi
    from fieldca.calib import lesion_signs as LS
    d = Path(d)
    try:
        s = json.loads((d / 'meta_v2.json').read_text())['slot']
        ct, lab, sp = LS.load(d / 'ct_v2.nii.gz', d / 'label_v2.nii.gz')
        cc, _ = ndi.label(lab == TUM, S26)
        m = cc == int(np.argmax(np.bincount(cc.ravel())[1:]) + 1)
        sl = _crop(m, sp)
        return dict(run=d.parent.parent.name, case=d.name, cls=s['att_class'], phase=s['phase'], ml=float(m.sum() * np.prod(sp) / 1000),
                    image_target=s.get('image_target'), real=profile_stats(ct[sl], lab[sl], m[sl], sp, psf=_psf()))
    except Exception as e:
        return dict(run=d.parent.parent.name, case=d.name, err=repr(e))


def syn(out, *runs):
    ds = [d for r in runs for d in sorted((Path(r) / 'cases').glob('S*')) if (d / 'ct_v2.nii.gz').exists()]
    with Pool(min(8, max(len(ds), 1))) as p:
        rows = p.map(_syn_one, ds, chunksize=1)
    Path(out).write_text(json.dumps(dict(rows=rows), indent=1, default=float))
    for r in rows:
        if 'err' in r: print('ERROR', r['run'], r['case'], r['err']); continue
        v = r['real']
        print('%-26s %-26s %-5s %-12s ml %5.2f image_target %s | ' % (r['run'][:26], r['case'][:26], r['cls'], r['phase'], r['ml'], r['image_target']) +
              ' '.join('%s %s' % (k, '-' if v.get(k) is None else '%.1f' % v[k]) for k in STATS) + ' | n_inner %d' % v['n_inner'])


def report(res):
    f = lambda s: '-' if s.get('median') is None else '%.1f [%.1f, %.1f] n%d' % (s['median'], s['ci95'][0], s['ci95'][1], s['n'])
    L = ['BOUNDARY PROFILE, TRAIN iso (ml >= %.1f): %d lesions, %d errors. HU, median [bootstrap 95%% CI]' % (MIN_ML, res['n_iso_ml_ge_0p5'], res['n_err']),
         'step = inside(1.5-3 mm) - outside(1.5-3 mm); inner_rim = innermost layer - inside(1.5-3 mm); outer_rim = outermost layer - outside(1.5-3 mm)',
         'img_delta = pancreas ring (1,5] mm - whole label (class operator; > 0 darker). Placebo: same mask shifted 10/15/20 mm in 6 directions']
    for ph, d in res['summary'].items():
        L.append('== %s  n %d, with placebo %d, placebo acceptance %.2f (translate %.2f, gap %.2f)' % (
            ph, d['n'], d['n_with_placebo'], d['placebo_acceptance'], d['placebo_acceptance_by_family']['translate'],
            d['placebo_acceptance_by_family']['gap']) + '; rejected %s' % d['placebo_rejected'])
        for k in STATS:
            L.append('  %-10s real %-24s placebo %-24s paired %-24s shown %s' % (k, f(d[k]['real']), f(d[k]['placebo']), f(d[k]['paired']), d[k]['shown']))
        for k in ('step', 'inner_rim', 'inner_rim_pan', 'inner_rim_nonpan', 'img_delta'):
            q = d['real_q5_q25_q50_q75_q95'][k]
            if q: L.append('  real %-14s q5 / q25 / q50 / q75 / q95  %s' % (k, ' / '.join('%.1f' % x for x in q)))
        g = lambda v: ' '.join('  nan' if x is None else '%5.1f' % x for x in v)
        L.append('  profile real    ' + g(d['profile_real']))
        L.append('  profile placebo ' + g(d['profile_placebo']))
    L.append('  bins (mm, lower edge) ' + ' '.join('%5.1f' % b for b in BINS[:-1]))
    return '\n'.join(L)


def panels(out_png, *runs):
    """Rows per phase: synthetic iso of RUNs, then 4 real TRAIN iso (q20/q40/q60/q80 of ml, the lead's selection). Columns:
    W400/L40, W400 + label, narrow W150 centred on the ring HU, narrow + label. Radiological orientation (patient right on
    image left), anterior up; largest-area axial slice."""
    import nibabel as nib
    from scipy import ndimage as ndi
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    LT = json.loads(_site.inp('lesion_targets').read_text())['lesions']
    REAL = {r['case_id']: (r['ct'], r['label']) for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    rows = []
    for ph in ('Non-contrast', 'Arterial', 'Venous'):
        for r in runs:
            for d in sorted((Path(r) / 'cases').glob('S*')):
                if not (d / 'ct_v2.nii.gz').exists(): continue
                s = json.loads((d / 'meta_v2.json').read_text())['slot']
                if s['att_class'] == 'iso' and s['phase'] == ph:
                    rows.append(('SYN %s/%s' % (Path(r).name, d.name), ph, d / 'ct_v2.nii.gz', d / 'label_v2.nii.gz', None))
        c = sorted([l for l in LT if l['cls'] == 'iso' and l['phase'] == ph and l['ml'] >= MIN_ML and l['case'] in REAL], key=lambda l: l['ml'])
        for q in (0.2, 0.4, 0.6, 0.8):
            if c:
                l = c[int(q * (len(c) - 1))]; rows.append(('REAL %s' % l['case'], ph, REAL[l['case']][0], REAL[l['case']][1], l['comp']))
    fig, axs = plt.subplots(len(rows), 4, figsize=(13, 3.3 * len(rows)), squeeze=False)
    for i, (name, ph, ctp, lbp, comp) in enumerate(rows):
        im = nib.as_closest_canonical(nib.load(str(ctp))); ct = np.asarray(im.dataobj).astype(np.float32)
        lab = np.asarray(nib.as_closest_canonical(nib.load(str(lbp))).dataobj).astype(np.int16)
        sp = tuple(float(x) for x in im.header.get_zooms()[:3])
        cc, n = ndi.label(lab == TUM, S26)
        m = (cc == comp) if comp else (cc == int(np.argmax(np.bincount(cc.ravel())[1:]) + 1))
        sl = _crop(m, sp); st = profile_stats(ct[sl], lab[sl], m[sl], sp, psf=_psf())
        z = int(m.sum((0, 1)).argmax()); idx = np.argwhere(m); pad = int(30 / sp[0])
        lo = np.maximum(idx.min(0) - pad, 0); hi = idx.max(0) + pad + 1
        S = lambda a: np.fliplr(np.rot90(a[lo[0]:hi[0], lo[1]:hi[1], z]))          # RAS canonical -> radiological
        ring = ct[sl][(~m[sl]) & np.isin(lab[sl], PANC) & (ndi.distance_transform_edt(~m[sl], sampling=sp) > 1) &
                      (ndi.distance_transform_edt(~m[sl], sampling=sp) <= 5)]
        rhu = float(np.median(ring)) if ring.size > 20 else 40.0
        for j, (win, cont, t) in enumerate([((400, 40), False, 'W400'), ((400, 40), True, 'W400 + label'),
                                             ((150, rhu), False, 'W150 at ring'), ((150, rhu), True, 'W150 + label')]):
            a = axs[i, j]
            a.imshow(S(ct), cmap='gray', vmin=win[1] - win[0] / 2, vmax=win[1] + win[0] / 2, interpolation='nearest')
            if cont: a.contour(S(m.astype(float)), [0.5], colors='r', linewidths=0.7)
            a.set_title(t if j else '%s %s %.2f ml\nimg_delta %s step %s inner_rim %s' % (
                name, ph, m.sum() * np.prod(sp) / 1000, *['-' if st[k] is None else '%.1f' % st[k] for k in ('img_delta', 'step', 'inner_rim')]),
                fontsize=7)
            a.axis('off')
    fig.tight_layout(); fig.savefig(out_png, dpi=100); plt.close(fig)
    print('wrote', out_png, len(rows), 'rows')


if __name__ == '__main__':
    m = sys.argv[1]
    if m == 'train': train(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16, int(sys.argv[4]) if len(sys.argv) > 4 else 0,
                           sys.argv[5] if len(sys.argv) > 5 else 'iso')
    elif m == 'syn': syn(sys.argv[2], *sys.argv[3:])
    else: panels(sys.argv[2], *sys.argv[3:])
