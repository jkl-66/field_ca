"""P5 fit (stage B, 2026-12-04): lesion grain amplitude beta and correlation length ell of fieldca.gen.interior_field.p5_grain,
fitted on PanTS TRAIN ONLY. No synthetic (pilot) case enters the fit; the pilot is the check (mode 'place').

Hosts: the TRAIN null pseudo-lesions of fieldca.calib.attenuation.train_rows()['null'] (healthy TRAIN pancreas; ball masks
regenerated exactly as lesion_signs / iso_signs do, rng crc32(case)), ml >= MIN_ML so that the interior operator has a core
(depth >= D); per phase the first N_PER_PHASE by crc32('case|pseudo') (deterministic, not chosen by result).
Per null and grid point (beta, ell): the field interior is rendered INTO the null mask with the production compose_c7
(field density u of interior_field.density with the FIELD_CAL params, lambda = 1, P5 on, zero contrast: delta_target 0,
field_a 0, the scan's own PSF) and measured with iso_signs.sign_ops (the TRAIN operators): sd_core_over_par, sd_ratio,
acf_fwhm_mm, sd_intr, edge_grad. The unrendered null and the P5-off render (beta 1, ell 0 = the field arm's grain at
lambda 1) are measured as references.
Targets: the stage-A TRAIN cell class x phase x 'large' (core/par and ACF exist only there) for core/par, sd_ratio and ACF
(TRAIN median and bootstrap 95 % CI). Cells with core/par n < MIN_N use the class-pooled (phases pooled) large lesions and are
flagged 'pooled'. Score of a grid point for a cell = sum over the three descriptors of |median over the phase's nulls -
TRAIN median| / max(CI half-width, floor) (floors as field_cal: 0.02, 0.02, 0.2 mm); chosen = min.
Stated approximations: rendered at zero contrast (the grain is additive; the class contrast is not part of the texture
fit); cyst renders use u = 1 in production while the fit uses the KPP u of the null (u ~ 1 in the core).
usage: python -m fieldca.calib.p5_cal fit OUT.json [NPROC] [N_PER_PHASE]      (N_PER_PHASE < 12: smoke of the code path only)
       python -m fieldca.calib.p5_cal place OUT.json TRAIN_TARGETS.json ARM=SYN_SIGNS.json [...]   (iso_signs syn output)
       python -m fieldca.calib.p5_cal panel OUT.png CASES NAME=RUN [NAME=RUN ...]   (CASES comma list, e.g. S0006,S0012)"""
import json, sys, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from fieldca import site as _site

BETAS = (0.45, 0.6, 0.75, 0.9, 1.05, 1.2, 1.35, 1.5)          # smoke: chosen at 1.05 = old grid edge -> extended
ELLS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
DESC = (('sd_core_over_par', 'core_par', 0.02), ('sd_ratio', 'sd_ratio', 0.02), ('acf_fwhm_mm', 'acf', 0.2))
N_PER_PHASE, MIN_ML, MIN_N = 12, 3.0, 10
PHASES = ('Non-contrast', 'Arterial', 'Venous')
CLASSES = ('cyst', 'hypo', 'iso', 'hyper')
KEEP = ('sd_core_over_par', 'sd_ratio', 'acf_fwhm_mm', 'sd_intr', 'edge_grad', 'interior_status')


def _one(item):
    from scipy import ndimage as ndi
    import nibabel as nib
    from fieldca.calib import lesion_signs as LS
    from fieldca.calib.iso_signs import sign_ops
    from fieldca.gen import interior_field as IF
    from fieldca.gen.render_c7 import compose_c7, render_settings, host_psf
    from fieldca.place import params as P
    cid, ctp, lbp, vol_q, k, want, Dcore, fp, att = item
    out = {}
    try:
        ct, lab, sp = LS.load(ctp, lbp)
        arr = LS.case_arrays(ct, lab, sp)
        sl, L = arr[0], arr[2]
        rng = np.random.default_rng(zlib.crc32(cid.encode()))        # identical rng consumption to iso_signs._null_case
        pan = np.isin(L, LS.PANC)
        dp = ndi.distance_transform_edt(pan, sampling=sp)
        for j in range(k):
            ml = float(np.interp(rng.uniform(5, 95), np.linspace(0, 100, len(vol_q)), vol_q))
            rad = (3 * ml * 1000 / (4 * np.pi)) ** (1 / 3)
            cand = np.argwhere(pan & (dp >= min(rad, 2.0)))
            if not len(cand): break
            c = cand[rng.integers(len(cand))] * np.asarray(sp)
            g = np.ogrid[tuple(slice(0, s) for s in L.shape)]
            m = (sum(((gi * s) - ci) ** 2 for gi, s, ci in zip(g, sp, c)) <= rad ** 2) & pan
            if m.sum() < 3 or j not in want: continue
            ph = want[j]
            mf = np.zeros(lab.shape, bool); mf[sl] = m
            vessel = np.isin(lab, P.VASC_PROTECT) & ~mf
            u, _ = IF.density(mf, sp, 'iso', '%s|%d' % (cid, j), None, fp)
            st = render_settings('iso', att, ph)
            psf, _ = host_psf(ct.astype(np.float32), lab, sp, att, ph)
            native = np.full(ct.shape, np.nan)
            res = dict(phase=ph, ml=float(mf.sum() * np.prod(sp) / 1000))
            v = sign_ops(ct, lab, sp, mf, None, Dcore)
            res['host'] = {q: v.get(q) for q in KEEP}
            grid = {}
            for beta in BETAS:
                for ell in ELLS:
                    fin, _, _ = compose_c7(ct, lab, mf, vessel, sp, native, 0.0, st['edges'], np.zeros(ct.shape, bool),
                                           st['sd_ratio_target'], (1.0,), psf_sigma=psf, field_u=u, field_a=0.0,
                                           p5=dict(beta=beta, ell=ell))
                    v = sign_ops(np.rint(fin), lab, sp, mf, None, Dcore)
                    grid['%g|%g' % (beta, ell)] = {q: v.get(q) for q in KEEP}
            res['grid'] = grid
            out[j] = res
        return cid, out
    except Exception as e:
        import traceback
        return cid, dict(error=traceback.format_exc())


def _targets():
    """TRAIN large-lesion targets per class x phase (stage-A cell) and class pooled: median, CI half-width, n."""
    from fieldca.calib.attenuation import train_rows, size_bin
    from fieldca.calib.targets_table import stat
    T = train_rows()
    INT = {(l['case'], l['comp']): l for l in json.loads(_site.inp('interior_train').read_text())['lesions']}
    vals = {}
    for r in T['rows']:
        if r['cls'] not in CLASSES or size_bin(r['ml']) != 'large': continue
        it = INT.get((r['case'], r['comp'])) or {}; s = r.get('signs') or {}
        for key in ('%s|%s' % (r['cls'], r['phase']), '%s|pooled' % r['cls']):
            v = vals.setdefault(key, dict(core_par=[], sd_ratio=[], acf=[], sd_intr=[]))
            v['core_par'].append(it.get('sd_core_over_par')); v['acf'].append(it.get('acf_fwhm_mm'))
            v['sd_ratio'].append(s.get('sd_ratio')); v['sd_intr'].append(it.get('sd_intr'))
    return {k: {o: stat(x) for o, x in v.items()} for k, v in vals.items()}


def fit(out, nproc=16, nper=N_PER_PHASE):
    from fieldca.calib.attenuation import train_rows
    from fieldca.calib.lesion_signs import items
    from fieldca.calib.lesion_targets import core_depth
    from fieldca.gen import interior_field as IF
    T = train_rows(); Dcore = core_depth(_site.inp('psf_train'))['depth_mm']
    att = json.loads(_site.inp('attenuation_calib').read_text())
    fc = json.loads(_site.inp('field_cal').read_text()); fp = {k: fc['chosen_params'][k] for k in IF.DEFAULT}
    sel = {}
    for ph in PHASES:
        nl = sorted((n for n in T['null'] if n['phase'] == ph and (n.get('ml') or 0) >= MIN_ML),
                    key=lambda n: zlib.crc32(('%s|%s' % (n['case'], n['pseudo'])).encode()))[:nper]
        for n in nl: sel.setdefault(n['case'], {})[int(n['pseudo'])] = ph
    it = [(c, ctp, lbp, vq, k, sel[c], Dcore, fp, att) for (c, ctp, lbp, vq, k) in items('null', 3) if c in sel]
    with Pool(nproc) as p:
        R = dict(p.map(_one, it, chunksize=1))
    rows = [dict(case=c, pseudo=j, **v) for c, d in R.items() if 'error' not in d for j, v in d.items()]
    errors = {c: d['error'] for c, d in R.items() if 'error' in d}
    tg = _targets()
    med = lambda xs: float(np.median(xs)) if xs else None
    resp = {}
    for ph in PHASES:
        rr = [r for r in rows if r['phase'] == ph]
        resp[ph] = dict(n_null=len(rr),
                        host={q: med([r['host'][q] for r in rr if r['host'].get(q) is not None]) for q, _, _ in DESC + (('sd_intr', 0, 0), ('edge_grad', 0, 0))},
                        grid={gk: {q: med([r['grid'][gk][q] for r in rr if r['grid'][gk].get(q) is not None])
                                   for q, _, _ in DESC + (('sd_intr', 0, 0), ('edge_grad', 0, 0))} for gk in (rr[0]['grid'] if rr else {})})
    cells = {}
    for cls in CLASSES:
        for ph in PHASES:
            t = tg.get('%s|%s' % (cls, ph)); src = 'TRAIN %s|%s|large' % (cls, ph)
            if t is None or t['core_par'].get('n', 0) < MIN_N:
                t = tg.get('%s|pooled' % cls); src = 'POOLED TRAIN %s|large (cell n < %d, flagged)' % (cls, MIN_N)
            best = None
            for gk, m in resp[ph]['grid'].items():
                sc = 0.0
                for q, tq, fl in DESC:
                    if m.get(q) is None or t[tq].get('n', 0) == 0: continue
                    hw = (t[tq]['ci95'][1] - t[tq]['ci95'][0]) / 2 if 'ci95' in t[tq] else 0.0
                    sc += abs(m[q] - t[tq]['median']) / max(hw, fl)
                if best is None or sc < best[0]: best = (sc, gk, m)
            b, e = best[1].split('|')
            cells['%s|%s' % (cls, ph)] = dict(beta=float(b), ell=float(e), source=src, score=best[0], achieved=best[2],
                                              target={q: t[q] for q in ('core_par', 'sd_ratio', 'acf', 'sd_intr')},
                                              pooled=src.startswith('POOLED'))
    res = dict(method=__doc__.split('usage')[0], n_per_phase=nper, betas=BETAS, ells=ELLS, field_params=fp, core_depth_mm=Dcore,
               n_null_rows=len(rows), errors=errors, response=resp, cells=cells, targets=tg)
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    for ph in PHASES:
        h = resp[ph]['host']; f0 = resp[ph]['grid'].get('1.05|0')
        print('%s nulls %d host core/par %s sd_ratio %s acf %s' % (ph, resp[ph]['n_null'], _f(h['sd_core_over_par']), _f(h['sd_ratio']), _f(h['acf_fwhm_mm'])))
    for k, c in cells.items():
        a = c['achieved']; t = c['target']
        print('%-20s beta %.2f ell %.1f score %.2f | core/par %s (T %s) sd_ratio %s (T %s) acf %s (T %s) | %s' % (
            k, c['beta'], c['ell'], c['score'], _f(a['sd_core_over_par']), _f(t['core_par'].get('median')), _f(a['sd_ratio']),
            _f(t['sd_ratio'].get('median')), _f(a['acf_fwhm_mm']), _f(t['acf'].get('median')), c['source']))
    if errors: print('ERRORS', list(errors))


def _f(v):
    return '-' if v is None else '%.2f' % v


PLACE = (('sd_ratio', 'sd_ratio'), ('sd_core_over_par', 'core_par'), ('acf_fwhm_mm', 'acf'), ('sd_intr', 'sd_intr'), ('edge_grad', 'edge_grad'))


def place(out, targets_json, *arms):
    """Per arm and synthetic case: the stage-A TRAIN cell (class x phase x size) for sd_ratio, core/par, ACF, edge_grad
    (TRAIN_TARGETS.json) and sd_intr (interior_train, same cell); in_ci = inside the TRAIN bootstrap CI of the median,
    in_q = inside TRAIN q5-q95. Counts per arm over all (case, descriptor) pairs with a TRAIN cell of n >= 10 (report-only
    cells listed, not counted)."""
    from fieldca.calib.attenuation import size_bin, train_rows
    from fieldca.calib.targets_table import stat
    TT = json.loads(Path(targets_json).read_text())['cells']
    INT = {(l['case'], l['comp']): l for l in json.loads(_site.inp('interior_train').read_text())['lesions']}
    si = {}
    for r in train_rows()['rows']:
        it = INT.get((r['case'], r['comp']))
        if it: si.setdefault('%s|%s|%s' % (r['cls'], r['phase'], size_bin(r['ml'])), []).append(it.get('sd_intr'))
    SI = {k: stat(v) for k, v in si.items()}
    res = {}
    for a in arms:
        name, f = a.split('=', 1)
        rows = json.loads(Path(f).read_text())['rows']
        R = []; cnt = dict(in_ci=0, in_q=0, n=0)
        for r in rows:
            if 'error' in r: continue
            key = '%s|%s|%s' % (r['cls'], r['phase'], size_bin(r['ml']))
            cell = dict(TT.get(key) or {}); cell['sd_intr'] = SI.get(key, dict(n=0))
            row = dict(case=r['case'], cell=key)
            for q, tq in PLACE:
                v = r['v'].get(q); t = cell.get(tq) or dict(n=0)
                ok = v is not None and t.get('n', 0) > 0
                ci = bool(ok and 'ci95' in t and t['ci95'][0] <= v <= t['ci95'][1])
                qq = bool(ok and t['q5'] <= v <= t['q95'])
                row[q] = dict(v=v, T=t.get('median'), ci=t.get('ci95'), q=[t.get('q5'), t.get('q95')], n=t.get('n', 0),
                              in_ci=ci if ok else None, in_q=qq if ok else None, report_only=bool(t.get('n', 0) < MIN_N))
                if ok and t['n'] >= MIN_N:
                    cnt['n'] += 1; cnt['in_ci'] += ci; cnt['in_q'] += qq
            R.append(row)
        res[name] = dict(count=cnt, rows=R)
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    for name, d in res.items():
        c = d['count']; print('ARM %-10s in TRAIN CI %d / %d   in q5-q95 %d / %d' % (name, c['in_ci'], c['n'], c['in_q'], c['n']))
    for name, d in res.items():
        for r in d['rows']:
            print('%-10s %-26s %-22s ' % (name, r['case'][:26], r['cell']) + ' '.join(
                '%s %s%s' % (q.split('_')[0] if q != 'sd_core_over_par' else 'core/par', _f(r[q]['v']),
                             '' if r[q]['in_q'] is None else ('*' if r[q]['in_ci'] else ('+' if r[q]['in_q'] else '!')) + ('r' if r[q]['report_only'] else ''))
                for q, _ in PLACE))
    print('legend: * inside TRAIN CI, + inside q5-q95 only, ! outside q5-q95, r report-only cell (n < 10, not counted)')


def panel(out_png, cases, *arms):
    """One row per synthetic case: REAL TRAIN lesion of the same class x phase with the nearest volume (LESION_TARGETS,
    ml >= 0.5), then the same mask in the DiffTumor / field / field + P5 arms, then field + P5 with the label outline.
    Narrow window W150 centred on the pancreas ring (1-5 mm) HU of each image; radiological orientation (patient right on
    image left), anterior up; largest-area axial slice; 60 mm field of view around the lesion."""
    import nibabel as nib
    from scipy import ndimage as ndi
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    LT = json.loads(_site.inp('lesion_targets').read_text())['lesions']
    REAL = {r['case_id']: (r['ct'], r['label']) for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    S26 = np.ones((3, 3, 3))

    def load(ctp, lbp, comp):
        im = nib.as_closest_canonical(nib.load(str(ctp))); ct = np.asarray(im.dataobj).astype(np.float32)
        lab = np.asarray(nib.as_closest_canonical(nib.load(str(lbp))).dataobj).astype(np.int16)
        sp = tuple(float(x) for x in im.header.get_zooms()[:3])
        cc, _ = ndi.label(lab == 28, S26)
        m = (cc == comp) if comp else (cc == int(np.argmax(np.bincount(cc.ravel())[1:]) + 1))
        return ct, lab, m, sp

    def show(a, ct, lab, m, sp, title, cont=False):
        z = int(m.sum((0, 1)).argmax()); c = np.argwhere(m[:, :, z]).mean(0).astype(int); h = int(30 / sp[0])
        lo = np.maximum(c - h, 0); hi = c + h
        S = lambda x: np.fliplr(np.rot90(x[lo[0]:hi[0], lo[1]:hi[1], z]))
        d = ndi.distance_transform_edt(~m[:, :, z], sampling=sp[:2])
        ring = ct[:, :, z][(d > 1) & (d <= 5) & np.isin(lab[:, :, z], (17, 18, 19, 20))]
        lv = float(np.median(ring)) if ring.size > 20 else 40.0
        a.imshow(S(ct), cmap='gray', vmin=lv - 75, vmax=lv + 75, interpolation='nearest')
        if cont: a.contour(S(m.astype(float)), [0.5], colors='r', linewidths=0.6)
        a.set_title(title, fontsize=7); a.axis('off')

    cs = [c.strip() for c in cases.split(',') if c.strip()]
    if '=' not in arms[0]: arms = ['DiffTumor=' + arms[0], 'field=' + arms[1], 'field + P5=' + arms[2]] + list(arms[3:])
    names, runs = [a.split('=', 1)[0] for a in arms], [a.split('=', 1)[1] for a in arms]
    na = len(runs)
    fig, axs = plt.subplots(len(cs), na + 2, figsize=(3 * (na + 2), 3.2 * len(cs)), squeeze=False)
    for i, c in enumerate(cs):
        ds = [next((Path(r) / 'cases').glob(c + '*')) for r in runs]
        sl = json.loads((ds[0] / 'meta_v2.json').read_text())['slot']; cls, ph = sl['att_class'], sl['phase']
        ct0, lab0, m0, sp0 = load(ds[0] / 'ct_v2.nii.gz', ds[0] / 'label_v2.nii.gz', None)
        ml = m0.sum() * np.prod(sp0) / 1000
        cand = [l for l in LT if l['cls'] == cls and l['phase'] == ph and l['ml'] >= 0.5 and l['case'] in REAL]
        l = min(cand, key=lambda l: abs(np.log(l['ml'] / ml)))
        show(axs[i, 0], *load(*REAL[l['case']], l['comp']), 'REAL %s %s %s %.1f ml' % (l['case'], cls, ph, l['ml']))
        for j, (d, nm) in enumerate(zip(ds, names)):
            show(axs[i, j + 1], *load(d / 'ct_v2.nii.gz', d / 'label_v2.nii.gz', None), '%s %s %.1f ml' % (nm, c, ml))
        show(axs[i, na + 1], *load(ds[-1] / 'ct_v2.nii.gz', ds[-1] / 'label_v2.nii.gz', None), '%s, label' % names[-1], cont=True)
    fig.suptitle('W150 centred on the pancreas ring; radiological orientation', fontsize=9)
    fig.tight_layout(); fig.savefig(out_png, dpi=110); plt.close(fig)
    print('wrote', out_png)


if __name__ == '__main__':
    if sys.argv[1] == 'fit':
        fit(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16, int(sys.argv[4]) if len(sys.argv) > 4 else N_PER_PHASE)
    elif sys.argv[1] == 'place':
        place(sys.argv[2], sys.argv[3], *sys.argv[4:])
    elif sys.argv[1] == 'panel':
        panel(*sys.argv[2:])
