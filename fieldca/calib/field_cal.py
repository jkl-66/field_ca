"""Calibration of the field interior's free parameters (kappa, sig_r, ell of fieldca.gen.interior_field) on TRAIN interior
descriptors (fieldca.calib.interior, INTERIOR_TRAIN; inputs.interior_train).

Every non-cyst rendered case of the given staging runs is re-rendered with interior='field' (fieldca.gen.render_c7.render_case,
same code, same mask; into a COPY: OUT/grid/<params>/cases/<case>; the source runs are untouched) for every grid point, and the
interior descriptors are measured on the rendered image with the TRAIN operator (interior.measure_lesion):
  centre_minus_periphery (HU), sd_core / sd_par, acf_fwhm_mm (low-passed interior correlation length)
Target per case: the TRAIN class x phase cell (n >= 10) else the class pooled value (median and bootstrap 95 % CI).
Per case score = sum over the three descriptors of |synthetic - TRAIN median| / max(TRAIN CI half-width, floor), floors (CHOICE,
so that a degenerate CI does not dominate): 0.5 HU, 0.02, 0.2 mm. Grid score = median over cases; chosen = min. Cases whose core
does not qualify (< 20 voxels deeper than D) carry no interior descriptors and do not enter. The as-rendered DiffTumor arm of
the same cases is measured as the reference row.
usage: python -m fieldca.calib.field_cal OUT_DIR RUN_DIR [RUN_DIR ...] [--nproc N]"""
import json, shutil, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from fieldca import site as _site

KAPPAS, SIG_RS, ELLS = (0.5, 1.0, 2.0), (0.0, 0.5, 1.0), (2.0, 5.0)
DESC = (('centre_minus_periphery', 0.5), ('sd_core_over_par', 0.02), ('acf_fwhm_mm', 0.2))


def _measure(dd):
    from fieldca.calib.interior import _one_syn
    from fieldca.calib.lesion_targets import core_depth
    D = core_depth(_site.inp('psf_train'))['depth_mm']
    return _one_syn((str(dd), D))


def _one(item):
    src, case, dst, params = item
    from fieldca.gen.render_c7 import render_case
    try:
        dd = Path(dst) / 'cases' / case; dd.mkdir(parents=True, exist_ok=True)
        for f in ('meta_v2.json', 'label_v2.nii.gz', 'narrowed.npz'):
            if (Path(src) / case / f).exists(): shutil.copyfile(Path(src) / case / f, dd / f)
        att = json.loads(_site.inp('attenuation_calib').read_text())
        if params is None:
            shutil.copyfile(Path(src) / case / 'ct_v2.nii.gz', dd / 'ct_v2.nii.gz'); st = 'COPIED'
        else:
            it = json.loads(_site.inp('interior_train').read_text())
            _, st = render_case(dd, None, att, interior='field', field_params=params, interior_train=it)
        r = _measure(dd) if st in ('RENDERED', 'COPIED') else dict(case=case)
        if (dd / 'render_v2.json').exists():
            q = json.loads((dd / 'render_v2.json').read_text()).get('qc') or {}
            r.update(sd_ratio=q.get('sd_ratio'), lam=q.get('lambda_difftumor'), grain_ratio=q.get('grain_ratio'))
        r['status_render'] = st; r['src'] = Path(src).parent.name
        return r
    except Exception as e:
        return dict(case=case, error=repr(e))


def target(it, cls, ph, key):
    c = (it['cells'].get('%s|%s' % (cls, ph)) or {}).get(key)
    if c and c['n'] >= 10 and c['median'] is not None: return c, 'cell'
    return it['classes'][cls][key], 'class'


def case_score(r, it):
    if r.get('status') != 'ok': return None, {}
    s, parts = 0.0, {}
    for k, fl in DESC:
        if r.get(k) is None: return None, {}
        t, srcl = target(it, r['cls'], r['phase'], k)
        hw = max((t['ci95'][1] - t['ci95'][0]) / 2, fl)
        parts[k] = dict(syn=r[k], train=t['median'], z=(r[k] - t['median']) / hw, src=srcl)
        s += abs(parts[k]['z'])
    return s, parts


def main(out, runs, nproc=16):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    it = json.loads(_site.inp('interior_train').read_text())
    cases = []
    for run in runs:
        src = Path(run) / 'cases'
        for d in sorted(src.iterdir()):
            if not (d / 'ct_v2.nii.gz').exists(): continue
            if json.loads((d / 'meta_v2.json').read_text())['slot']['att_class'] == 'cyst': continue
            cases.append((str(src), d.name))
    grid = [('difftumor_as_rendered', None)] + [('k%.1f_s%.1f_l%.0f' % (k, s, l), dict(kappa=k, sig_r=s, ell=l))
                                                for k in KAPPAS for s in SIG_RS for l in ELLS]
    items = [(src, case, str(out / 'grid' / g), p) for g, p in grid for src, case in cases]
    with Pool(nproc) as pool:
        rows = pool.map(_one, items, chunksize=1)
    res = dict(cases=['%s/%s' % (Path(s).parent.name, c) for s, c in cases], grid={})
    for gi, (g, p) in enumerate(grid):
        R = rows[gi * len(cases):(gi + 1) * len(cases)]
        sc = [case_score(r, it) for r in R]
        S = [s for s, _ in sc if s is not None]
        per = {k: dict(syn_median=_med([pp[k]['syn'] for _, pp in sc if pp]), z_median=_med([pp[k]['z'] for _, pp in sc if pp]))
               for k, _ in DESC}
        res['grid'][g] = dict(params=p, n_scored=len(S), score_median=_med(S), per_descriptor=per,
                              sd_ratio_median=_med([r.get('sd_ratio') for r in R]), rows=R, case_scores=[s for s, _ in sc])
    ok = {g: v['score_median'] for g, v in res['grid'].items() if v['params'] and v['score_median'] is not None}
    res['chosen'] = min(ok, key=ok.get) if ok else None
    res['chosen_params'] = res['grid'][res['chosen']]['params'] if res['chosen'] else None
    (out / 'FIELD_CAL.json').write_text(json.dumps(res, indent=1, default=float))
    L = ['FIELD CAL: %d non-cyst cases %s' % (len(cases), res['cases'])]
    for g, v in res['grid'].items():
        pd_ = v['per_descriptor']
        L.append('  %-22s n %d score %s | cp %s (z %s) | sd_core/par %s (z %s) | fwhm %s (z %s) | sd_ratio %s' % (
            g, v['n_scored'], _r(v['score_median']), *[x for k, _ in DESC for x in (_r(pd_[k]['syn_median']), _r(pd_[k]['z_median']))],
            _r(v['sd_ratio_median'])))
    L.append('  chosen %s -> %s' % (res['chosen'], res['chosen_params']))
    (out / 'FIELD_CAL.txt').write_text('\n'.join(L) + '\n'); print('\n'.join(L))


def _med(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def _r(v):
    return None if v is None else round(v, 2)


if __name__ == '__main__':
    a = sys.argv[1:]
    n = int(a[a.index('--nproc') + 1]) if '--nproc' in a else 16
    if '--nproc' in a: k = a.index('--nproc'); a = a[:k] + a[k + 2:]
    main(a[0], a[1:], n)
