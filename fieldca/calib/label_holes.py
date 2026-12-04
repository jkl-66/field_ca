"""TRAIN descriptor for the no-holes rule (USER RULE 2026-12-03; the rule stands whatever these numbers are).
Same lesion rows as fieldca.calib.lesion_targets (LESION_TARGETS.json 'lesions', REAL TRAIN). Per lesion component (label 28,
26-connected) the operator of grow and QC, fieldca.gen.fov_duct.hole_stats(component, real label): 3D holes, per-axial-slice
2D holes, their protected-vessel (3, 5, 22, 26, 27) part and host-label make-up. Per case: number of 26-connected lesion
components (multifocal real cases are allowed in REAL data; reported only).
Shares per class with bootstrap 95 % CI (2000 resamples).
usage: python -m fieldca.calib.label_holes OUT.json [NPROC]"""
import json, sys
from multiprocessing import Pool
import numpy as np

from fieldca import site as _site
from fieldca.gen import fov_duct as FD


def measure(item):
    import nibabel as nib
    from scipy import ndimage as ndi
    case, lbp, comps = item
    try:
        lab = np.asarray(nib.load(lbp).dataobj).astype(np.int16)
        cc, n = ndi.label(lab == 28, np.ones((3, 3, 3)))
        out = dict(n_components_case=int(n), comps={})
        for comp in comps:
            t = cc == comp
            if not t.any():
                out['comps'][comp] = dict(error='empty component'); continue
            zz = np.argwhere(t); lo = np.maximum(zz.min(0) - 2, 0); hi = np.minimum(zz.max(0) + 3, t.shape)
            sl = tuple(slice(a, b) for a, b in zip(lo, hi))
            st = FD.hole_stats(t[sl], lab[sl])
            st['ok'] = bool(st['holes3d_vox'] == 0 and st['holes2d_nonprotected_vox'] == 0)
            out['comps'][comp] = st
        return case, out
    except Exception as e:
        return case, dict(error=repr(e))


def share(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if not len(x): return dict(n=0, k=0, share=None, ci95=None)
    b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return dict(n=int(len(x)), k=int(x.sum()), share=float(x.mean()), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def main(out, nproc=16):
    from fieldca.calib.attenuation import CLASSES
    lt = json.loads(_site.inp('lesion_targets').read_text())
    MAN = {r['case_id']: r for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    by_case = {}
    for r in lt['lesions']:
        if r['case'] in MAN: by_case.setdefault(r['case'], []).append(r['comp'])
    with Pool(nproc) as p:
        meas = dict(p.map(measure, [(c, MAN[c]['label'], comps) for c, comps in sorted(by_case.items())], chunksize=1))
    rows = []
    for r in lt['lesions']:
        m = meas.get(r['case'], {})
        v = (m.get('comps') or {}).get(r['comp']) if 'error' not in m else m
        rows.append(dict(case=r['case'], comp=r['comp'], cls=r['cls'], phase=r['phase'], ml=r['ml'], v=v,
                         n_components_case=m.get('n_components_case')))
    ok = [r for r in rows if r['v'] and 'error' not in r['v']]
    res = dict(n_lesions=len(rows), n_measured=len(ok), by_class={})
    for c in list(CLASSES) + ['all']:
        R = [r for r in ok if c == 'all' or r['cls'] == c]
        lab3, lab2 = {}, {}
        for r in R:
            for k, v in r['v']['holes3d_labels'].items(): lab3[k] = lab3.get(k, 0) + v
            for k, v in r['v']['holes2d_labels'].items(): lab2[k] = lab2.get(k, 0) + v
        res['by_class'][c] = dict(
            holes3d_any=share([r['v']['holes3d_vox'] > 0 for r in R]),
            holes3d_protected_any=share([r['v']['holes3d_protected_vox'] > 0 for r in R]),
            holes2d_nonprotected_any=share([r['v']['holes2d_nonprotected_vox'] > 0 for r in R]),
            violates_rule=share([not r['v']['ok'] for r in R]),
            holes3d_vox_median_if_any=float(np.median([r['v']['holes3d_vox'] for r in R if r['v']['holes3d_vox'] > 0])) if any(r['v']['holes3d_vox'] > 0 for r in R) else None,
            holes3d_labels_vox=lab3, holes2d_labels_vox=lab2)
    cases = {r['case']: r['n_components_case'] for r in ok}
    res['cases_multicomponent'] = share([v > 1 for v in cases.values() if v is not None])
    res['lesions'] = rows
    with open(out, 'w') as f: json.dump(res, f, indent=1, default=float)
    L = ['LABEL HOLES TRAIN (operator fieldca.gen.fov_duct.hole_stats): lesions %d measured %d' % (res['n_lesions'], res['n_measured'])]
    g = lambda s: '%d/%d = %.3f [%.3f, %.3f]' % (s['k'], s['n'], s['share'], s['ci95'][0], s['ci95'][1]) if s['n'] else '-'
    for c, d in res['by_class'].items():
        L.append('  %-5s 3D hole %s | 3D protected %s | 2D non-protected %s | violates rule %s | 3D hole labels %s' % (
            c, g(d['holes3d_any']), g(d['holes3d_protected_any']), g(d['holes2d_nonprotected_any']), g(d['violates_rule']), d['holes3d_labels_vox']))
    L.append('  cases with > 1 lesion component (26-conn): %s' % g(res['cases_multicomponent']))
    print('\n'.join(L))
    return res


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
