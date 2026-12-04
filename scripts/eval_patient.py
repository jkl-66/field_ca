"""Patient-level detection of one 28-class prediction directory on TEST (151 tumour) + NORMAL (750 tumour-free):
per case fieldca.metrics.ref_metrics.score_pred on prediction == 28 (same definitions as the OFF / BASEA / C6 comparison):
AUC (score = largest predicted lesion component volume), sensitivity (touch), specificity (no predicted lesion), FP per
normal, sensitivity at 90 / 95 % specificity (threshold = quantile of the normal scores), overall and per size stratum of
the case's total tumour volume (tiny < 0.5 ml, small 0.5-2 ml, large >= 2 ml); 1000-sample stratified bootstrap CIs.
--only-predicted: score only cases that have a prediction file (smoke tests).
usage: eval_patient.py PRED_DIR OUT.json [NPROC] [--only-predicted]"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import nibabel as nib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fieldca import site  # noqa: E402
from fieldca.metrics import ref_metrics as RM  # noqa: E402

PRED = None


def one(item):
    s, c = item
    from scipy import ndimage as ndi
    try:
        gi = nib.load(c['label']); g = np.asarray(gi.dataobj); sp = np.array(gi.header.get_zooms()[:3], float)
        gt = g == 28; lab, n = ndi.label(gt, np.ones((3, 3, 3), bool))
        pi = nib.load(str(PRED / (c['case_id'] + '.nii.gz')))
        grid = None
        if c.get('ct'):                         # CT grid is the reference (fieldca.io.grid rules; nothing dropped silently)
            from fieldca.io.grid import on_ct_grid
            p_arr, _, grid = on_ct_grid(pi, gi, nib.load(c['ct']))
            p = p_arr == 28
        else:
            assert pi.shape == g.shape and np.allclose(pi.affine, gi.affine, atol=1e-3), 'geometry'
            p = np.asarray(pi.dataobj) == 28
        vml = float(np.prod(sp)) / 1000
        les = [dict(ml=float((lab == k).sum() * vml), nvox=int((lab == k).sum())) for k in range(1, n + 1)]
        return dict(case_id=c['case_id'], set=s, total_ml=float(gt.sum() * vml), lesions=les, grid=grid,
                    models={'X': RM.score_pred(p, gt, lab, n, sp)})
    except Exception as e:
        return dict(case_id=c['case_id'], set=s, error=repr(e))


def at_spec(ts, tt, ns, spec):
    thr = np.quantile(ns, spec, method='higher')
    return float(np.mean((ts > thr) & tt)), float(np.mean(ns <= thr)), float(thr)


def allm(cs):
    tu = [c for c in cs if c['set'] == 'tumour']; no = [c for c in cs if c['set'] == 'normal']
    r = RM.metrics(cs, 'X')
    ts = np.array([c['models']['X']['score'] for c in tu]); tt = np.array([c['models']['X']['touch'] for c in tu])
    ns = np.array([c['models']['X']['score'] for c in no]); ml = np.array([c['total_ml'] for c in tu])
    strata = dict(tiny=ml < 0.5, small=(ml >= 0.5) & (ml < 2.0), large=ml >= 2.0)
    for s in (0.90, 0.95):
        r['sens@%d' % (s * 100)] = at_spec(ts, tt, ns, s)[0]
        for k, m in strata.items():
            r['%s@%d' % (k, s * 100)] = at_spec(ts[m], tt[m], ns, s)[0] if m.any() else float('nan')
    return {k: float(v) for k, v in r.items()}


if __name__ == '__main__':
    PRED, out = Path(sys.argv[1]), Path(sys.argv[2])
    args = [x for x in sys.argv[3:] if not x.startswith('--')]
    nproc = int(args[0]) if args else 8
    items = [('tumour', c) for c in json.loads(site.inp('test_set').read_text())['cases']] +             [('normal', c) for c in json.loads(site.inp('normal_set').read_text())['cases']]
    if '--only-predicted' in sys.argv:
        items = [(k, c) for k, c in items if (PRED / (c['case_id'] + '.nii.gz')).exists()]
    with Pool(nproc) as p:
        res = p.map(one, items, chunksize=2)
    C = [r for r in res if 'error' not in r]; err = [r for r in res if 'error' in r]
    pt = allm(C); rng = np.random.default_rng(0)
    tum = [c for c in C if c['set'] == 'tumour']; nor = [c for c in C if c['set'] == 'normal']
    bt = {k: [] for k in pt}
    for _ in range(1000):
        s = [tum[i] for i in rng.integers(0, len(tum), len(tum))] + [nor[i] for i in rng.integers(0, len(nor), len(nor))]
        r = allm(s)
        for k in pt: bt[k].append(r[k])
    summ = {k: [pt[k]] + [float(x) for x in np.nanpercentile(bt[k], [2.5, 97.5])] for k in pt}
    out.write_text(json.dumps(dict(pred_dir=str(PRED), n_tumour=len(tum), n_normal=len(nor), n_error=len(err), errors=err[:20],
                                   summary=summ, cases=C), default=float))
    print(json.dumps(summ, indent=1))
