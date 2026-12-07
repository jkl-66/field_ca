"""[ref_metrics_c6.py, 2026-11-29: copy of ref_metrics.py with C6 added to OURS; writes REFCMP_CAND_C6.json /
REFCMP_REPORT_C6.txt so the existing REFCMP files are untouched; extra pairs C6 - BASEA, C6 - C0, REF - C6]
REF (DREAM REF_E5C, hard masks only) vs our models on the full PanTS test part (151 tumour + 750 tumour-free), with
operating-point metrics that need no probabilities, so every model is scored the same way:
  default output: patient sensitivity (prediction touches GT), tiny (< 0.5 ml) sensitivity, specificity (no predicted
  tumour; also with a >= 0.05 ml minimum), FP components per patient (> 3 mm from every GT tumour voxel),
  lesion-level sensitivity by size (GT 26-connected lesion >= 10 voxels hit by any predicted voxel);
  mask-score AUC: score = volume of the largest predicted tumour component (README's detection score is the diameter of
  the same component, a monotone transform); patients without a prediction tie at 0.
REF tumour = labels 23/24/25 (PDAC, cyst, PNET; the README's scoring) and REF_PDAC = label 23 only. Ungated masks.
Ours: label 7 in EVAL_FINAL_<TAG>/seg (no TTA). GT: combined_labels == 28.
usage: ref_metrics.py collect  -> ftres/REFCMP_CAND.json ;  ref_metrics.py report -> ftres/REFCMP_REPORT.txt"""
import json, sys
from pathlib import Path
import numpy as np

from fieldca import site as _site
R8 = _site.opt('eval_root')     # optional legacy inputs (reference comparison only)
REFM = _site.opt('ref_masks')
OUTD = _site.work('ftres')
OURS = ('BASEA', 'C0', 'S7a', 'S7b', 'SOUP7', 'C6')
MODELS = ('REF', 'REF_PDAC') + OURS


def score_pred(pred, gt, lab, n, sp):
    from scipy import ndimage as ndi
    S26 = np.ones((3, 3, 3), bool)
    vml = float(np.prod(sp)) / 1000
    sl, sn = ndi.label(pred, S26)
    svol = (ndi.sum(np.ones_like(sl), sl, index=np.arange(1, sn + 1)) * vml).tolist() if sn else []
    far = []
    if sn:
        if gt.any():
            d = ndi.distance_transform_edt(~gt, sampling=sp)
            dmin = ndi.minimum(d, sl, index=np.arange(1, sn + 1))
            far = [bool(x > 3.0) for x in np.atleast_1d(dmin)]
        else:
            far = [True] * sn
    hits = []
    if n:
        hl = set(int(x) for x in np.unique(lab[pred]) if x > 0)
        hits = [k + 1 in hl for k in range(n)]
    return dict(any=bool(sn > 0), any005=bool(any(v >= 0.05 for v in svol)), touch=bool((pred & gt).any()),
                fp=int(sum(far)), fp005=int(sum(1 for v, f in zip(svol, far) if f and v >= 0.05)),
                score=float(max(svol)) if svol else 0.0, hits=hits)


def one(c):
    import nibabel as nib
    import SimpleITK as sitk
    from scipy import ndimage as ndi
    cid = c['case_id']
    try:
        out = dict(case_id=cid, set=c['set'], models={})
        # nib pair (REF)
        gi = nib.load(c['label']); g = np.asarray(gi.dataobj); sp = np.array(gi.header.get_zooms()[:3], float)
        gt = g == 28
        lab, n = ndi.label(gt, np.ones((3, 3, 3), bool))
        vml = float(np.prod(sp)) / 1000
        sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) if n else []
        out['total_ml'] = float(gt.sum() * vml)
        out['lesions'] = [dict(nvox=int(s), ml=float(s * vml)) for s in sizes]
        r = np.asarray(nib.load(str(REFM / (cid.replace('PanTS', 'BDMAP') + '.nii.gz'))).dataobj)
        assert r.shape == g.shape, ('ref shape', r.shape, g.shape)
        out['models']['REF'] = score_pred(np.isin(r, (23, 24, 25)), gt, lab, n, sp)
        out['models']['REF_PDAC'] = score_pred(r == 23, gt, lab, n, sp)
        # sitk pair (ours)
        gi2 = sitk.ReadImage(c['label']); g2 = sitk.GetArrayFromImage(gi2); sp2 = np.array(gi2.GetSpacing()[::-1], float)
        gt2 = g2 == 28
        lab2, n2 = ndi.label(gt2, np.ones((3, 3, 3), bool))
        for t in OURS:
            s = sitk.GetArrayFromImage(sitk.ReadImage(str(R8 / ('EVAL_FINAL_' + t) / 'seg' / (cid + '.nii.gz')))) == 7
            assert s.shape == g2.shape
            out['models'][t] = score_pred(s, gt2, lab2, n2, sp2)
        return out
    except Exception as e:
        import traceback
        return dict(case_id=cid, error=repr(e), tb=traceback.format_exc()[-400:])


def collect():
    from multiprocessing import Pool
    t = [dict(c, set='tumour') for c in json.loads(_site.inp('test_set').read_text())['cases']]
    nn = [dict(c, set='normal') for c in json.loads(_site.inp('normal_set').read_text())['cases']]
    with Pool(16) as p:
        res = p.map(one, t + nn, chunksize=2)
    err = [r for r in res if 'error' in r]
    (OUTD / 'REFCMP_CAND_C6.json').write_text(json.dumps(dict(cases=[r for r in res if 'error' not in r], errors=err)))
    print('COLLECT_DONE', len(res), 'errors', len(err), err[:2])


def auc(pos, neg):
    from scipy.stats import rankdata
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def metrics(cases, m):
    tum = [c for c in cases if c['set'] == 'tumour']; nor = [c for c in cases if c['set'] == 'normal']
    tiny = [c for c in tum if c['total_ml'] < 0.5]
    g = lambda c: c['models'][m]
    les = [(l['ml'], h) for c in tum for l, h in zip(c['lesions'], g(c)['hits']) if l['nvox'] >= 10]
    sz = lambda lo, hi: float(np.mean([h for v, h in les if lo <= v < hi])) if any(lo <= v < hi for v, h in les) else float('nan')
    return dict(auc=auc([g(c)['score'] for c in tum], [g(c)['score'] for c in nor]),
                auc_tiny=auc([g(c)['score'] for c in tiny], [g(c)['score'] for c in nor]),
                sens=np.mean([g(c)['touch'] for c in tum]), sens_tiny=np.mean([g(c)['touch'] for c in tiny]),
                spec=np.mean([not g(c)['any'] for c in nor]), spec005=np.mean([not g(c)['any005'] for c in nor]),
                fp_nor=np.mean([g(c)['fp'] for c in nor]), fp_all=np.mean([g(c)['fp'] for c in cases]),
                les_lt05=sz(0, 0.5), les_05_2=sz(0.5, 2), les_ge2=sz(2, 1e9))


def report():
    J = json.loads((OUTD / 'REFCMP_CAND_C6.json').read_text())
    cases = J['cases']
    tum = [c for c in cases if c['set'] == 'tumour']; nor = [c for c in cases if c['set'] == 'normal']
    rng = np.random.default_rng(0)
    keys = ('auc', 'auc_tiny', 'sens', 'sens_tiny', 'spec', 'spec005', 'fp_nor', 'les_lt05', 'les_05_2', 'les_ge2')
    pt = {m: metrics(cases, m) for m in MODELS}
    bt = {m: {k: [] for k in keys} for m in MODELS}
    for b in range(1000):
        s = [tum[i] for i in rng.integers(0, len(tum), len(tum))] + [nor[i] for i in rng.integers(0, len(nor), len(nor))]
        for m in MODELS:
            r = metrics(s, m)
            for k in keys:
                bt[m][k].append(r[k])
    L = []
    nt = sum(c['total_ml'] < 0.5 for c in tum)
    nl = [sum(1 for c in tum for l in c['lesions'] if l['nvox'] >= 10 and lo <= l['ml'] < hi) for lo, hi in ((0, .5), (.5, 2), (2, 1e9))]
    L.append('cases: tumour %d (tiny < 0.5 ml: %d), tumour-free %d, errors %d; GT lesions >= 10 vox by size <0.5 / 0.5-2 / >=2 ml: %s'
             % (len(tum), nt, len(nor), len(J['errors']), nl))
    L.append('default output (argmax / hard mask). AUC uses the largest predicted component volume as the score.')
    hdr = '%-9s %-20s %-20s %-20s %-20s %-20s %-20s %-8s %-6s %-6s %-6s' % ('model', 'AUC all', 'AUC tiny', 'sens', 'sens tiny', 'spec', 'spec>=0.05ml', 'FP/norm', 'L<0.5', 'L0.5-2', 'L>=2')
    L.append(hdr)
    ci = lambda m, k: '%.3f[%.2f,%.2f]' % (pt[m][k], *np.nanpercentile(bt[m][k], [2.5, 97.5]))
    for m in MODELS:
        L.append('%-9s %-20s %-20s %-20s %-20s %-20s %-20s %-8.2f %-6.2f %-6.2f %-6.2f' % (
            m, ci(m, 'auc'), ci(m, 'auc_tiny'), ci(m, 'sens'), ci(m, 'sens_tiny'), ci(m, 'spec'), ci(m, 'spec005'),
            pt[m]['fp_nor'], pt[m]['les_lt05'], pt[m]['les_05_2'], pt[m]['les_ge2']))
    L.append('\npaired differences (bootstrap 95% CI):')
    for a, b in (('REF', 'BASEA'), ('REF', 'S7a'), ('REF', 'SOUP7'), ('S7a', 'BASEA'), ('C6', 'BASEA'), ('C6', 'C0'), ('REF', 'C6')):
        L.append('  %s - %s: ' % (a, b) + ' | '.join('%s %+.3f [%+.3f, %+.3f]' % (k, pt[a][k] - pt[b][k], *np.nanpercentile(np.array(bt[a][k]) - np.array(bt[b][k]), [2.5, 97.5])) for k in ('auc', 'auc_tiny', 'sens_tiny', 'spec', 'les_lt05')))
    txt = '\n'.join(L)
    (OUTD / 'REFCMP_REPORT_C6.txt').write_text(txt)
    print(txt)


if __name__ == '__main__':
    collect() if sys.argv[1] == 'collect' else report()
