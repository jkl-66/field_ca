"""Final metrics from final_eval.py outputs. PRE-SPECIFIED (written 2026-11-24 17:05 EST, before any probability output exists).
Sets: the full PanTS test part, 151 tumour patients (TEST_SET) + all lesion-free remaining patients (NORMAL_ALL,
750 scanned; user request 2026-11-24: report AUC etc. on the complete 901-case test). No TTA.
Patient level (score = max tumour probability p7 anywhere in the CT):
  P1  ROC AUC, all 151 tumour vs all tumour-free.
  P2  ROC AUC, the 19 tiny-lesion patients (total < 0.5 ml) vs all tumour-free.
  P3  default operating point (argmax segmentation): sensitivity = tumour patients with a predicted tumour that touches the GT
      lesion; specificity = tumour-free patients with no predicted tumour (also with a >= 0.05 ml minimum).
  P4  sensitivity at 90 % and 95 % specificity (threshold on the score).
Lesion level (FROC): candidates = 26-connected components of p7 >= 0.1, candidate score = max p7 in it.
  A GT lesion (26-connected component of label 28, >= 10 voxels) is found at threshold t if a candidate with score >= t
  overlaps it. FP = candidate with score >= t farther than 3 mm from every GT tumour voxel. FP rate = FP / all patients.
  L1  CPM = mean sensitivity at 0.125, 0.25, 0.5, 1, 2, 4 FP per patient (all lesions).
  L2  sensitivity for lesions < 0.5 ml at 0.5 and 1 FP per patient.
  L3  sensitivity by size (< 0.5, 0.5-2, >= 2 ml) at 1 FP per patient.
Ties (added 2026-11-24 23:15 EST after a 5-case smoke test showed p7 saturating at 1.0, before any metric was computed):
  every score is ordered by max p7 first and, within equal max p7, by the soft volume (sum of p7 x voxel volume, ml) of
  the component (lesion level) or of the whole CT (patient level).
Uncertainty: 2000 bootstrap resamples of patients, tumour and tumour-free resampled separately; paired across models.
usage: final_metrics.py collect TAG [TAG ...]   (HPC, CPU)  -> ftres/FINAL_CAND_<TAG>.json
       final_metrics.py report TAG [TAG ...]    (local)     -> printed report + ftres/FINAL_REPORT.json"""
import json
import sys
from pathlib import Path
import numpy as np

from fieldca import site as _site
R8 = _site.opt('eval_root')     # optional legacy input
FPR = (0.125, 0.25, 0.5, 1, 2, 4)


def collect_one(args):
    import SimpleITK as sitk
    from scipy import ndimage as ndi
    c, tags = args
    cid = c['case_id']
    try:
        if c['set'] == 'tumour':
            gi = sitk.ReadImage(c['label'])
            g = sitk.GetArrayFromImage(gi)
            sp = np.array(gi.GetSpacing()[::-1], float)
            gt = g == 28
        else:
            gi = sitk.ReadImage(c['label'])
            g = sitk.GetArrayFromImage(gi)
            sp = np.array(gi.GetSpacing()[::-1], float)
            gt = g == 28
            assert not gt.any(), 'lesion in a tumour-free case'
        vml = float(np.prod(sp)) / 1000
        S26 = np.ones((3, 3, 3), bool)
        lab, n = ndi.label(gt, S26)
        les = []
        box, d_gt = None, None
        if n:
            zz = np.argwhere(gt); m = np.ceil(15 / sp).astype(int)
            lo = np.maximum(zz.min(0) - m, 0); hi = np.minimum(zz.max(0) + 1 + m, gt.shape)
            box = (lo, hi)
            d_gt = ndi.distance_transform_edt(~gt[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], sampling=sp)
            sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
            les = [dict(id=k + 1, nvox=int(sizes[k]), ml=float(sizes[k] * vml)) for k in range(n)]
        out = dict(case_id=cid, set=c['set'], total_ml=float(gt.sum() * vml), lesions=les, models={})
        for t in tags:
            ev = R8 / ('EVAL_FINAL_' + t)
            si = sitk.ReadImage(str(ev / 'seg' / (cid + '.nii.gz')))
            seg = sitk.GetArrayFromImage(si) == 7
            assert seg.shape == g.shape, 'seg shape'
            sl, sn = ndi.label(seg, S26)
            svol = ndi.sum(np.ones_like(sl), sl, index=np.arange(1, sn + 1)) * vml if sn else []
            seg_touch = bool((seg & gt).any())
            seg_far = []
            for j in range(sn):
                q = np.argwhere(sl == j + 1)
                seg_far.append(not near(q, box, d_gt, gt))
            cand, lscore = [], [0.0] * n
            f = ev / 'p7' / (cid + '.npz')
            soft_case = 0.0
            if f.exists():
                z = np.load(f); lo7 = z['lo']; p = z['p']
                soft_case = float(p.astype(np.float64).sum() / 255.0 * vml)
                cl, cn = ndi.label(p >= 26, S26)
                if cn:
                    mx = ndi.maximum(p, cl, index=np.arange(1, cn + 1)) / 255.0
                    soft = ndi.sum(p.astype(np.float64), cl, index=np.arange(1, cn + 1)) / 255.0 * vml
                    for j in range(cn):
                        q = np.argwhere(cl == j + 1) + lo7
                        hit = set()
                        if n:
                            v = lab[q[:, 0], q[:, 1], q[:, 2]]
                            hit = set(int(x) for x in np.unique(v) if x > 0)
                        for k in hit:
                            lscore[k - 1] = max(lscore[k - 1], float(np.round(mx[j] * 255) * 1e6 + soft[j]))
                        cand.append(dict(score=float(np.round(mx[j] * 255) * 1e6 + soft[j]), pmax=float(mx[j]), soft_ml=float(soft[j]),
                                         fp=bool(not hit and not near(q, box, d_gt, gt)), ml=float(len(q) * vml)))
            out['models'][t] = dict(cand=cand, lesion_score=lscore, seg_any=bool(sn > 0), soft_case_ml=soft_case,
                                    seg_any_005=bool(any(v >= 0.05 for v in svol)), seg_touch=seg_touch,
                                    seg_fp=int(sum(seg_far)), seg_fp_005=int(sum(1 for v, fz in zip(svol, seg_far) if fz and v >= 0.05)))
        return out
    except Exception as e:
        return dict(case_id=cid, error=repr(e))


def near(q, box, d_gt, gt):
    """True if any voxel of q (N x 3, z y x) lies within 3 mm of a GT tumour voxel."""
    if box is None:
        return False
    lo, hi = box
    inside = np.all((q >= lo) & (q < hi), axis=1)
    if not inside.any():
        return False
    r = q[inside] - lo
    return bool(d_gt[r[:, 0], r[:, 1], r[:, 2]].min() <= 3.0)


def collect(tags, partial=False):
    from multiprocessing import Pool
    t = [dict(c, set='tumour') for c in json.loads(_site.inp('test_set').read_text())['cases']]
    n = [dict(c, set='normal') for c in json.loads(_site.inp('normal_set').read_text())['cases']]
    summ = {}
    for tg in tags:
        summ[tg] = {}
        for f in sorted((R8 / ('EVAL_FINAL_' + tg)).glob('SUMMARY*.jsonl')):
            summ[tg].update({json.loads(l)['case_id']: json.loads(l) for l in f.read_text().splitlines() if l.strip()})
        if not partial:
            assert len(summ[tg]) == len(t) + len(n), (tg, len(summ[tg]))
    allc = t + n
    if partial:   # interim report: only cases finished for every model
        common = set.intersection(*[set(summ[tg]) for tg in tags])
        allc = [c for c in allc if c['case_id'] in common]
        print('PARTIAL: %d tumour + %d tumour-free of %d + %d' % (sum(c['set'] == 'tumour' for c in allc), sum(c['set'] == 'normal' for c in allc), len(t), len(n)))
    with Pool(16) as pool:
        res = pool.map(collect_one, [(c, tags) for c in allc], chunksize=1)
    for r in res:
        if 'models' in r:
            for tg in tags:
                mp = summ[tg][r['case_id']]['max_p7']
                r['models'][tg]['max_p7'] = mp
                r['models'][tg]['pscore'] = float(np.round(mp * 255) * 1e6 + r['models'][tg]['soft_case_ml'])
    err = [r for r in res if 'error' in r]
    (_site.work('ftres') / ('FINAL_CAND_%s%s.json' % ('PARTIAL_' if partial else '', '_'.join(tags)))).write_text(json.dumps(dict(tags=tags, cases=[r for r in res if 'error' not in r], errors=err)))
    print('COLLECT_DONE', len(res), 'errors', len(err), err[:3])


# ---------------- report (local) ----------------
def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    allv = np.concatenate([pos, neg]); r = allv.argsort().argsort().astype(float) + 1
    # average ranks for ties
    from scipy.stats import rankdata
    r = rankdata(allv)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def froc(cases, tag, sel=lambda l, c: True):
    ls = [s for c in cases for l, s in zip(c['lesions'], c['models'][tag]['lesion_score']) if l['nvox'] >= 10 and sel(l, c)]
    fps = np.sort([q['score'] for c in cases for q in c['models'][tag]['cand'] if q['fp']])[::-1]
    npat = len(cases)
    ls = np.asarray(ls)
    out = {}
    for r in FPR:
        k = int(np.floor(r * npat))            # at most k false positives allowed
        thr = fps[k] if k < len(fps) else 0.0   # threshold just above the (k+1)-th FP score
        sens = float(np.mean(ls > thr)) if k < len(fps) else float(np.mean(ls > 0))
        out[r] = sens
    return out, len(ls)


def metrics(cases, tag):
    tum = [c for c in cases if c['set'] == 'tumour']; nor = [c for c in cases if c['set'] == 'normal']
    tiny = [c for c in tum if c['total_ml'] < 0.5]
    m = lambda c: c['models'][tag]
    res = dict(P1=auc([m(c)['pscore'] for c in tum], [m(c)['pscore'] for c in nor]),
               P2=auc([m(c)['pscore'] for c in tiny], [m(c)['pscore'] for c in nor]),
               sens_op=np.mean([m(c)['seg_touch'] for c in tum]), sens_op_tiny=np.mean([m(c)['seg_touch'] for c in tiny]),
               spec_op=np.mean([not m(c)['seg_any'] for c in nor]), spec_op005=np.mean([not m(c)['seg_any_005'] for c in nor]),
               fp_per_normal=np.mean([m(c)['seg_fp'] for c in nor]), fp_per_tumour_pat=np.mean([m(c)['seg_fp'] for c in tum]))
    sn = np.sort([m(c)['pscore'] for c in nor])
    for spec in (0.90, 0.95):
        thr = sn[int(np.ceil(spec * len(sn))) - 1]
        res['sens_at_spec%d' % int(spec * 100)] = float(np.mean([m(c)['pscore'] > thr for c in tum]))
        res['sens_tiny_at_spec%d' % int(spec * 100)] = float(np.mean([m(c)['pscore'] > thr for c in tiny]))
    f_all, n_all = froc(cases, tag)
    res['CPM'] = float(np.mean(list(f_all.values()))); res['FROC_all'] = f_all; res['n_lesions'] = n_all
    for nm, lo, hi in (('lt05', 0, 0.5), ('05_2', 0.5, 2), ('ge2', 2, 1e9)):
        f, nl = froc(cases, tag, lambda l, c, lo=lo, hi=hi: lo <= l['ml'] < hi)
        res['FROC_' + nm] = f; res['n_' + nm] = nl
    return res


def report(tags):
    J = json.loads(Path(sys.argv[3] if len(sys.argv) > 3 and sys.argv[3].endswith('.json') else
                        _site.work('ftres') / ('FINAL_CAND_%s.json' % '_'.join(tags))).read_text())
    cases = J['cases']
    tum = [c for c in cases if c['set'] == 'tumour']; nor = [c for c in cases if c['set'] == 'normal']
    rng = np.random.default_rng(0)
    point = {t: metrics(cases, t) for t in tags}
    keys = ['P1', 'P2', 'CPM', 'sens_at_spec90', 'sens_at_spec95', 'sens_tiny_at_spec90']
    fr = lambda r, k: r['FROC_lt05'][k]
    boot = {t: {k: [] for k in keys + ['L2_05', 'L2_1']} for t in tags}
    for b in range(2000):
        s = [tum[i] for i in rng.integers(0, len(tum), len(tum))] + [nor[i] for i in rng.integers(0, len(nor), len(nor))]
        for t in tags:
            r = metrics(s, t)
            for k in keys:
                boot[t][k].append(r[k])
            boot[t]['L2_05'].append(fr(r, 0.5)); boot[t]['L2_1'].append(fr(r, 1))
    ci = lambda v: '[%.3f, %.3f]' % tuple(np.nanpercentile(v, [2.5, 97.5]))
    print('patients: tumour %d (tiny %d), tumour-free %d; lesions >= 10 voxels: %d' % (len(tum), sum(c['total_ml'] < 0.5 for c in tum), len(nor), point[tags[0]]['n_lesions']))
    for t in tags:
        r = point[t]
        print('\n== %s' % t)
        print('  P1 patient AUC (%d tumour vs %d tumour-free) %.3f %s' % (len(tum), len(nor), r['P1'], ci(boot[t]['P1'])))
        print('  P2 tiny-patient AUC (%d vs %d)     %.3f %s' % (sum(c['total_ml'] < 0.5 for c in tum), len(nor), r['P2'], ci(boot[t]['P2'])))
        print('  P3 default output: sensitivity %.3f (tiny %.3f) | specificity %.3f (>=0.05 ml: %.3f) | FP comps per tumour-free patient %.2f, per tumour patient %.2f' % (
            r['sens_op'], r['sens_op_tiny'], r['spec_op'], r['spec_op005'], r['fp_per_normal'], r['fp_per_tumour_pat']))
        print('  P4 sensitivity at 90%% / 95%% specificity  %.3f %s / %.3f %s | tiny at 90%%: %.3f %s' % (
            r['sens_at_spec90'], ci(boot[t]['sens_at_spec90']), r['sens_at_spec95'], ci(boot[t]['sens_at_spec95']), r['sens_tiny_at_spec90'], ci(boot[t]['sens_tiny_at_spec90'])))
        print('  L1 CPM %.3f %s | FROC all: %s' % (r['CPM'], ci(boot[t]['CPM']), ' '.join('%g:%.2f' % kv for kv in r['FROC_all'].items())))
        print('  L2 lesions < 0.5 ml (n=%d): sens @0.5 FP %.3f %s, @1 FP %.3f %s' % (r['n_lt05'], fr(r, 0.5), ci(boot[t]['L2_05']), fr(r, 1), ci(boot[t]['L2_1'])))
        print('  L3 @1 FP/patient: <0.5 ml %.2f (n=%d) | 0.5-2 ml %.2f (n=%d) | >=2 ml %.2f (n=%d)' % (
            r['FROC_lt05'][1], r['n_lt05'], r['FROC_05_2'][1], r['n_05_2'], r['FROC_ge2'][1], r['n_ge2']))
    for ref in [x for x in ('BASEA', 'C0') if x in tags]:
        print('\n== paired differences vs %s (bootstrap 95%% CI)' % ref)
        for t in tags:
            if t == ref:
                continue
            line = '  %-7s' % t
            for k, nm in (('P1', 'AUC'), ('P2', 'tinyAUC'), ('CPM', 'CPM'), ('L2_1', 'sens<0.5ml@1FP'), ('sens_at_spec90', 'sens@spec90')):
                dlt = np.asarray(boot[t][k]) - np.asarray(boot[ref][k])
                pt = (point[t][k] - point[ref][k]) if k in point[t] else (fr(point[t], 1) - fr(point[ref], 1))
                line += ' | %s %+.3f [%+.3f, %+.3f]' % (nm, pt, *np.nanpercentile(dlt, [2.5, 97.5]))
            print(line)
    out = {t: {k: (v if not isinstance(v, dict) else {str(a): b for a, b in v.items()}) for k, v in point[t].items()} for t in tags}
    (_site.work('ftres') / 'FINAL_REPORT.json').write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    if sys.argv[1] == 'collect':
        collect(sys.argv[2:])
    elif sys.argv[1] == 'collect_partial':
        collect(sys.argv[2:], partial=True)
    else:
        report(sys.argv[2].split(',') if len(sys.argv) > 2 else [])
