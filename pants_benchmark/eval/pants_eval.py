#!/usr/bin/env python3
"""PanTS benchmark evaluation: P-Sen, T-Sen, Spe, AUC and DSC for the pancreatic lesion, from hard masks.

PRIMARY definitions = the ones in the evaluation script published with the official PanTS nnU-Net
(edomerli/nnUNet-PanTS-regions, nnunetv2/custom_code/evaluate_predictions_sens_spec.py):

  GT positive   the patient has at least one reference lesion voxel
  pred positive predicted lesion volume in mm^3 (voxels x voxel volume of the prediction) > threshold
  thresholds    0..100 step 1, 100..1000 step 10, 1000..10000 step 100, 10000..99000 step 1000 (mm^3)
  P-Sen, Spe    sensitivity and specificity at the threshold whose specificity is closest to 0.9 (first one on ties)
  AUC           trapezoidal area under the (specificity, sensitivity) points of the threshold sweep, with (0, 1) added.
                Points are ordered by specificity with a STABLE sort (ties keep threshold order = the step function of
                the sweep). The official script uses numpy's default, unstable argsort, so its value for tied
                specificities depends on the numpy build; that variant is reported as extra.AUC_numpy_default_argsort
                (the two agree unless specificity ties coincide with a sensitivity step; the gap grows in very small cohorts).
  T-Sen         share of GT-positive patients whose lesion Dice is >= 0.1
  DSC           mean lesion Dice over GT-positive patients only

EXTRA numbers (reported next to the primary ones, never instead of them):
  roc_auc_volume     rank (Mann-Whitney) AUC with the predicted lesion volume as the score
  sens_any, spec_any operating point "any predicted lesion voxel" (threshold 0)
  lesion_sens_cc     lesion-wise sensitivity: GT connected components (26-connectivity) touched by the prediction
  ci95               patient bootstrap 95% intervals of the primary metrics (--bootstrap N, default 2000)

Inputs
  --gt_dir / --gt_pattern      reference label maps, pattern relative to gt_dir, default "{id}.nii.gz"
  --pred_dir / --pred_pattern  predicted label maps, default "{id}.nii.gz"
  --gt_label / --pred_label    integer label of the pancreatic lesion in each (default 28 = official PanTS id);
                               use --gt_label 1 / --pred_label 1 for binary lesion masks
  --ids                        text/CSV file with one case id per line (a header line "BDMAP ID" / "BDMAP_ID" /
                               "PanTS ID" / "case" is skipped; for CSV the first column is used). REQUIRED: the
                               benchmark is defined on a fixed case list, and a missing prediction is an error.
  --allow_missing              count cases without a prediction file as "no lesion predicted" and list them
Prediction and reference must be on the same grid (same shape); nothing is resampled here.

Outputs (in --out): metrics.json, per_case.csv, table_row.md
usage:
  python pants_eval.py --gt_dir GT --pred_dir PRED --ids test_ids.txt --out OUT [--workers 8]
  python pants_eval.py --selftest
"""
import argparse, csv, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HEADER_NAMES = {'bdmap id', 'bdmap_id', 'pants id', 'pants_id', 'case', 'case_id', 'id'}


# ----------------------------------------------------------------------------------------------- per case
def case_stats(gt, pred, voxel_mm3):
    """gt, pred: boolean arrays on the same grid."""
    from scipy import ndimage
    n_ref, n_pred = int(gt.sum()), int(pred.sum())
    tp = int((gt & pred).sum())
    dice = (2.0 * tp / (n_ref + n_pred)) if n_ref > 0 else float('nan')        # NaN for GT-negative patients
    gt_cc = gt_cc_hit = 0
    if n_ref:
        idx = np.where(gt); sl = tuple(slice(int(c.min()), int(c.max()) + 1) for c in idx)
        lab, gt_cc = ndimage.label(gt[sl], np.ones((3, 3, 3), np.uint8))
        gt_cc_hit = int(np.unique(lab[pred[sl] & (lab > 0)]).size)
    return dict(n_ref=n_ref, n_pred=n_pred, tp=tp, dice=dice, pred_volume_mm3=n_pred * voxel_mm3,
                ref_volume_mm3=n_ref * voxel_mm3, gt_cc=int(gt_cc), gt_cc_hit=gt_cc_hit, voxel_mm3=voxel_mm3)


def eval_case(task):
    cid, gt_path, pred_path, gt_label, pred_label, allow_missing = task
    import nibabel as nib
    try:
        g = nib.load(gt_path)
        gt = np.asanyarray(g.dataobj) == gt_label
        if not os.path.exists(pred_path):
            if not allow_missing:
                return dict(case=cid, error='missing prediction %s' % pred_path)
            pred = np.zeros(gt.shape, bool); vox = float(np.prod(g.header.get_zooms()[:3])); missing = 1
        else:
            p = nib.load(pred_path)
            pred = np.asanyarray(p.dataobj) == pred_label
            vox = float(np.prod(p.header.get_zooms()[:3])); missing = 0
            if pred.shape != gt.shape:
                return dict(case=cid, error='shape mismatch gt %s pred %s' % (gt.shape, pred.shape))
        r = case_stats(gt, pred, vox); r.update(case=cid, missing_prediction=missing, error='')
        return r
    except Exception as e:                                                      # reported, never silently dropped
        return dict(case=cid, error=repr(e))


# ----------------------------------------------------------------------------------------------- aggregate
def volume_thresholds():
    t = list(range(0, 101)) + list(range(100, 1001, 10)) + list(range(1000, 10001, 100)) + list(range(10000, 99001, 1000))
    seen, out = set(), []
    for x in t:
        if x not in seen:
            seen.add(x); out.append(x)
    return out


def primary(n_ref, pred_volume, dice):
    """The official definitions. Arrays over patients; dice is NaN for GT-negative patients."""
    n_ref, pred_volume, dice = (np.asarray(a, float) for a in (n_ref, pred_volume, dice))
    pos = n_ref > 0
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    th = volume_thresholds()
    sens, spec = [], []
    for t in th:
        pp = pred_volume > t
        tp, fn = int((pos & pp).sum()), int((pos & ~pp).sum())
        fp, tn = int((~pos & pp).sum()), int((~pos & ~pp).sum())
        sens.append(tp / (tp + fn) if tp + fn else float('nan'))
        spec.append(tn / (tn + fp) if tn + fp else float('nan'))
    x = np.array([0.0] + spec, float); y = np.array([1.0] + sens, float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    auc = auc_default = float('nan')
    if ok.sum() >= 2:
        trap = lambda o: float(np.sum((x[ok][o][1:] - x[ok][o][:-1]) * (y[ok][o][1:] + y[ok][o][:-1]) / 2.0))
        auc = trap(np.argsort(x[ok], kind='stable'))
        auc_default = trap(np.argsort(x[ok]))                                   # as in the official script (build dependent)
    sp = np.array(spec, float)
    if np.any(~np.isnan(sp)):
        i = int(np.nanargmin(np.abs(sp - 0.9)))
        p_sen, p_spe, thr = sens[i], spec[i], th[i]
    else:
        p_sen = p_spe = float('nan'); thr = None
    t_sen = float((pos & (dice >= 0.1)).sum() / n_pos) if n_pos else float('nan')
    dsc = float(np.nanmean(dice[pos])) if n_pos else float('nan')
    return dict(P_Sen=p_sen, T_Sen=t_sen, Spe=p_spe, AUC=auc, DSC=dsc, volume_threshold_mm3=thr,
                n_positive=n_pos, n_negative=n_neg, sens_any=sens[0], spec_any=spec[0], AUC_numpy_default_argsort=auc_default)


def rank_auc(score, pos):
    """Mann-Whitney AUC with average ranks for ties."""
    score = np.asarray(score, float); pos = np.asarray(pos, bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if not n1 or not n0: return float('nan')
    order = np.argsort(score, kind='mergesort'); s = score[order]
    ranks = np.empty(len(s), float); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]: j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1; i = j + 1
    r = np.empty(len(s), float); r[order] = ranks
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def aggregate(rows, n_boot=2000, seed=0):
    n_ref = np.array([r['n_ref'] for r in rows], float)
    vol = np.array([r['pred_volume_mm3'] for r in rows], float)
    dice = np.array([r['dice'] for r in rows], float)
    m = primary(n_ref, vol, dice)
    pos = n_ref > 0
    cc = sum(r['gt_cc'] for r in rows); hit = sum(r['gt_cc_hit'] for r in rows)
    extra = dict(AUC_numpy_default_argsort=m.pop('AUC_numpy_default_argsort'), roc_auc_volume=rank_auc(vol, pos), lesion_sens_cc=(hit / cc if cc else float('nan')),
                 n_gt_lesions_cc=int(cc), n_gt_lesions_cc_hit=int(hit),
                 detected_any_overlap=float(np.mean([r['tp'] > 0 for r, p in zip(rows, pos) if p])) if pos.any() else float('nan'))
    ci = {}
    if n_boot and len(rows) > 1:
        rng = np.random.default_rng(seed); keys = ('P_Sen', 'T_Sen', 'Spe', 'AUC', 'DSC'); acc = {k: [] for k in keys}
        n = len(rows)
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            if not (n_ref[i] > 0).any() or (n_ref[i] > 0).all(): continue
            b = primary(n_ref[i], vol[i], dice[i])
            for k in keys: acc[k].append(b[k])
        ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in acc.items() if v}
    return dict(primary=m, extra=extra, ci95=ci, n_cases=len(rows))


# ----------------------------------------------------------------------------------------------- io
def read_ids(path):
    out = []
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.reader(f):
            if not row: continue
            cols = [c.strip() for c in row]
            v = cols[0]
            if cols[0].isdigit() and len(cols) > 1: v = cols[1]                # index column first (pandas to_csv)
            if not v or v.lower() in HEADER_NAMES: continue
            out.append(v)
    assert len(out) == len(set(out)), 'duplicate case ids in %s' % path
    return out


def table_row(name, m):
    p = m['primary']
    f = lambda v: 'n/a' if v != v else '%.1f%%' % (100 * v)
    return '| %s | %s | %s | %s | %.3f | %s |' % (name, f(p['P_Sen']), f(p['T_Sen']), f(p['Spe']), p['AUC'], f(p['DSC']))


def run(a):
    ids = read_ids(a.ids)
    tasks = [(c, str(Path(a.gt_dir) / a.gt_pattern.format(id=c)), str(Path(a.pred_dir) / a.pred_pattern.format(id=c)),
              a.gt_label, a.pred_label, a.allow_missing) for c in ids]
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex: rows = list(ex.map(eval_case, tasks, chunksize=4))
    else:
        rows = [eval_case(t) for t in tasks]
    bad = [r for r in rows if r.get('error')]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cols = ['case', 'n_ref', 'n_pred', 'tp', 'dice', 'pred_volume_mm3', 'ref_volume_mm3', 'gt_cc', 'gt_cc_hit', 'voxel_mm3',
            'missing_prediction', 'error']
    with open(out / 'per_case.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows: w.writerow({k: r.get(k, '') for k in cols})
    if bad:
        print('ERROR: %d of %d cases failed; first: %s' % (len(bad), len(rows), bad[:3]), file=sys.stderr)
        (out / 'metrics.json').write_text(json.dumps(dict(status='FAILED', errors=bad), indent=1))
        return 2
    m = aggregate(rows, a.bootstrap)
    m.update(status='OK', name=a.name, n_ids=len(ids), missing_predictions=[r['case'] for r in rows if r.get('missing_prediction')],
             gt_label=a.gt_label, pred_label=a.pred_label, definitions='edomerli/nnUNet-PanTS-regions evaluate_predictions_sens_spec.py')
    (out / 'metrics.json').write_text(json.dumps(m, indent=1))
    hdr = '| model | P-Sen | T-Sen | Spe | AUC | DSC |\n|:---|:---:|:---:|:---:|:---:|:---:|\n'
    (out / 'table_row.md').write_text(hdr + table_row(a.name, m) + '\n')
    print(hdr + table_row(a.name, m))
    print(json.dumps(dict(primary=m['primary'], extra=m['extra'], ci95=m['ci95']), indent=1))
    return 0


# ----------------------------------------------------------------------------------------------- self-test
def _reference(n_ref, pred_volume, dice):
    """Literal transcription of compute_tumor_detection_metrics / compute_auc of the official script (numpy only);
    its AUC uses np.argsort with the default (unstable) kind."""
    n_ref, pred_volume, dice = (np.array(a, dtype=float) for a in (n_ref, pred_volume, dice))
    gt_positive = n_ref > 0
    ps, psp = [], []
    for threshold in volume_thresholds():
        pred_positive = pred_volume > threshold
        tp = np.sum(gt_positive & pred_positive); fn = np.sum(gt_positive & ~pred_positive)
        fp = np.sum((~gt_positive) & pred_positive); tn = np.sum((~gt_positive) & (~pred_positive))
        ps.append(float(tp / (tp + fn)) if (tp + fn) > 0 else np.nan)
        psp.append(float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan)
    x = np.array([0.0] + psp, dtype=float); y = np.array([1.0] + ps, dtype=float)
    valid = ~np.isnan(x) & ~np.isnan(y); x = x[valid]; y = y[valid]; order = np.argsort(x)
    auc = float((getattr(np, 'trapezoid', None) or np.trapz)(y[order], x[order]))
    arr = np.array(psp, dtype=float); i = int(np.nanargmin(np.abs(arr - 0.9)))
    return dict(AUC=auc, P_Sen=ps[i], Spe=psp[i], T_Sen=float(np.sum(gt_positive & (dice >= 0.1)) / np.sum(gt_positive)))


def selftest():
    import tempfile
    import nibabel as nib
    rng = np.random.default_rng(1)
    # 1) aggregate == literal transcription of the official functions, on random cohorts
    for _ in range(200):
        n = int(rng.integers(20, 400)); pos = rng.random(n) < 0.2
        if not pos.any() or pos.all(): continue
        n_ref = np.where(pos, rng.integers(1, 5000, n), 0)
        vol = np.where(rng.random(n) < np.where(pos, 0.85, 0.3), rng.gamma(0.7, 3000, n), 0.0)
        dice = np.where(pos, rng.random(n) * (vol > 0), np.nan)
        a, b = primary(n_ref, vol, dice), _reference(n_ref, vol, dice)
        for k in ('P_Sen', 'Spe', 'T_Sen'): assert abs(a[k] - b[k]) < 1e-12, (k, a[k], b[k])
        assert abs(a['AUC_numpy_default_argsort'] - b['AUC']) < 1e-12, (a, b)   # same sort -> identical
        sp = np.array([0.0] + [((~pos) & ~(vol > t)).sum() / (~pos).sum() for t in volume_thresholds()])
        se = np.array([1.0] + [(pos & (vol > t)).sum() / pos.sum() for t in volume_thresholds()])
        assert np.all(np.diff(sp) >= 0) and np.all(np.diff(se[1:]) <= 0)          # the sweep is monotone: threshold order is sorted
        assert abs(a['AUC'] - float(np.sum(np.diff(sp) * (se[1:] + se[:-1]) / 2))) < 1e-12
    # 2) hand-checked cohort: 2 positives (one hit with Dice 2/3, one missed), 2 negatives (one false positive of 8 mm^3)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); (d / 'gt').mkdir(); (d / 'pred').mkdir(); aff = np.diag([1.0, 1.0, 2.0, 1.0])

        def put(name, gt_box, pred_box):
            g = np.zeros((20, 20, 10), np.uint8); p = np.zeros((20, 20, 10), np.uint8)
            if gt_box: g[gt_box] = 28
            if pred_box: p[pred_box] = 28
            p[19, 19, 9] = 17                                                    # another organ label: must be ignored
            nib.save(nib.Nifti1Image(g, aff), d / 'gt' / (name + '.nii.gz')); nib.save(nib.Nifti1Image(p, aff), d / 'pred' / (name + '.nii.gz'))
        B = lambda x0, x1: (slice(x0, x1), slice(0, 4), slice(0, 2))
        put('A', B(0, 4), B(0, 2)); put('B', B(0, 4), None); put('C', None, B(5, 6)); put('D', None, None)
        (d / 'ids.txt').write_text('BDMAP ID\nA\nB\nC\nD\n')
        a = argparse.Namespace(gt_dir=str(d / 'gt'), pred_dir=str(d / 'pred'), gt_pattern='{id}.nii.gz', pred_pattern='{id}.nii.gz',
                               gt_label=28, pred_label=28, ids=str(d / 'ids.txt'), out=str(d / 'out'), workers=1, bootstrap=50,
                               allow_missing=False, name='selftest')
        assert run(a) == 0
        m = json.loads((d / 'out' / 'metrics.json').read_text()); p = m['primary']
        rows = {r['case']: r for r in csv.DictReader(open(d / 'out' / 'per_case.csv'))}
        assert abs(float(rows['A']['dice']) - 2 / 3) < 1e-9 and float(rows['A']['pred_volume_mm3']) == 32.0      # 16 voxels x 2 mm^3
        assert float(rows['C']['pred_volume_mm3']) == 16.0 and rows['C']['dice'] == 'nan'
        assert abs(p['DSC'] - 1 / 3) < 1e-9 and p['T_Sen'] == 0.5 and p['n_positive'] == 2 and p['n_negative'] == 2
        assert p['sens_any'] == 0.5 and p['spec_any'] == 0.5
        # specificity is 0.5 for thresholds < 16 and 1.0 from 16 on: |0.5 - 0.9| = 0.4 > |1.0 - 0.9| = 0.1 -> threshold 16, sens 0.5
        assert p['volume_threshold_mm3'] == 16 and p['Spe'] == 1.0 and p['P_Sen'] == 0.5, p
        assert m['extra']['lesion_sens_cc'] == 0.5 and m['extra']['n_gt_lesions_cc'] == 2
        os.remove(d / 'pred' / 'D.nii.gz')
        assert run(a) == 2                                                      # a missing prediction is an error ...
        print('(the ERROR line above is expected: the self-test checks that a missing prediction is refused)')
        a.allow_missing = True
        assert run(a) == 0                                                      # ... unless explicitly allowed
        assert json.loads((d / 'out' / 'metrics.json').read_text())['missing_predictions'] == ['D']
    print('SELFTEST OK')


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest(); sys.exit(0)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gt_dir', required=True); ap.add_argument('--pred_dir', required=True)
    ap.add_argument('--gt_pattern', default='{id}.nii.gz'); ap.add_argument('--pred_pattern', default='{id}.nii.gz')
    ap.add_argument('--gt_label', type=int, default=28); ap.add_argument('--pred_label', type=int, default=28)
    ap.add_argument('--ids', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--name', default='model'); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--bootstrap', type=int, default=2000); ap.add_argument('--allow_missing', action='store_true')
    sys.exit(run(ap.parse_args()))
