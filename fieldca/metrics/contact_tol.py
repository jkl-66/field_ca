"""Contact-wall metrics, strict (interface_viz definitions, unchanged) and with a 1.5 mm tolerance (GEN_V9_TUBE, 2026-12-02).
contact wall (cw) = vessel voxels (CA/SMA/veins) 26-adjacent to tumour, per label map (interface_viz.contact_wall).
  cw_recall      share of GT cw voxels with predicted tumour within 2 mm            (strict, = IFACE)
  cw_false       share of predicted cw voxels with no GT tumour within 2 mm          (strict, = IFACE)
  cw_recall_tol  share of GT cw voxels within 1.5 mm (physical EDT) of the predicted cw
  cw_false_tol   share of predicted cw voxels farther than 1.5 mm from the GT cw
Also the label composition of the GT 0-2 mm contact shell (non-vessel voxels within 2 mm of the GT cw), GT and prediction.
TEST mode: arms BASEA C0 C3 C4 C5 C6 S7a from EVAL151_NOTTA_<arm>/predictions/NEW (read-only); writes JSON + scorecard TXT.
CLI: scripts/eval_contact.py"""
import json, sys, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi

from fieldca.metrics import angle_metrics as am
from fieldca.metrics import interface as IV
from fieldca import site as _site
R8 = _site.opt('eval_root')     # optional legacy input
TE = _site.inp('test_set').parent
ARMS = ('BASEA', 'C0', 'C3', 'C4', 'C5', 'C6', 'S7a')
TOL, STRICT = 1.5, 2.0
VES = (1, 2, 3)


def crop_edt(mask, sp, sl):
    return ndi.distance_transform_edt(~mask[sl], sampling=sp)


def contact_metrics(gt, p, sp):
    """gt, p: remapped 8-class label maps (same grid)."""
    gcw, pcw = IV.contact_wall(gt), IV.contact_wall(p)
    gt_t, pt = gt == am.TUMOR, p == am.TUMOR
    r = dict(gt_cw_vox=int(gcw.sum()), pred_cw_vox=int(pcw.sum()))
    any_ = gcw | pcw
    if not any_.any():
        return r
    idx = np.argwhere(any_ | gt_t | pt)
    m = np.ceil(6.0 / sp).astype(int) + 2
    lo = np.maximum(idx.min(0) - m, 0); hi = np.minimum(idx.max(0) + m + 1, gt.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    big = 1e9
    if gcw.any():
        d_pt = crop_edt(pt, sp, sl) if pt.any() else np.full(gcw[sl].shape, big)
        r['cw_recall'] = float((d_pt[gcw[sl]] <= STRICT).mean())
        d_pcw = crop_edt(pcw, sp, sl) if pcw.any() else np.full(gcw[sl].shape, big)
        r['cw_recall_tol'] = float((d_pcw[gcw[sl]] <= TOL).mean())
    if pcw.any():
        r['cw_false'] = float((crop_edt(gt_t, sp, sl)[pcw[sl]] > STRICT).mean()) if gt_t.any() else 1.0
        r['cw_false_tol'] = float((crop_edt(gcw, sp, sl)[pcw[sl]] > TOL).mean()) if gcw.any() else 1.0
    return r


def shell_comp(native, gt, p, ct, sp):
    """Label composition of the GT 0-2 mm contact shell (non-vessel voxels within 2 mm of the GT contact wall)."""
    gcw = IV.contact_wall(gt)
    if not gcw.any(): return None
    idx = np.argwhere(gcw); m = np.ceil(4.0 / sp).astype(int) + 2
    lo = np.maximum(idx.min(0) - m, 0); hi = np.minimum(idx.max(0) + m + 1, gt.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    sh = (crop_edt(gcw, sp, sl) <= 2.0) & ~np.isin(gt[sl], VES)
    n = int(sh.sum())
    if n == 0: return None
    nat = native[sl][sh]; g = gt[sl][sh]
    out = dict(n=n, tumour=float((nat == 28).mean()), pancreas=float(np.isin(nat, (17, 18, 19, 20)).mean()),
               unlabelled=float((nat == 0).mean()), other=float((~np.isin(nat, (0, 17, 18, 19, 20, 28))).mean()))
    if ct is not None:
        h = ct[sl][sh]
        out['unlabelled_fatHU'] = float(((nat == 0) & (h >= -190) & (h <= -30)).mean())
        out['unlabelled_softHU'] = float(((nat == 0) & (h > -30)).mean())
        out['tumour_HU_med'] = float(np.median(h[nat == 28])) if (nat == 28).any() else None
        out['unlabelled_HU_med'] = float(np.median(h[nat == 0])) if (nat == 0).any() else None
    oth = nat[~np.isin(nat, (0, 17, 18, 19, 20, 28))]
    if len(oth):
        u, c = np.unique(oth, return_counts=True); out['other_labels'] = {str(int(a)): int(b) for a, b in zip(u, c)}
    if p is not None:
        q = p[sl][sh]
        out['pred'] = dict(tumour=float((q == 7).mean()), pancreas=float(np.isin(q, (4, 5, 6)).mean()), background=float((q == 0).mean()),
                           vessel=float(np.isin(q, VES).mean()))
        out['pred_tumour_recall_on_gt_tumour'] = float((q[g == 7] == 7).mean()) if (g == 7).any() else None
    return out


def one(c):
    cid = c['case_id']
    try:
        native, zooms, _, aff = am.load_label(c['label'])
        sp = np.asarray(zooms, float); gt = am.remap_native(native)
        res = dict(status='OK', half='A' if zlib.crc32(cid.encode()) % 2 == 0 else 'B', arms={})
        for a in ARMS:
            pi = nib.load(str(R8 / ('EVAL151_NOTTA_%s/predictions/NEW' % a) / (cid + '.nii.gz')))
            assert pi.shape == gt.shape and np.allclose(pi.affine, aff, atol=1e-3), 'geometry ' + a
            p = np.asarray(pi.dataobj).astype(np.int16)
            res['arms'][a] = contact_metrics(gt, p, sp)
            if a == 'BASEA':
                ct = np.asarray(nib.load(c['ct']).dataobj).astype(np.float32)
                res['shell'] = shell_comp(native, gt, p, ct, sp)
        return cid, res
    except Exception as e:
        import traceback
        return cid, dict(status='ERROR', error=repr(e), tb=traceback.format_exc()[-800:])


def boot_mean(x, rng, n=2000):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 3: return None
    b = [np.mean(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return [float(np.mean(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int(len(x))]


def scorecard(res, title):
    rng = np.random.default_rng(0)
    ok = {k: v for k, v in res.items() if v.get('status') == 'OK'}
    L = [title, 'metric definitions: see contact_tol.py docstring. Mean over cases (cw_recall*: cases with GT contact wall; '
         'cw_false*: cases with a predicted contact wall); paired bootstrap 2000 vs BASEA on shared cases; * = CI excludes 0.', '']
    mets = ('cw_recall', 'cw_recall_tol', 'cw_false', 'cw_false_tol')
    summ = {}
    for sub, keep in (('all', lambda v: True), ('half A', lambda v: v['half'] == 'A'), ('half B', lambda v: v['half'] == 'B')):
        L.append('== %s ==' % sub)
        L.append('%-7s' % 'arm' + ''.join('%-34s' % m for m in mets))
        for a in ARMS:
            row = '%-7s' % a
            for m in mets:
                vals = [v['arms'][a].get(m) for v in ok.values() if keep(v) and v['arms'][a].get(m) is not None]
                bm = boot_mean(vals, rng)
                summ.setdefault(sub, {}).setdefault(a, {})[m] = bm
                if a == 'BASEA' or bm is None:
                    row += '%-34s' % ('%.3f (n=%d)' % (bm[0], bm[3]) if bm else 'n/a')
                else:
                    pairs = [(v['arms'][a].get(m), v['arms']['BASEA'].get(m)) for v in ok.values() if keep(v)]
                    d = [x - y for x, y in pairs if x is not None and y is not None]
                    bd = boot_mean(d, rng)
                    summ[sub][a][m + '_diff'] = bd
                    star = '*' if bd and (bd[1] > 0 or bd[2] < 0) else ' '
                    row += '%-34s' % ('%.3f %+.3f[%+.3f,%+.3f]%s' % (bm[0], bd[0], bd[1], bd[2], star) if bd else '%.3f' % bm[0])
            L.append(row)
        L.append('')
    sh = [v['shell'] for v in ok.values() if v.get('shell')]
    if sh:
        L.append('GT 0-2 mm contact shell composition (BASEA test, %d cases with GT contact wall; mean of per-case fractions [95%% CI]):' % len(sh))
        for k in ('tumour', 'pancreas', 'unlabelled', 'unlabelled_fatHU', 'unlabelled_softHU', 'other'):
            bm = boot_mean([s.get(k) for s in sh if s.get(k) is not None], rng)
            L.append('  GT %-18s %.3f [%.3f, %.3f]' % (k, bm[0], bm[1], bm[2])); summ.setdefault('shell', {})[k] = bm
        for k in ('tumour', 'pancreas', 'background', 'vessel'):
            bm = boot_mean([s['pred'][k] for s in sh], rng)
            L.append('  BASEA label %-11s %.3f [%.3f, %.3f]' % (k, bm[0], bm[1], bm[2])); summ['shell']['pred_' + k] = bm
        bm = boot_mean([s['pred_tumour_recall_on_gt_tumour'] for s in sh if s.get('pred_tumour_recall_on_gt_tumour') is not None], rng)
        L.append('  BASEA tumour recall on GT-tumour shell voxels %.3f [%.3f, %.3f] (n=%d)' % tuple(bm)); summ['shell']['pred_tumour_recall'] = bm
    return '\n'.join(L) + '\n', summ
