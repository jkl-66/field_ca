"""Stage C (2026-12-05): does the image fill the label? One operator for PanTS TRAIN and synthetic cases. Measurement only.
Per lesion (26-connected component of label 28), S = 1 mm Gaussian-smoothed image HU (the support_train / build_fields
smoothing), depth = EDT inside the label:
  frac_lt_m20 / frac_lt_0     share of label voxels with S < -20 HU (fat) / < 0 HU
  deep                        label voxels with depth >= BAND_MM; BAND_MM = 2 x the TRAIN scanner PSF sigma (aorta|fat, psf_train)
                              = the partial-volume band of a step edge (physics); deep shares frac_deep_lt_m20 / _lt_0 /
                              frac_deep_lt_q1 (S below the class x phase TRAIN tumour-voxel q1)
  frac_lt_q1                  share of ALL label voxels (band included) below that q1: the QC gate operator (qc_c7.label_fill_check),
                              because unfilled host fat under a synthetic label sits mostly inside the band (pilot_c S0006)
  shell_label0                outside face-neighbour shell (6-connected dilation minus lesion): share on label 0 (support_train)
  outside gland               NOT measured: under a TRAIN tumour the gland label is replaced by 28, so no gland estimate exists
TRAIN q1: pooled S of up to 3000 random label voxels per lesion, per class x phase (all depths).
Synthetic (syn): the same on ct_v2 / label_v2, plus the host image under the label (host_frac_lt_m20: host fat covered).
usage: python -m fieldca.calib.label_fill train OUT.json [NPROC]
       python -m fieldca.calib.label_fill syn OUT.json TRAIN.json RUN [RUN ...]"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from fieldca import site as _site

TUM = 28
PHASES = ('Non-contrast', 'Arterial', 'Venous')
NS = 3000


def band_mm():
    return 2.0 * float(json.loads(_site.inp('psf_train').read_text())['summary']['aorta|fat']['sigma_median'])


def lesion_ops(S, L, M, sp, band, rng, host=None):
    from scipy import ndimage as ndi
    din = ndi.distance_transform_edt(M, sampling=sp)
    deep = M & (din >= band)
    v = S[M]
    sh = ndi.binary_dilation(M, ndi.generate_binary_structure(3, 1)) & ~M
    r = dict(ml=float(M.sum() * np.prod(sp) / 1000), n=int(M.sum()), n_deep=int(deep.sum()),
             frac_lt_m20=float((v < -20).mean()), frac_lt_0=float((v < 0).mean()),
             shell_label0=float((L[sh] == 0).mean()) if sh.any() else None)
    if deep.sum() >= 20:
        dv = S[deep]
        r.update(frac_deep_lt_m20=float((dv < -20).mean()), frac_deep_lt_0=float((dv < 0).mean()),
                 deep_sample=[float(x) for x in rng.choice(dv, min(NS, dv.size), replace=False)])
    r['sample'] = [float(x) for x in rng.choice(v, min(NS, v.size), replace=False)]
    if host is not None:
        r['host_frac_lt_m20'] = float((host[M] < -20).mean())
        if deep.sum() >= 20: r['host_frac_deep_lt_m20'] = float((host[deep] < -20).mean())
    return r


def _crop(lab, sp, m_mm=10):
    z = np.argwhere(lab == TUM); m = np.ceil(m_mm / np.asarray(sp)).astype(int)
    lo = np.maximum(z.min(0) - m, 0); hi = np.minimum(z.max(0) + 1 + m, lab.shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def _train_case(item):
    from scipy import ndimage as ndi
    from fieldca.calib import lesion_signs as LS
    cid, ctp, lbp, comps, band = item
    try:
        ct, lab, sp = LS.load(ctp, lbp)
        sl = _crop(lab, sp)
        C, L = ct[sl].astype(np.float32), lab[sl]
        S = ndi.gaussian_filter(C, [1.0 / x for x in sp])
        cc, _ = ndi.label(L == TUM, np.ones((3, 3, 3)))
        rng = np.random.default_rng(0)
        return dict(case=cid, lesions=[dict(lesion_ops(S, L, cc == comp, sp, band, rng), comp=comp, cls=cls) for comp, cls in comps])
    except Exception as e:
        return dict(case=cid, error=repr(e))


def _syn_case(d):
    import nibabel as nib
    from scipy import ndimage as ndi
    d = Path(d)
    try:
        m = json.loads((d / 'meta_v2.json').read_text())
        img = nib.load(str(d / 'label_v2.nii.gz')); lab = np.asarray(img.dataobj).astype(np.int16); sp = tuple(float(x) for x in img.header.get_zooms()[:3])
        sl = _crop(lab, sp)
        C = np.asarray(nib.load(str(d / 'ct_v2.nii.gz')).dataobj)[sl].astype(np.float32)
        H = np.asarray(nib.load(m['host_ct']).dataobj)[sl].astype(np.float32)
        S = ndi.gaussian_filter(C, [1.0 / x for x in sp]); SH = ndi.gaussian_filter(H, [1.0 / x for x in sp])
        L = lab[sl]
        r = lesion_ops(S, L, L == TUM, sp, band_mm(), np.random.default_rng(0), host=SH)
        return dict(r, case=d.name, run=d.parent.parent.name, cls=m['slot']['att_class'], phase=m['slot']['phase'],
                    size_bin=m['slot'].get('size_bin'))
    except Exception as e:
        return dict(case=d.name, error=repr(e))


def boot(x, n=2000, seed=0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 3: return dict(n=int(len(x)), median=float(np.median(x)) if len(x) else None)
    b = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), axis=1)
    return dict(n=int(len(x)), median=float(np.median(x)), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                q5_q95=[float(np.percentile(x, 5)), float(np.percentile(x, 95))])


KEYS = ('frac_lt_m20', 'frac_lt_0', 'frac_lt_q1', 'frac_deep_lt_m20', 'frac_deep_lt_0', 'frac_deep_lt_q1', 'shell_label0')


def add_q1(L, q1):
    for l in L:
        t = q1.get('%s|%s' % (l['cls'], l['phase']))
        if t is None: continue
        l['q1_used'] = t
        if l.get('sample'): l['frac_lt_q1'] = float((np.asarray(l['sample']) < t).mean())
        if l.get('deep_sample'): l['frac_deep_lt_q1'] = float((np.asarray(l['deep_sample']) < t).mean())


def train(out, nproc=16):
    from fieldca.calib.attenuation import train_rows
    from fieldca.calib.targets_table import LABEL_ANOMALIES
    T = train_rows()
    MAN = {r['case_id']: r for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    by, ph = {}, {}
    for r in T['rows']:
        if r['case'] not in MAN or (r['case'], r['comp']) in LABEL_ANOMALIES or r['cls'] not in ('cyst', 'hypo', 'iso', 'hyper'): continue
        by.setdefault(r['case'], []).append((r['comp'], r['cls'])); ph[r['case']] = r['phase']
    band = band_mm()
    with Pool(nproc) as p:
        R = p.map(_train_case, [(c, MAN[c]['ct'], MAN[c]['label'], cs, band) for c, cs in sorted(by.items())], chunksize=1)
    L = [dict(l, case=r['case'], phase=ph[r['case']]) for r in R if 'error' not in r for l in r['lesions']]
    q1 = {}
    for cls in ('cyst', 'hypo', 'iso', 'hyper'):
        for p_ in PHASES:
            s = [x for l in L if l['cls'] == cls and l['phase'] == p_ for x in l['sample']]
            if len(s) >= 1000: q1['%s|%s' % (cls, p_)] = float(np.percentile(s, 1))
    add_q1(L, q1)
    cells = {}
    for cls in ('cyst', 'hypo', 'iso', 'hyper'):
        for p_ in PHASES:
            ll = [l for l in L if l['cls'] == cls and l['phase'] == p_]
            if ll: cells['%s|%s' % (cls, p_)] = {k: boot([l.get(k) for l in ll]) for k in KEYS}
    for p_ in PHASES:
        ll = [l for l in L if l['phase'] == p_ and l['cls'] != 'cyst']
        cells['solid|%s' % p_] = {k: boot([l.get(k) for l in ll]) for k in KEYS}
    for l in L: l.pop('sample', None); l.pop('deep_sample', None)
    res = dict(method=__doc__.split('usage')[0], band_mm=band, n_lesions=len(L), errors=[r['case'] for r in R if 'error' in r],
               tumour_q1=q1, cells=cells, lesions=L)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print('band_mm %.2f lesions %d errors %d' % (band, len(L), len(res['errors'])))
    print('tumour q1', {k: round(v, 1) for k, v in q1.items()})
    for c, v in cells.items():
        print('%-20s' % c, ' | '.join('%s %s' % (k, _f(v[k])) for k in KEYS))


def _f(b):
    if not b or b.get('median') is None: return '-'
    s = '%.3f' % b['median']
    if 'ci95' in b: s += ' [%.3f, %.3f] q5-q95 %.3f-%.3f n%d' % (*b['ci95'], *b['q5_q95'], b['n'])
    else: s += ' n%d' % b['n']
    return s


def syn(out, train_json, runs):
    tr = json.loads(Path(train_json).read_text())
    ds = [str(d) for r in runs for d in sorted(Path(r).glob('cases/S*')) if (d / 'ct_v2.nii.gz').exists()]
    with Pool(8) as p:
        R = p.map(_syn_case, ds, chunksize=1)
    L = [r for r in R if 'error' not in r]
    add_q1(L, tr['tumour_q1'])
    for l in L:
        c = tr['cells'].get('%s|%s' % (l['cls'], l['phase']))
        l['train'] = {k: c[k] for k in KEYS} if c else None
        l.pop('sample', None); l.pop('deep_sample', None)
    Path(out).write_text(json.dumps(dict(rows=L, errors=[r for r in R if 'error' in r]), indent=1))
    for l in L:
        t = (l['train'] or {}).get('frac_lt_q1') or {}
        print('%-22s %-5s %-12s ml %5.2f lt-20 %.3f lt0 %.3f deep lt-20 %s lt q1 %s (TRAIN %s) shell0 %s host fat under label %.3f' % (
            l['case'], l['cls'], l['phase'], l['ml'], l['frac_lt_m20'], l['frac_lt_0'], _v(l.get('frac_deep_lt_m20')),
            _v(l.get('frac_lt_q1')), _f(t), _v(l.get('shell_label0')), l['host_frac_lt_m20']))


def _v(x):
    return '-' if x is None else '%.3f' % x


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
    elif sys.argv[1] == 'syn':
        syn(sys.argv[2], sys.argv[3], sys.argv[4:])
