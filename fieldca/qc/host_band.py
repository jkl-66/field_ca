"""Is the synthetic outside band dark because of the lesion or because of the HOST? Same voxel selection as qa_extent2_v8.py
(tumour|pancreas interface, 0.5 mm sd bins), but in HU relative to the parenchyma at 2-4 mm (no normalisation):
  real   : real TRAIN CT (lesion included)            -> HU(band) - HU(sur)
  host   : synthetic case, HOST CT under the synthetic label (no lesion) -> HU(band) - HU(sur)
  final  : synthetic case, rendered CT                 -> HU(band) - HU(sur)
usage: host_band_v8.py OUT.json RUN_DIR"""
import importlib.util, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage

from fieldca.qc import extent2 as QE
from fieldca import site as _site


def prof(ct, t, lab, sp):
    zz = np.argwhere(t); mm = np.ceil(10 / np.asarray(sp)).astype(int)
    lo = np.maximum(zz.min(0) - mm, 0); hi = np.minimum(zz.max(0) + 1 + mm, t.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    M, L = t[sl], lab[sl]
    din, iin = ndimage.distance_transform_edt(M, sampling=sp, return_indices=True)
    sd = np.where(M, -din, ndimage.distance_transform_edt(~M, sampling=sp))
    po = np.isin(L, QE.PANC) & ~M
    opp = np.where(M, po[tuple(iin)], po)
    sur = po & (sd >= 2) & (sd <= 4)
    if sur.sum() < 30: return None
    res = []
    for C in ct:
        C = C[sl]; hs = float(np.median(C[sur])); p = []
        for a, b in zip(QE.BINS[:-1], QE.BINS[1:]):
            s = opp & (sd > a) & (sd <= b)
            p.append(float(np.median(C[s]) - hs) if s.sum() >= 10 else np.nan)
        res.append(p)
    return res


def one(item):
    kind, ctp, lbp, comp, hostp = item
    try:
        li = nib.load(lbp); lab = np.asarray(li.dataobj).astype(np.int16); sp = tuple(float(s) for s in li.header.get_zooms()[:3])
        t = lab == 28
        if comp is not None:
            cc, _ = ndimage.label(t, np.ones((3, 3, 3))); t = cc == comp
        cts = [np.asarray(nib.load(ctp).dataobj).astype(np.float32)]
        if hostp: cts.append(np.asarray(nib.load(hostp).dataobj).astype(np.float32))
        r = prof(cts, t, lab, sp)
        return None if r is None else dict(kind=kind, final=r[0], host=r[1] if hostp else None)
    except Exception as e:
        return dict(kind=kind, error=repr(e))


if __name__ == '__main__':
    ph = lambda a: 'noncon' if a is None or a < 80 else ('weak' if a < 150 else 'enh')
    MAN = {r['case_id']: r for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    cal = [r for r in json.loads(_site.inp('lesion_calib').read_text()) if r['split'] == 'train' and ph(r.get('aorta_HU')) != 'noncon']
    items = [('real', MAN[r['case']]['ct'], MAN[r['case']]['label'], r['comp'], None) for r in cal
             if 5 <= r['ml'] <= 35 and (r['delta'] or -99) >= 10 and r['n_vox'] >= 10]
    for d in sorted(Path(sys.argv[2]).glob('cases/S*')):
        if (d / 'ct_v2.nii.gz').exists():
            m = json.loads((d / 'meta_v2.json').read_text())
            items.append(('syn', str(d / 'ct_v2.nii.gz'), str(d / 'label_v2.nii.gz'), None, m['host_ct']))
    with Pool(16) as pool:
        res = [r for r in pool.map(one, items, chunksize=1) if r and 'error' not in r]
    xc = (QE.BINS[:-1] + QE.BINS[1:]) / 2
    out = dict(bins_mm=xc.tolist())
    for k, f in (('real_final', lambda r: r['kind'] == 'real' and r['final']), ('syn_host', lambda r: r['kind'] == 'syn' and r['host']),
                 ('syn_final', lambda r: r['kind'] == 'syn' and r['final'])):
        P = np.array([(r['final'] if k != 'syn_host' else r['host']) for r in res if f(r)], float)
        out[k] = dict(n=len(P), median=[None if not np.isfinite(v) else round(float(v), 1) for v in np.nanmedian(P, 0)],
                      q25=[None if not np.isfinite(v) else round(float(v), 1) for v in np.nanpercentile(P, 25, 0)],
                      q75=[None if not np.isfinite(v) else round(float(v), 1) for v in np.nanpercentile(P, 75, 0)])
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    for k in ('real_final', 'syn_host', 'syn_final'):
        print(k, out[k]['n'], ' '.join('%.2f:%s' % (x, v) for x, v in zip(xc, out[k]['median'])))
