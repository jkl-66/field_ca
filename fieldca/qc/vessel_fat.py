"""Identical operators on REAL TRAIN lesions and synth_v8 cases (2026-11-29, lead items 3 and 4).
(3) tumour voxels next to a contrast-filled vessel lumen: label 28 voxels 26-adjacent to CA/SMA/vein (5, 26, 27) = shell 1, the
    next 26-layer = shell 2; reported as median HU(shell) - median HU(tumour core, > 1.5 mm deep), and the lumen median HU
    (vessel voxels 26-adjacent to the tumour). Only lesions whose adjacent lumen median >= 100 HU (contrast-filled) count.
    Synthetic: same operator, plus the narrowed former-lumen voxels alone.
(4) fat-in-label: share of label voxels < -30 HU (the render gate's operator). 'fat interface' = >= 10 % of the 0-2 mm outside
    shell is label 0 below -30 HU.
Real: LESION_CALIB split=train, enhanced phases, delta >= 10 HU, 5-35 ml (the qa_extent2 reference set).
usage: vessel_fat_ref_v8.py OUT.json [SYN_RUN_DIR ...]"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi

from fieldca import site as _site
VES = (5, 26, 27)
K = np.ones((3, 3, 3), bool)


def measure(ct, lab, t, sp, nar=None):
    zz = np.argwhere(t); mm = np.ceil(10 / np.asarray(sp)).astype(int)
    lo = np.maximum(zz.min(0) - mm, 0); hi = np.minimum(zz.max(0) + 1 + mm, t.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    T, C, L = t[sl], ct[sl], lab[sl]
    din = ndi.distance_transform_edt(T, sampling=sp); dout = ndi.distance_transform_edt(~T, sampling=sp)
    core = T & (din > 1.5)
    if core.sum() < 20: core = T
    hc = float(np.median(C[core]))
    V = np.isin(L, VES)
    s1 = T & ndi.binary_dilation(V, K)
    s2 = T & ndi.binary_dilation(V | s1, K) & ~s1
    lum = V & ndi.binary_dilation(T, K)
    r = dict(core_HU=hc, fat_share=float((C[T] < -30).mean()),
             fat_interface=float(((L == 0) & (C < -30) & (dout > 0) & (dout <= 2)).sum() / max(((dout > 0) & (dout <= 2)).sum(), 1)) >= 0.10)
    if s1.sum() >= 10 and lum.sum() >= 10:
        r.update(lumen_HU=float(np.median(C[lum])), shell1_minus_core=float(np.median(C[s1]) - hc), n_shell1=int(s1.sum()),
                 shell2_minus_core=float(np.median(C[s2]) - hc) if s2.sum() >= 10 else None,
                 lumen_minus_core=float(np.median(C[lum]) - hc))
    if nar is not None and nar[sl].any():
        r['narrowed_minus_core'] = float(np.median(C[nar[sl]]) - hc)
    return r


def one(item):
    kind, ctp, lbp, comp = item
    try:
        li = nib.load(lbp); lab = np.asarray(li.dataobj).astype(np.int16); sp = tuple(float(s) for s in li.header.get_zooms()[:3])
        ct = np.asarray(nib.load(ctp).dataobj).astype(np.float32)
        t = lab == 28; nar = None
        if comp is not None:
            cc, _ = ndi.label(t, K); t = cc == comp
        else:
            p = Path(lbp).parent / 'narrowed.npz'
            if p.exists():
                z = np.load(p); nar = np.zeros(t.shape, bool); nar.flat[z['idx']] = True
        return dict(kind=kind, case=str(Path(lbp).parent.name), **measure(ct, lab, t, sp, nar))
    except Exception as e:
        return dict(kind=kind, case=str(lbp), error=repr(e))


def q(x, p):
    x = [v for v in x if v is not None]
    return [round(float(v), 4) for v in np.percentile(x, p)] if x else None


if __name__ == '__main__':
    ph = lambda a: 'noncon' if a is None or a < 80 else ('weak' if a < 150 else 'enh')
    MAN = {r['case_id']: r for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    cal = [r for r in json.loads(_site.inp('lesion_calib').read_text()) if r['split'] == 'train' and ph(r.get('aorta_HU')) != 'noncon'
           and 5 <= r['ml'] <= 35 and (r['delta'] or -99) >= 10 and r['n_vox'] >= 10]
    items = [('real', MAN[r['case']]['ct'], MAN[r['case']]['label'], r['comp']) for r in cal]
    for run in sys.argv[2:]:
        items += [('syn:' + run, str(d / 'ct_v2.nii.gz'), str(d / 'label_v2.nii.gz'), None)
                  for d in sorted(Path(run).glob('cases/S*')) if (d / 'ct_v2.nii.gz').exists()]
    with Pool(16) as pool:
        res = pool.map(one, items, chunksize=1)
    P = [5, 25, 50, 75, 95]
    summ = {}
    for k in sorted({r['kind'] for r in res}):
        rs = [r for r in res if r['kind'] == k and 'error' not in r]
        ad = [r for r in rs if r.get('lumen_HU') is not None and r['lumen_HU'] >= 100]
        fi = [r for r in rs if r['fat_interface']]
        summ[k] = dict(n=len(rs), n_err=sum(1 for r in res if r['kind'] == k and 'error' in r), n_vessel_adjacent=len(ad),
                       shell1_minus_core_q5_25_50_75_95=q([r['shell1_minus_core'] for r in ad], P),
                       shell2_minus_core_q=q([r.get('shell2_minus_core') for r in ad], P),
                       lumen_minus_core_q=q([r['lumen_minus_core'] for r in ad], P),
                       shell1_fraction_of_lumen_step_q=q([r['shell1_minus_core'] / r['lumen_minus_core'] for r in ad if r['lumen_minus_core'] > 20], P),
                       narrowed_minus_core_q=q([r.get('narrowed_minus_core') for r in rs], P),
                       fat_share_all_q=q([r['fat_share'] for r in rs], P), n_fat_interface=len(fi),
                       fat_share_fat_interface_q=q([r['fat_share'] for r in fi], P))
    Path(sys.argv[1]).write_text(json.dumps(dict(summary=summ, cases=res), indent=1))
    print(json.dumps(summ, indent=1))
