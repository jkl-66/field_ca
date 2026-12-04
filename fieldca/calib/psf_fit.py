"""Edge spread measured on REAL TRAIN CT (2026-11-29), for the synth_v8 fill fix.
Per case, the normalised HU profile across a label surface (0 = object interior, 1 = outside tissue at 2-4 mm; 0.5 mm bins in
signed distance sd, voxels selected by the label on the OTHER side of the surface, as qa_extent2_v8.py) is fitted with an
error function p(sd) = Phi((sd - x0) / sigma): sigma = edge spread (mm), x0 = where the visible 50 % edge lies relative to the
label surface (x0 < 0: label larger than the visible object). Three interfaces:
  tumour|pancreas  real dark lesions 5-35 ml (LESION_CALIB train, enhanced, delta >= 10): object 28, outside 17-20
  pancreas|fat     same cases: object 17-20, outside label 0 (fat ring median < -30 HU) -> scanner PSF at the pancreas
  aorta|fat        same cases: object 3, outside label 0 -> scanner PSF on a sharp anatomical edge
  tumour|fat       object 28, outside label 0 with fat ring (2-4 mm) median < -30 HU (added 2026-11-29 for the per-interface edge)
usage: psf_fit_v8.py OUT.json"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage
from scipy.optimize import curve_fit
from scipy.special import ndtr

from fieldca import site as _site
_MAN = None


def _man():
    global _MAN
    if _MAN is None:
        _MAN = {r['case_id']: r for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    return _MAN
PANC = (17, 18, 19, 20)
BINS = np.arange(-4.0, 4.01, 0.5); XC = (BINS[:-1] + BINS[1:]) / 2


IN_PLANE = 1e4        # distance sampling for the z axis that makes the signed distance in-plane (per axial slice)


def edge(C, L, obj, out_sel, sp, core_mm, need_fat=False, in_plane=False):
    """in_plane=True (added 2026-12-04, default off = unchanged): signed distance measured within each axial slice (z sampling
    IN_PLANE), i.e. the edge a reader sees on an axial image; slices without a lesion boundary drop out (distance > 4 mm)."""
    zz = np.argwhere(obj); mm = np.ceil(8 / np.asarray(sp)).astype(int)
    lo = np.maximum(zz.min(0) - mm, 0); hi = np.minimum(zz.max(0) + 1 + mm, obj.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    M, C, L, O = obj[sl], C[sl], L[sl], out_sel[sl]
    dsp = (sp[0], sp[1], IN_PLANE) if in_plane else sp
    din, iin = ndimage.distance_transform_edt(M, sampling=dsp, return_indices=True)
    dout = ndimage.distance_transform_edt(~M, sampling=dsp)
    sd = np.where(M, -din, dout)
    O = O & ~M
    opp = np.where(M, O[tuple(iin)], O)
    core = M & (sd <= -core_mm)
    sur = O & (sd >= 2) & (sd <= 4)
    if core.sum() < 20 or sur.sum() < 30: return None
    hc, hs = float(np.median(C[core])), float(np.median(C[sur]))
    if need_fat and hs > -30: return None
    if abs(hs - hc) < 8: return None
    prof = []
    for a, b in zip(BINS[:-1], BINS[1:]):
        s = opp & (sd > a) & (sd <= b)
        prof.append(float((np.median(C[s]) - hc) / (hs - hc)) if s.sum() >= 10 else np.nan)
    p = np.array(prof); ok = np.isfinite(p) & (XC >= -core_mm - 0.5)
    if ok.sum() < 8: return None
    try:
        (x0, sg), _ = curve_fit(lambda x, x0, s: ndtr((x - x0) / s), XC[ok], np.clip(p[ok], -0.5, 1.5), p0=(0.0, 1.0),
                                bounds=([-4, 0.2], [4, 5]))
    except Exception:
        return None
    rms = float(np.sqrt(np.mean((ndtr((XC[ok] - x0) / sg) - p[ok]) ** 2)))
    return dict(x0=float(x0), sigma=float(sg), rms=rms, contrast=hs - hc, prof=prof)


def one(item):
    cid, comp = item
    try:
        li = nib.load(_man()[cid]['label']); lab = np.asarray(li.dataobj).astype(np.int16)
        sp = tuple(float(s) for s in li.header.get_zooms()[:3])
        ct = np.asarray(nib.load(_man()[cid]['ct']).dataobj).astype(np.float32)
        t = lab == 28
        cc, _ = ndimage.label(t, np.ones((3, 3, 3))); t = cc == comp
        out = dict(case=cid, z=sp[2], xy=sp[0])
        out['tumour|pancreas'] = edge(ct, lab, t, np.isin(lab, PANC), sp, 3.0)
        out['tumour|fat'] = edge(ct, lab, t, lab == 0, sp, 3.0, need_fat=True)
        out['pancreas|fat'] = edge(ct, lab, np.isin(lab, PANC), lab == 0, sp, 2.0, need_fat=True)
        if (lab == 3).sum() > 1000:
            out['aorta|fat'] = edge(ct, lab, lab == 3, lab == 0, sp, 3.0, need_fat=True)
        return out
    except Exception as e:
        return dict(case=cid, error=repr(e))


if __name__ == '__main__':
    ph = lambda a: 'noncon' if a is None or a < 80 else ('weak' if a < 150 else 'enh')
    cal = [r for r in json.loads(_site.inp('lesion_calib').read_text()) if r['split'] == 'train' and ph(r.get('aorta_HU')) != 'noncon'
           and 5 <= r['ml'] <= 35 and (r['delta'] or -99) >= 10 and r['n_vox'] >= 10]
    with Pool(16) as pool:
        res = pool.map(one, [(r['case'], r['comp']) for r in cal], chunksize=1)
    summ = {}
    for k in ('tumour|pancreas', 'tumour|fat', 'pancreas|fat', 'aorta|fat'):
        f = [r[k] for r in res if r.get(k) and r[k]['rms'] < 0.2]
        if not f: continue
        s, x = np.array([v['sigma'] for v in f]), np.array([v['x0'] for v in f])
        thin = [r[k]['sigma'] for r in res if r.get(k) and r[k]['rms'] < 0.2 and r['z'] <= 1.5]
        thick = [r[k]['sigma'] for r in res if r.get(k) and r[k]['rms'] < 0.2 and r['z'] > 1.5]
        summ[k] = dict(n=len(f), n_all=sum(1 for r in res if r.get(k)), sigma_median=float(np.median(s)),
                       sigma_q25_q75=[float(v) for v in np.percentile(s, [25, 75])], x0_median=float(np.median(x)),
                       x0_q25_q75=[float(v) for v in np.percentile(x, [25, 75])],
                       sigma_median_thin_z_le_1p5=float(np.median(thin)) if thin else None, n_thin=len(thin),
                       sigma_median_thick=float(np.median(thick)) if thick else None, n_thick=len(thick))
    Path(sys.argv[1]).write_text(json.dumps(dict(summary=summ, cases=res), indent=1))
    print(json.dumps(summ, indent=1))
