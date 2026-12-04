"""Label <-> visible-extent check at the tumour-PANCREAS interface only (2026-11-29), REAL TRAIN vs synth_v8.
Why: qa_extent_v8.py normalises by a 2-4 mm ring that, for vessel-contact lesions, contains vessel/fat, so real vs synthetic
profiles are not comparable. Here every voxel is assigned to the interface type of its nearest voxel on the other side of the
label surface; only voxels whose opposite side is pancreatic parenchyma (labels 17-20) are used, on both sides.
Profile (final CT, same for real and synthetic): sd bins of 0.5 mm from -4 to +4 mm, normalised 0 = lesion core
(sd <= -3 mm, or <= -1.5 mm if too few), 1 = parenchyma at sd 2-4 mm. x50 = where the (monotone) profile crosses 0.5.
outer_ring = normalised value of the outermost mask voxels (sd in (-1, 0]) -> fraction of contrast present = 1 - value.
Synthetic only: host-subtracted fill per bin = median(host - final) / median(host - final in core), same voxel selection.
usage: qa_extent2_v8.py OUT.json RUN_DIR [RUN_DIR ...]"""
import importlib.util, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage

from fieldca import site as _site
PANC = (17, 18, 19, 20)
BINS = np.arange(-4.0, 4.01, 0.5)
XC = (BINS[:-1] + BINS[1:]) / 2


def x50(p):
    p = np.asarray(p, float); ok = np.isfinite(p)
    if ok.sum() < 8: return None
    return float(np.interp(0.5, np.maximum.accumulate(p[ok]), XC[ok]))


def one(item):
    kind, ctp, lbp, comp, hostp = item
    try:
        li = nib.load(lbp); lab = np.asarray(li.dataobj).astype(np.int16); sp = tuple(float(s) for s in li.header.get_zooms()[:3])
        ct = np.asarray(nib.load(ctp).dataobj).astype(np.float32)
        t = lab == 28
        if comp is not None:
            cc, _ = ndimage.label(t, np.ones((3, 3, 3))); t = cc == comp
        zz = np.argwhere(t); mm = np.ceil(10 / np.asarray(sp)).astype(int)
        lo = np.maximum(zz.min(0) - mm, 0); hi = np.minimum(zz.max(0) + 1 + mm, t.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        M, C, L = t[sl], ct[sl], lab[sl]
        din, iin = ndimage.distance_transform_edt(M, sampling=sp, return_indices=True)    # inside -> nearest outside voxel
        dout = ndimage.distance_transform_edt(~M, sampling=sp)
        sd = np.where(M, -din, dout)
        pan_out = np.isin(L, PANC) & ~M
        opp_pan = np.where(M, pan_out[tuple(iin)], pan_out)       # inside: nearest outside voxel is pancreas; outside: is pancreas
        core = M & (sd <= -3.0)
        if core.sum() < 20: core = M & (sd <= -1.5)
        sur = pan_out & (sd >= 2) & (sd <= 4)
        if core.sum() < 20 or sur.sum() < 30 or (opp_pan & M & (sd > -1)).sum() < 30:
            return dict(kind=kind, case=str(lbp), skipped='no pancreas interface')
        hc, hs = float(np.median(C[core])), float(np.median(C[sur]))
        if hs - hc < 8:
            return dict(kind=kind, case=str(lbp), skipped='contrast < 8 HU')
        prof, fill = [], []
        if hostp:
            H = np.asarray(nib.load(hostp).dataobj).astype(np.float32)[sl]; D = H - C; dc = float(np.median(D[core]))
        for a, b in zip(BINS[:-1], BINS[1:]):
            sel = opp_pan & (sd > a) & (sd <= b)
            prof.append(float((np.median(C[sel]) - hc) / (hs - hc)) if sel.sum() >= 10 else np.nan)
            if hostp:
                fill.append(float(np.median(D[sel]) / dc) if sel.sum() >= 10 and abs(dc) >= 1 else np.nan)
        ring = opp_pan & M & (sd > -1.0)
        r = dict(kind=kind, case=str(Path(lbp).parent.name), contrast=hs - hc, prof=prof, x50=x50(prof),
                 outer_ring=float((np.median(C[ring]) - hc) / (hs - hc)), n_ring=int(ring.sum()), z=sp[2],
                 ml=float(t.sum() * np.prod(sp) / 1000))
        if hostp:
            r['fill'] = fill; r['fill_outer_ring'] = float(np.median(D[ring]) / dc) if abs(dc) >= 1 else None
            r['fill_core_diff'] = dc
        return r
    except Exception as e:
        return dict(kind=kind, case=str(lbp), error=repr(e))


if __name__ == '__main__':
    out_f = Path(sys.argv[1])
    ph = lambda a: 'noncon' if a is None or a < 80 else ('weak' if a < 150 else 'enh')
    MAN = {r['case_id']: r for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    cal = [r for r in json.loads(_site.inp('lesion_calib').read_text()) if r['split'] == 'train' and ph(r.get('aorta_HU')) != 'noncon']
    items = [('real_dark_5_35ml', MAN[r['case']]['ct'], MAN[r['case']]['label'], r['comp'], None) for r in cal
             if 5 <= r['ml'] <= 35 and (r['delta'] or -99) >= 10 and r['n_vox'] >= 10]
    for run in sys.argv[2:]:
        for d in sorted(Path(run).glob('cases/S*')):
            if (d / 'ct_v2.nii.gz').exists():
                m = json.loads((d / 'meta_v2.json').read_text())
                items.append(('syn_v8', str(d / 'ct_v2.nii.gz'), str(d / 'label_v2.nii.gz'), None, m['host_ct']))
    with Pool(16) as pool:
        res = pool.map(one, items, chunksize=1)
    summ = {}
    rng = np.random.default_rng(0)
    for k in ('real_dark_5_35ml', 'syn_v8'):
        rs = [r for r in res if r.get('kind') == k and 'prof' in r]
        if not rs: continue
        P = np.array([r['prof'] for r in rs], float)
        xs = np.array([r['x50'] for r in rs if r['x50'] is not None]); orr = np.array([r['outer_ring'] for r in rs])
        s = dict(n=len(rs), n_skipped=sum(1 for r in res if r.get('kind') == k and 'skipped' in r),
                 n_error=sum(1 for r in res if r.get('kind') == k and 'error' in r),
                 mean_profile=[None if not np.isfinite(v) else round(float(v), 3) for v in np.nanmean(P, 0)],
                 x50_median=float(np.median(xs)), x50_q25_q75=[float(x) for x in np.percentile(xs, [25, 75])],
                 outer_ring_median=float(np.median(orr)), outer_ring_q25_q75=[float(x) for x in np.percentile(orr, [25, 75])],
                 contrast_median=float(np.median([r['contrast'] for r in rs])), z_median=float(np.median([r['z'] for r in rs])))
        if k == 'syn_v8':
            F = np.array([r['fill'] for r in rs], float)
            s['fill_mean'] = [None if not np.isfinite(v) else round(float(v), 3) for v in np.nanmean(F, 0)]
            fo = np.array([r['fill_outer_ring'] for r in rs if r.get('fill_outer_ring') is not None])
            s['fill_outer_ring_median'] = float(np.median(fo)); s['fill_outer_ring_q25_q75'] = [float(x) for x in np.percentile(fo, [25, 75])]
            s['frac_cases_outer_ring_fill_lt_0p2'] = float((fo < 0.2).mean())
        summ[k] = s
    if len(summ) == 2:
        for key, f in (('x50', lambda r: r['x50']), ('outer_ring', lambda r: r['outer_ring'])):
            a = np.array([f(r) for r in res if r.get('kind') == 'real_dark_5_35ml' and 'prof' in r and f(r) is not None])
            b = np.array([f(r) for r in res if r.get('kind') == 'syn_v8' and 'prof' in r and f(r) is not None])
            bt = [np.median(rng.choice(b, len(b))) - np.median(rng.choice(a, len(a))) for _ in range(2000)]
            summ[key + '_median_syn_minus_real'] = [float(np.median(b) - np.median(a))] + [float(x) for x in np.percentile(bt, [2.5, 97.5])]
    summ['bins_mm'] = [float(x) for x in XC]
    out_f.write_text(json.dumps(dict(summary=summ, cases=res), indent=1, default=lambda o: None))
    print(json.dumps(summ, indent=1))
