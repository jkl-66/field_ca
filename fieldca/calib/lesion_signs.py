"""Per-lesion visibility signs on REAL TRAIN lesions and the same operators on tumour-free TRAIN pancreases (null).

Why: the attenuation classes (hypo / iso / hyper / cyst-like) are defined from the TRAIN delta distribution, and the iso
class needs the cut "|delta| below which a lesion is not separable from normal parenchyma by mean HU". That cut is the
spread of the SAME delta operator on lesion-free pancreas (pseudo-lesions in tumour-free official-TRAIN cases), not a
chosen number. The other signs (texture, edge, contour bulge, duct, atrophy) are measured on lesions and on the null so
that a sign is rendered only if TRAIN lesions show it beyond the null (fieldca.calib.attenuation).

Operators (all native grid, mm spacing from the header):
  lesion        26-connected component of label 28 (>= 3 voxels), numbered exactly as GEN_V5 lesion_calib.py (comp)
  ring          pancreas labels 17-20, 1 mm < d_out <= 5 mm  (lesion_calib.py);  delta = median(ring) - median(lesion)
  grain_ratio   robust sigma of the in-plane 5-point Laplacian on lesion core (d_in > 1.5 mm, else all) / on the ring
                (the compose_v4 / edge-render QC operator)
  sd_ratio      std(core) / std(ring)  (compose_v4 sd_ratio operator)
  edge_grad     median in-plane gradient magnitude (1 mm Gaussian) on the 1-voxel band either side of the lesion surface,
                divided by the median on the ring (1.0 = boundary no more visible than parenchyma)
  bulge         max over the lesion of D = EDT(pancreas U lesion U duct) / 90th percentile of D over gland voxels > 20 mm
                from the lesion (local gland thickness at the lesion relative to the rest of the same gland)
  duct_near     max duct diameter (2 x EDT of label 21) over duct voxels 5-40 mm from the lesion (dilated duct upstream)
  case level    gland_ml (17-21 + 28), tail_p90_mm (2 x p90 of D over label 20), duct_max_mm, edge fits with
                fieldca.calib.psf_fit.edge (tumour|pancreas, tumour|fat) and the scanner PSF on aorta|fat
Null (tumour-free TRAIN cases): K pseudo-lesions per case = ball of a volume drawn from the TRAIN lesion-volume quantiles
(seeded per case) centred on a random pancreas voxel, intersected with the pancreas; all lesion operators as above.
usage: python -m fieldca.calib.lesion_signs MODE(lesion|null) SHARD NSHARD OUT.json [NPROC] [K]
  lesion: inputs.panvasc_manifest real_train; null: tumour-free official-TRAIN cases from inputs.pants_metadata that have
  a label and CT under inputs.pants_labels / inputs.pants_images (no label is ever invented)."""
import json, sys, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi

from fieldca import site as _site
from fieldca.calib import psf_fit as PF

PANC = (17, 18, 19, 20); DUCT, TUM, AORTA = 21, 28, 3
K2 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float)[:, :, None]
S26 = np.ones((3, 3, 3), bool)


def rsig(x):
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else float('nan')


def med(x):
    return float(np.median(x)) if np.size(x) else None


def lesion_ops(C, L, m, sp, gland_D, gland, lap, grad):
    """All per-lesion operators on one crop. m = lesion mask; gland = pancreas U lesions U duct; D = EDT(gland)."""
    d_out = ndi.distance_transform_edt(~m, sampling=sp)
    d_in = ndi.distance_transform_edt(m, sampling=sp)
    ring = (d_out > 1.0) & (d_out <= 5.0) & np.isin(L, PANC)
    r = dict(n_ring=int(ring.sum()))
    hu = C[m]
    r['HU_med'] = float(np.median(hu))
    r['ring_HU'] = float(np.median(C[ring])) if ring.sum() >= 10 else None
    r['delta'] = (r['ring_HU'] - r['HU_med']) if r['ring_HU'] is not None else None
    core = m & (d_in > 1.5)
    if core.sum() < 20: core = m
    if ring.sum() >= 30:
        r['grain_ratio'] = rsig(lap[core]) / max(rsig(lap[ring]), 1e-6)
        r['sd_ratio'] = float(np.std(C[core])) / max(float(np.std(C[ring])), 1e-6)
        h = max(sp[0], sp[1]) * 1.01
        band = (m & (d_in <= h)) | (~m & (d_out <= h))
        r['edge_grad'] = float(np.median(grad[band])) / max(float(np.median(grad[ring])), 1e-6)
    far = gland & (d_out > 20.0)
    if far.sum() >= 50:
        r['bulge'] = float(gland_D[m].max()) / max(float(np.percentile(gland_D[far], 90)), 1e-6)
    duct = L == DUCT
    sel = duct & (d_out >= 5.0) & (d_out <= 40.0)
    if sel.any():
        dd = ndi.distance_transform_edt(duct, sampling=sp)
        r['duct_near_mm'] = 2.0 * float(dd[sel].max())
    else:
        r['duct_near_mm'] = 0.0
    r['max_inscribed_mm'] = float(d_in.max())
    return r


def case_arrays(ct, lab, sp, extra_gland=None):
    """Gland-bbox crop (+45 mm) with Laplacian, gradient and gland EDT, plus case-level gland descriptors."""
    gl = np.isin(lab, PANC + (DUCT, TUM))
    zz = np.argwhere(gl); mm = np.ceil(45 / np.asarray(sp)).astype(int)
    lo = np.maximum(zz.min(0) - mm, 0); hi = np.minimum(zz.max(0) + 1 + mm, lab.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    C = ct[sl].astype(np.float32); L = lab[sl]; G = gl[sl]
    lap = ndi.convolve(C, K2, mode='nearest')
    sm = ndi.gaussian_filter(C, [1.0 / sp[0], 1.0 / sp[1], 0.0], mode='nearest')
    gx, gy = np.gradient(sm, sp[0], sp[1], axis=(0, 1))
    grad = np.hypot(gx, gy)
    D = ndi.distance_transform_edt(G, sampling=sp)
    a = lab == AORTA
    case = dict(gland_ml=float(G.sum() * np.prod(sp) / 1000),
                aorta_HU=float(np.median(ct[a])) if a.sum() > 100 else None,               # HU phase check (host_phase operator)
                pancreas_HU=float(np.median(ct[np.isin(lab, PANC)])) if np.isin(lab, PANC).any() else None)
    tail = L == 20
    case['tail_p90_mm'] = 2.0 * float(np.percentile(D[tail], 90)) if tail.sum() >= 50 else None
    duct = L == DUCT
    case['duct_vox'] = int(duct.sum())
    case['duct_max_mm'] = 2.0 * float(ndi.distance_transform_edt(duct, sampling=sp).max()) if duct.any() else 0.0
    return sl, C, L, G, lap, grad, D, case


def psf_aorta(ct, lab, sp):
    if (lab == AORTA).sum() <= 1000: return None
    f = PF.edge(ct, lab, lab == AORTA, lab == 0, sp, 3.0, need_fat=True)
    return None if f is None else dict(sigma=f['sigma'], x0=f['x0'], rms=f['rms'])


def load(ctp, lbp):
    li = nib.load(str(lbp)); lab = np.asarray(li.dataobj).astype(np.int16)
    sp = tuple(float(s) for s in li.header.get_zooms()[:3])
    ct = np.asarray(nib.load(str(ctp)).dataobj).astype(np.float32)
    assert ct.shape == lab.shape, 'ct/label shape'
    return ct, lab, sp


def one_lesion_case(item):
    cid, ctp, lbp = item
    try:
        ct, lab, sp = load(ctp, lbp)
        sl, C, L, G, lap, grad, D, case = case_arrays(ct, lab, sp)
        case['psf_aorta'] = psf_aorta(ct, lab, sp)
        cc, n = ndi.label(L == TUM, S26)
        rows = []
        for i in range(1, n + 1):
            m = cc == i
            if m.sum() < 3: continue
            r = dict(case=cid, comp=i, ml=float(m.sum() * np.prod(sp) / 1000), z_mm=sp[2], xy_mm=sp[0])
            r.update(lesion_ops(C, L, m, sp, D, G, lap, grad))
            if m.sum() >= 30:
                for k, sel in (('tumour|pancreas', np.isin(L, PANC)), ('tumour|fat', L == 0)):
                    f = PF.edge(C, L, m, sel, sp, 3.0, need_fat=(k == 'tumour|fat'))
                    r['edge_' + k] = None if f is None else dict(sigma=f['sigma'], x0=f['x0'], rms=f['rms'], contrast=f['contrast'])
            rows.append(r)
        return cid, dict(status='OK', spacing=list(sp), case=case, lesions=rows)
    except Exception as e:
        return cid, dict(status='ERROR', error=repr(e))


def one_null_case(item):
    cid, ctp, lbp, vol_q, k = item
    try:
        ct, lab, sp = load(ctp, lbp)
        if (lab == TUM).any():
            return cid, dict(status='HAS_LESION_LABEL')
        sl, C, L, G, lap, grad, D, case = case_arrays(ct, lab, sp)
        case['psf_aorta'] = psf_aorta(ct, lab, sp)
        rng = np.random.default_rng(zlib.crc32(cid.encode()))
        pan = np.isin(L, PANC)
        dp = ndi.distance_transform_edt(pan, sampling=sp)
        rows = []
        for j in range(k):
            ml = float(np.interp(rng.uniform(5, 95), np.linspace(0, 100, len(vol_q)), vol_q))
            rad = (3 * ml * 1000 / (4 * np.pi)) ** (1 / 3)
            cand = np.argwhere(pan & (dp >= min(rad, 2.0)))
            if not len(cand): break
            c = cand[rng.integers(len(cand))] * np.asarray(sp)
            g = np.ogrid[tuple(slice(0, s) for s in L.shape)]
            m = (sum(((gi * s) - ci) ** 2 for gi, s, ci in zip(g, sp, c)) <= rad ** 2) & pan
            if m.sum() < 3: continue
            r = dict(case=cid, pseudo=j, ml_drawn=ml, ml=float(m.sum() * np.prod(sp) / 1000), z_mm=sp[2], xy_mm=sp[0])
            r.update(lesion_ops(C, L, m, sp, D, G, lap, grad))
            rows.append(r)
        return cid, dict(status='OK', spacing=list(sp), case=case, lesions=rows)
    except Exception as e:
        return cid, dict(status='ERROR', error=repr(e))


def items(mode, k):
    if mode == 'lesion':
        man = json.loads(_site.inp('panvasc_manifest').read_text())['real_train']
        return [(r['case_id'], r['ct'], r['label']) for r in man]
    from fieldca.io import pants_metadata as M
    rows = M.load(_site.inp('pants_metadata'))
    keep, _ = M.healthy_train_hosts(rows, _site.inp('pants_labels'), _site.inp('pants_images'))
    cal = [r for r in json.loads(_site.inp('lesion_calib').read_text()) if r.get('split') == 'train' and r.get('ml')]
    vol_q = [float(v) for v in np.percentile([r['ml'] for r in cal], np.linspace(0, 100, 21))]
    img, labd = _site.inp('pants_images'), _site.inp('pants_labels')
    return [(c, str(img / c / 'ct.nii.gz'), str(labd / c / 'combined_labels.nii.gz'), vol_q, k) for c in keep]


if __name__ == '__main__':
    mode, shard, nsh, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    nproc = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    k = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    it = items(mode, k)
    it = [x for i, x in enumerate(it) if i % nsh == shard]
    fn = one_lesion_case if mode == 'lesion' else one_null_case
    with Pool(nproc) as p:
        res = dict(p.imap_unordered(fn, it, chunksize=1))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(mode=mode, shard=shard, nshard=nsh, n=len(res),
                                   n_err=sum(v['status'] == 'ERROR' for v in res.values()), cases=res)))
    print(mode, shard, len(res), sum(v['status'] == 'ERROR' for v in res.values()))
