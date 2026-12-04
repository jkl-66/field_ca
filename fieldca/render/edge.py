"""synth_v8 edge model v2 (2026-11-29, lead decision): the lesion edge reproduces the REAL TRAIN tumour|pancreas edge measured
with the identical operator (psf_fit_v8.py: erf fit of the normalised profile across the label surface; TRAIN sigma 1.77 mm,
x0 -1.47 mm, i.e. real labels enclose the outer part of the infiltration gradient).
Physical model: image = (1 - o) * host + o * lesion, with lesion occupancy o(x) = Phi((x0_app - sd(x)) / sigma_app), sd = signed
distance to the label surface (mm, < 0 inside). o is an infiltration gradient convolved with the PSF (an erf along the surface
normal), monotone, > 0 on every mask voxel, and has a full Gaussian tail outside (no cap; ~0 beyond 3 mm by construction).
(sigma_app, x0_app) are calibrated by a sweep so that the SAME operator on the synthetic images returns the TRAIN values.
lesion L inside the mask = base - contrast + lam * DiffTumor deviation (base: host low-pass of parenchyma, fat / bright /
narrowed-lumen voxels in-painted from parenchyma; lam and contrast iteration exactly as compose_v4: core = mask voxels > 1.5 mm
deep, ring = pancreas 2-6 mm outside, median core == ring - delta_target). Outside the mask L is L of the nearest mask voxel.
Grain: host high-pass, replaced by matched correlated noise where the mask voxel was in-painted (as compose_v4).
Protected vessel labels (3, 5, 22, 26, 27) are never changed. Growth, labels, narrowing, delta targets, DiffTumor samples are
those of synth_v8 (re-composed from difftumor_candidate.npz; synth_v8.py imported, not edited).
Per-interface edge (lead decision 2026-11-29): the fat side has its own edge, calibrated the same way on the REAL TRAIN
tumour|fat edge. Interface type of a voxel = fat if (outside the mask) it is label 0 with host low-pass < -30 HU, or (inside)
its nearest outside voxel is, or the host voxel itself is fat (tumour infiltrating fat: in-mask fat, e.g. the perivascular
cuff, must not stay visible behind the soft pancreas-type edge); the type is smoothed over 1.5 mm and (sigma, x0) are blended with it, so o stays continuous.
Narrowed former lumen: its pre-lesion background is in-painted parenchyma (lead-accepted lumen-background fix).
CLI: scripts/synth.py edge SIGMA_PAN X0_PAN SIGMA_FAT X0_FAT OUT_RUN CASE_DIR [...]"""
import hashlib, json, shutil, sys, traceback
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from scipy.special import ndtr

from fieldca.place import params as _P
from fieldca.render import compose as _C


class S:   # namespace kept so compose_edge stays verbatim
    PANC, TUMOUR, VASC_PROTECT, _rsig = _P.PANC, _P.TUMOUR, _P.VASC_PROTECT, staticmethod(_C._rsig)

COMPOSE = 'edge_v8_real_tp_tf'


def compose_edge(ct, lab, tumor, vessel, sp, native, delta_target, edges, nar, sd_ratio_target=0.74):
    zz = np.argwhere(tumor); mm = np.ceil(25 / np.asarray(sp)).astype(int)
    lo = np.maximum(zz.min(0) - mm, 0); hi = np.minimum(zz.max(0) + 1 + mm, tumor.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    C, T, V, L, N, NR = ct[sl], tumor[sl], vessel[sl], lab[sl], native[sl], nar[sl]
    din, iin = ndi.distance_transform_edt(T, sampling=sp, return_indices=True)
    dout, iout = ndi.distance_transform_edt(~T, sampling=sp, return_indices=True)
    sd = np.where(T, -din, dout)
    c1 = ndi.gaussian_filter(C, [1.0 / x for x in sp], mode='nearest')
    fat_out = (~T) & (L == 0) & (c1 < -30)
    fat_in = T & (c1 < -30)            # host fat inside the mask = tumour infiltrating fat -> tumour|fat interface there too
    wf = ndi.gaussian_filter(np.where(T, fat_out[tuple(iin)] | fat_in, fat_out).astype(float), [1.5 / x for x in sp], mode='nearest')
    wf = np.maximum(wf, fat_in)       # an in-mask host-fat voxel always takes the fat edge (smoothing must not dilute it)
    (sp_, xp_), (sf_, xf_) = edges['pan'], edges['fat']
    sigma = (1 - wf) * sp_ + wf * sf_; x0 = (1 - wf) * xp_ + wf * xf_
    o = ndtr((x0 - sd) / sigma)
    o[V] = 0.0
    core = T & (din > 1.5)
    if core.sum() < 20: core = T.copy()
    ring = (~T) & (dout > 2) & (dout <= 6) & np.isin(L, S.PANC) & (C > -50) & (C < 250)
    if ring.sum() < 50: ring = (~T) & (dout > 2) & (dout <= 6) & (C > -20) & (C < 250)
    ring_hu = float(np.median(C[ring])); target_core = max(ring_hu - delta_target, 10.0)
    vol_mm3 = T.sum() * float(np.prod(sp))
    sig = [1.0 / sp[0], 1.0 / sp[1], (1.0 / sp[2]) if sp[2] <= 1.5 else 0.0]
    host_lp = ndi.gaussian_filter(C, sig, mode='nearest'); hp = C - host_lp
    thr = min(20.0, ring_hu - 25.0)
    bright = max(150.0, ring_hu + 60.0)
    s = S._rsig(hp[ring]); hpc = np.clip(hp, -4 * s, 4 * s)
    tissue = (T | np.isin(L, S.PANC)) & (host_lp > thr) & (host_lp < bright) & ~V & ~NR
    sb = [3.0 / x for x in sp]
    num = ndi.gaussian_filter(np.where(tissue, host_lp, 0.0), sb, mode='nearest')
    den = ndi.gaussian_filter(tissue.astype(float), sb, mode='nearest')
    fill = np.where(den > 1e-3, num / np.maximum(den, 1e-3), ring_hu)
    wt = np.clip(ndi.gaussian_filter(tissue.astype(float), [1.0 / x for x in sp], mode='nearest'), 0, 1)
    wt[NR] = 0.0
    wt[fat_in] = 0.0                   # host-fat voxels in the mask are not tissue: their high-pass (fat/tissue edge) is not kept
    base = np.where(T, np.where(tissue, wt * host_lp + (1 - wt) * fill, fill), host_lp)
    if NR.any():   # narrowed former lumen is lesion-replaced: its pre-lesion background is parenchyma, not contrast
        C = C.copy(); host_lp = host_lp.copy()
        C[NR] = fill[NR] + hpc[NR]; host_lp[NR] = fill[NR]; hp = C - host_lp
    rr = ring[:-1]
    rho = float(np.corrcoef(hp[:-1][rr], hp[1:][rr])[0, 1]) if rr.sum() > 50 else 0.25
    gs = float(np.sqrt(-1 / (4 * np.log(np.clip(rho, 0.02, 0.6))))) if rho > 0.02 else 0.0
    g = np.random.default_rng(int(abs(ring_hu * 1000)) % (2 ** 31)).standard_normal(C.shape)
    if gs > 0: g = ndi.gaussian_filter(g, [gs, gs, 0.0])
    g = g - ndi.gaussian_filter(g, sig, mode='nearest')
    k2 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float)[:, :, None]
    g *= S._rsig(ndi.convolve(hp, k2, mode='nearest')[ring]) / max(S._rsig(ndi.convolve(g, k2, mode='nearest')[T | ring]), 1e-6)
    # grain: host high-pass mixed with the lesion's grain (host grain where parenchyma, matched noise where in-painted)
    grain = np.where(T, (1 - o) * hp + o * (wt * hpc + (1 - wt) * g), hp)
    Nf = np.where(np.isfinite(N), N, C)
    cand_lp = ndi.gaussian_filter(Nf, sig, mode='nearest')
    dev = cand_lp - float(np.median(cand_lp[core]))
    near = tuple(iout)                                     # nearest mask voxel of every voxel (itself inside the mask)
    act = (o > 1e-4) & ~V
    ring_sd = float(np.std(C[ring]))
    best = None
    lams = (0.0, 0.25) if vol_mm3 >= 5000 else ((0.25, 0.5, 0.75, 1.0) if vol_mm3 < 2000 else (0.0, 0.25, 0.5))
    for lam in lams:
        contrast = float(np.median(base[core])) - target_core
        for _ in range(12):
            Lin = base - contrast + lam * dev
            Lx = np.where(T, Lin, Lin[near])
            out = C.copy()
            out[act] = (host_lp + o * (Lx - host_lp) + grain)[act]
            err = target_core - float(np.median(out[core]))
            if abs(err) < 1.0: break
            contrast -= err
        sdr = float(np.std(out[core])) / max(ring_sd, 1e-3)
        if best is None or abs(sdr - sd_ratio_target) < abs(best[0] - sd_ratio_target):
            best = (sdr, lam, contrast, out.copy())
    sdr, lam, contrast, out = best
    fat_core = T & (o >= 0.9) & (out < min(target_core - 4 * s, -10.0))   # only where the lesion fully occupies the voxel
    out[fat_core] = target_core + g[fat_core]
    final = ct.copy(); final[sl] = out
    lap = ndi.convolve(out, k2, mode='nearest')
    cal = dict(ring_HU=ring_hu, core_before=float(np.median(Nf[core])), core_after=float(np.median(out[core])),
               delta_before=ring_hu - float(np.median(Nf[core])), delta_after=ring_hu - float(np.median(out[core])),
               delta_target=delta_target, shift_HU=-contrast, refilled_fat_voxels=int(fat_core.sum()))
    qc = dict(grain_ratio=S._rsig(lap[core]) / S._rsig(lap[ring]), sd_ratio=sdr, lambda_difftumor=lam, edges=edges,
              fat_side_share_outer=float(wf[T & (din <= max(sp[0], sp[1]) * 1.01)].mean()), max_changed_dist_mm=float(dout[(np.rint(out) != np.rint(C)) & ~T].max()) if ((np.rint(out) != np.rint(C)) & ~T).any() else 0.0,
              inpainted_voxels=int((T & ~tissue).sum()), narrowed_inpainted=int(NR.sum()), highpass_sigma_HU=s,
              o_outer_voxel_median=float(np.median(o[T & (din <= max(sp[0], sp[1]) * 1.01)])))
    return final, cal, qc


def one(args):
    src, out_run, edges = args
    src = Path(src); d = Path(out_run) / 'cases' / src.name
    rec = dict(case_dir=str(d), source=str(src), status='RENDER_FAILED')
    try:
        d.mkdir(parents=True, exist_ok=False)
        for f in ('label_v2.nii.gz', 'meta_v2.json', 'narrowed.npz'):
            if (src / f).exists(): shutil.copyfile(src / f, d / f)
        meta = json.loads((src / 'meta_v2.json').read_text()); r0 = json.loads((src / 'render_v2.json').read_text())
        z = np.load(src / 'difftumor_candidate.npz')
        ctimg = nib.load(meta['host_ct']); ct = ctimg.get_fdata(dtype=np.float64)
        lab = np.asarray(nib.load(str(src / 'label_v2.nii.gz')).dataobj).astype(np.int16)
        tumor = lab == S.TUMOUR; vessel = np.isin(lab, S.VASC_PROTECT)
        sp = tuple(float(x) for x in np.linalg.norm(ctimg.affine[:3, :3], axis=0))
        nar = np.zeros(ct.shape, bool)
        if (src / 'narrowed.npz').exists():
            zn = np.load(src / 'narrowed.npz'); nar.flat[zn['idx']] = True
            assert tumor[nar].all()
        from nibabel.processing import resample_from_to
        native = resample_from_to(nib.Nifti1Image(z['cand'].astype(np.float32), z['cropaff']), (ctimg.shape, ctimg.affine),
                                  order=1, cval=np.nan).get_fdata(dtype=np.float64)
        final, rec['calibration'], rec['qc'] = compose_edge(ct, lab, tumor, vessel, sp, native,
                                                            r0['calibration']['delta_target'], edges, nar)
        final = np.rint(final)
        assert np.array_equal(final[vessel], np.rint(ct[vessel])), 'vessel changed'
        img = nib.Nifti1Image(final.astype(np.int16), ctimg.affine, ctimg.header.copy())
        img.set_data_dtype(np.int16); img.header.set_slope_inter(1.0, 0.0); nib.save(img, str(d / 'ct_v2.nii.gz'))
        h = hashlib.sha256(); h.update((d / 'ct_v2.nii.gz').read_bytes())
        rec.update(status='RENDERED', compose=COMPOSE, phase=r0.get('phase'), ct_v2_sha256=h.hexdigest(),
                   fat_inside_tumour_label=float((final[tumor] < -30).mean()), tumour_HU_median=float(np.median(final[tumor])),
                   narrowed_HU_median=float(np.median(final[nar])) if nar.any() else None,
                   delta_target_from=str(src / 'render_v2.json'))
    except Exception:
        rec['traceback'] = traceback.format_exc()
    (d / 'render_v2.json').write_text(json.dumps(rec, indent=1))
    return src.name, rec['status']
