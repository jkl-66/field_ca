"""C7 render stage: frozen DiffTumor texture (identical sampler, seed and crop as C6) + the C6 edge-model composition with
the attenuation class settings and the vessel-interface correction.

Class settings (TRAIN, always class x HOST phase; render_settings() returns them with source/flags):
  intrinsic    FORWARD MODEL. The slot carries the intrinsic lesion value (fieldca.calib.lesion_targets: TRAIN core
               statistics of lesions with >= 20 voxels deeper than the 99 % depth of the measured TRAIN edge, i.e. cores
               unaffected by blur): delta_intr (ring - core) or, for cyst, core HU. The lesion field is set so that its
               intrinsic median equals that value (clamped to the TRAIN class x phase core-HU q5-q95 range); the edge
               model and the vessel PSF then set the image value. No contrast is solved to make a blurred core hit an
               image target (C6 / C7-v1 did, which drove tiny lesions to fat-like values).
               Voxel set (intrinsic_on, 2026-12-03): 'core' (default) = the TRAIN operator itself, the rendered median over
               the label voxels at depth >= D (lesion_targets.core_depth) equals the target; these voxels are unaffected
               by blur (o >= 0.99), so this is the intrinsic value, not an image target. Lesions with < MIN_CORE_VOX such
               voxels have no TRAIN-operator core and keep the previous rule, 'whole_label' = median of the intrinsic field
               over the whole label (re-measured on smoke v3b with the TRAIN operator, that rule missed the drawn value
               by -16 HU hypo Art, -3.9 iso Ven, -2 iso NC; scripts/realism_diag.py operators).
  sd_ratio     TRAIN class x phase median of the lesion_signs sd_ratio operator (C6: 0.74 for every lesion; fallback, flagged)
  texture      cyst: no DiffTumor deviation (lambda 0: simple fluid is homogeneous); others: C6 lambda grid
  edge         ONE edge model for every class and phase: the C6 edge (pancreas side sigma 2.1 / x0 -1.6 mm = TRAIN erf fit
               of visible lesions sigma 1.77 / x0 -1.47 mm, inputs.psf_train tumour|pancreas n 92, + the C6
               apparent-minus-measured offset; fat side 0.6 / +0.5 mm). Label-to-image offset + PSF is a property of
               annotation and scanner, not of attenuation; class x phase fits (iso: n 10, low SNR) are descriptors only.
  PSF          vessel spill sigma from the host's own aorta|fat fit, fallback TRAIN healthy median of the host phase.
Vessel interface (C6 error E5, SMA shell too dark): C6 computed the lesion occupancy o from the distance to the lesion mask
only, so lesion voxels touching a vessel were 'edge' voxels and kept up to ~10-30 % host fat (the perivascular fat sheath).
C7 measures the distance for o against lesion U vessel (a vessel wall is not a lesion boundary: real tumour abuts the wall),
vessels stay byte-identical (protected), and the vessel's own blur into the lesion is restored with the host's measured
PSF: spill s = Gaussian(sigma_psf) * 1_vessel, lesion voxel = (1 - s) * lesion + s * vessel HU; sigma_psf = psf_fit.edge on
the host's aorta|fat interface (physics: the same scanner PSF blurs every edge), fallback the TRAIN median.
Everything else (in-painting of fat / bright / lumen voxels, grain, contrast iteration, fat_core refill) is compose_edge."""
import hashlib, json, sys, traceback
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from scipy.special import ndtr

from fieldca import site as _site
from fieldca.place import params as P
from fieldca.render import compose as _C
from fieldca.render import edge as E
from fieldca.calib import psf_fit as PF

C6_EDGES = dict(pan=(2.1, -1.6), fat=(0.6, 0.5))
C6_OFFSET = (2.1 - 1.77, -1.6 - (-1.47))        # apparent - measured on TRAIN hypo (PSF_FIT_TRAIN tumour|pancreas)
# v3 fat side (visual QC 2026-12-04): C6's 0.6 / +0.5 mm was a fix_edge grid choice, not TRAIN, and 0.6 mm is below the scanner
# PSF (TRAIN aorta|fat sigma 1.16 mm, n 14) -> voxel staircase where the lesion replaced fat. Calibrated with
# fieldca.calib.fat_edge_cal: rendered tumour|fat edge measured with the TRAIN operator (psf_fit.edge, in-plane) against REAL
# TRAIN tumour|fat (VISQC_TARGETS: width 10-90 3.64 [3.38, 4.05] mm, x0 -0.05 [-0.30, 0.19], n 93); grid sigma_f >= PSF floor;
# chosen 1.8 / -0.4 mm (synthetic n 3: width 4.40, x0 0.03; the width stays above the TRAIN CI at every sigma_f >= floor, flagged)
V3_EDGES = dict(pan=C6_EDGES['pan'], fat=(1.8, -0.4))
COMPOSE = 'c7_edge_class_vessel_inside'


def render_settings(cls, att, phase):
    """Render settings of one attenuation class IN THE HOST PHASE.
    sd_ratio   TRAIN class x phase median (n >= 10), else C6 0.74 (flagged in the record)
    edge       the single C6 edge model for every class and phase; the class x phase TRAIN edge fit is recorded as a
               descriptor (edge_fit_descriptor), never used."""
    a = att['classes'][cls]['by_phase'][phase]
    s = dict(phase=phase, lams=(0.0,) if cls == 'cyst' else None, flags=[])
    if (a['sd_ratio']['n'] or 0) >= 10:
        s['sd_ratio_target'] = a['sd_ratio']['median']; s['sd_ratio_source'] = 'TRAIN %s x %s median (n=%d)' % (cls, phase, a['sd_ratio']['n'])
    else:
        s['sd_ratio_target'] = 0.74; s['sd_ratio_source'] = 'C6 0.74'; s['flags'].append('sd_ratio_C6_fallback')
    s['edges'] = V3_EDGES
    s['edge_source'] = ('pancreas side: C6 edge model (TRAIN visible-lesion erf fit 1.77 / -1.47 mm + C6 offset); fat side: '
                        'fat_edge_cal v3 (TRAIN tumour|fat, PSF floor); every class and phase')
    ef = a['edge_fit']
    s['edge_fit_descriptor'] = dict(n=ef['n'], sigma=(ef.get('sigma') or {}).get('median'), x0=(ef.get('x0') or {}).get('median'))
    return s


def host_psf(ct, lab, sp, att, phase):
    f = PF.edge(ct, lab, lab == P.AORTA, lab == 0, sp, 3.0, need_fat=True) if (lab == P.AORTA).sum() > 1000 else None
    if f is not None and f['rms'] < 0.2:
        return float(f['sigma']), 'host aorta|fat fit'
    return float(att['psf_aorta_sigma'][phase]['healthy']['median']), 'TRAIN healthy %s median' % phase


def compose_c7(ct, lab, tumor, vessel, sp, native, delta_target, edges, nar, sd_ratio_target=0.74, lams=None,
               core_target=None, psf_sigma=None, core_range=None, field_u=None, field_a=0.0, intrinsic_on='core', core_depth_mm=None,
               image_target=None, image_stat='delta', p5=None, factor=None):
    """compose_edge (fieldca.render.edge) with: o from the distance to lesion U vessel; optional fixed lambda grid; optional
    absolute core target (cyst); vessel PSF spill. Lines identical to compose_edge are not re-commented."""
    zz = np.argwhere(tumor); mm = np.ceil(25 / np.asarray(sp)).astype(int)
    lo = np.maximum(zz.min(0) - mm, 0); hi = np.minimum(zz.max(0) + 1 + mm, tumor.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    C, T, V, L, N, NR = ct[sl], tumor[sl], vessel[sl], lab[sl], native[sl], nar[sl]
    din, iin = ndi.distance_transform_edt(T, sampling=sp, return_indices=True)
    dout, iout = ndi.distance_transform_edt(~T, sampling=sp, return_indices=True)
    TV = T | V                                                         # C7: the vessel wall is not a lesion boundary
    din_v = ndi.distance_transform_edt(TV, sampling=sp)
    sd = np.where(T, -din_v, dout)      # inside: depth ignoring vessel walls; outside: distance to the lesion (as C6)
    c1 = ndi.gaussian_filter(C, [1.0 / x for x in sp], mode='nearest')
    fat_out = (~T) & (L == 0) & (c1 < -30)
    fat_in = T & (c1 < -30)
    wf = ndi.gaussian_filter(np.where(T, fat_out[tuple(iin)] | fat_in, fat_out).astype(float), [1.5 / x for x in sp], mode='nearest')
    wf = np.maximum(wf, fat_in)
    (sp_, xp_), (sf_, xf_) = edges['pan'], edges['fat']
    sigma = (1 - wf) * sp_ + wf * sf_; x0 = (1 - wf) * xp_ + wf * xf_
    o = ndtr((x0 - sd) / sigma)
    o[V] = 0.0
    core = T & (din > 1.5)
    if core.sum() < 20: core = T.copy()
    ring = (~T) & (dout > 2) & (dout <= 6) & np.isin(L, P.PANC) & (C > -50) & (C < 250)
    if ring.sum() < 50: ring = (~T) & (dout > 2) & (dout <= 6) & (C > -20) & (C < 250)
    ring_hu = float(np.median(C[ring]))
    intr_raw = float(core_target) if core_target is not None else ring_hu - float(delta_target)
    target_core = intr_raw if core_range is None else float(np.clip(intr_raw, core_range[0], core_range[1]))
    vol_mm3 = T.sum() * float(np.prod(sp))
    sig = [1.0 / sp[0], 1.0 / sp[1], (1.0 / sp[2]) if sp[2] <= 1.5 else 0.0]
    host_lp = ndi.gaussian_filter(C, sig, mode='nearest'); hp = C - host_lp
    thr = min(20.0, ring_hu - 25.0)
    bright = max(150.0, ring_hu + 60.0)
    s = _C._rsig(hp[ring]); hpc = np.clip(hp, -4 * s, 4 * s)
    tissue = (T | np.isin(L, P.PANC)) & (host_lp > thr) & (host_lp < bright) & ~V & ~NR
    sb = [3.0 / x for x in sp]
    num = ndi.gaussian_filter(np.where(tissue, host_lp, 0.0), sb, mode='nearest')
    den = ndi.gaussian_filter(tissue.astype(float), sb, mode='nearest')
    fill = np.where(den > 1e-3, num / np.maximum(den, 1e-3), ring_hu)
    wt = np.clip(ndi.gaussian_filter(tissue.astype(float), [1.0 / x for x in sp], mode='nearest'), 0, 1)
    wt[NR] = 0.0
    wt[fat_in] = 0.0
    base = np.where(T, np.where(tissue, wt * host_lp + (1 - wt) * fill, fill), host_lp)
    if NR.any():
        C = C.copy(); host_lp = host_lp.copy()
        C[NR] = fill[NR] + hpc[NR]; host_lp[NR] = fill[NR]; hp = C - host_lp
    rr = ring[:-1]
    rho = float(np.corrcoef(hp[:-1][rr], hp[1:][rr])[0, 1]) if rr.sum() > 50 else 0.25
    gs = float(np.sqrt(-1 / (4 * np.log(np.clip(rho, 0.02, 0.6))))) if rho > 0.02 else 0.0
    g = np.random.default_rng(int(abs(ring_hu * 1000)) % (2 ** 31)).standard_normal(C.shape)
    if gs > 0: g = ndi.gaussian_filter(g, [gs, gs, 0.0])
    g = g - ndi.gaussian_filter(g, sig, mode='nearest')
    k2 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float)[:, :, None]
    g *= _C._rsig(ndi.convolve(hp, k2, mode='nearest')[ring]) / max(_C._rsig(ndi.convolve(g, k2, mode='nearest')[T | ring]), 1e-6)
    # stage C (2026-12-05, label = image extent): every label voxel is tumour tissue. Label voxels whose host low-pass lies below
    # the tissue threshold (host fat, fat partial volume, unlabelled fluid) take the in-painting path of the narrowed voxels:
    # background = fill, grain = the synthetic grain g, full lesion occupancy (o = 1). Partial volume with the fat outside is
    # then only the edge model outside the label (o at sd > 0). Before this, base = fill there but o < 1 within ~3 mm of the
    # fat side and the field term U (fill - host_lp) used the fat value: pilot_c S0006 host fat rendered -3..41 HU inside
    # a 70 HU lesion, S0000 overshot (101 vs 77 HU).
    low_in = (T & ~V & ~NR & (host_lp <= thr)) if P.LOW_HOST_INPAINT else np.zeros_like(T)
    if low_in.any():
        C = C.copy(); host_lp = host_lp.copy()
        C[low_in] = fill[low_in] + g[low_in]; host_lp[low_in] = fill[low_in]; hp = C - host_lp
        o = o.copy(); o[low_in] = 1.0
        wt = wt.copy(); wt[low_in] = 0.0
    if factor is not None and field_u is not None:   # factorised texture (interior_field.factorised_grain, stage B2)
        from fieldca.gen import interior_field as _IF
        hpc = _IF.factorised_grain(hpc, field_u[sl].astype(np.float64), sp, factor[0], factor[1])
    if p5 is not None and field_u is not None:     # P5 (fieldca.gen.interior_field.p5_grain): grain carried by u
        from fieldca.gen import interior_field as _IF
        U5 = field_u[sl].astype(np.float64)
        hpc = _IF.p5_grain(hpc, U5, ring, sp, p5['beta'], p5['ell']); g = _IF.p5_grain(g, U5, ring, sp, p5['beta'], p5['ell'])
    grain = np.where(T, (1 - o) * hp + o * (wt * hpc + (1 - wt) * g), hp)
    Nf = np.where(np.isfinite(N), N, C)
    if field_u is not None:     # interior='field' (fieldca.gen.interior_field): homogenisation by the tumour density u
        U = field_u[sl].astype(np.float64)
        cand_lp = ndi.gaussian_filter(U * (fill - host_lp) + float(field_a) * U, sig, mode='nearest')
    else:
        cand_lp = ndi.gaussian_filter(Nf, sig, mode='nearest')
    dev = cand_lp - float(np.median(cand_lp[core]))
    near = tuple(iout)
    act = (o > 1e-4) & ~V
    # C7 vessel spill (PSF of this scan) into lesion voxels
    spill = np.zeros(C.shape)
    vhu = None
    if psf_sigma and V.any():
        vnear = V & (dout <= 5.0)
        if vnear.sum() >= 10:
            vhu = float(np.median(C[vnear]))
            spill = ndi.gaussian_filter(V.astype(float), [psf_sigma / x for x in sp], mode='nearest')
            spill[~T] = 0.0
    ring_sd = float(np.std(C[ring]))
    coreD = None
    if intrinsic_on == 'core':
        from fieldca.calib.lesion_targets import MIN_CORE_VOX, core_depth
        Dm = core_depth_mm if core_depth_mm is not None else core_depth(_site.inp('psf_train'))['depth_mm']
        cd_ = T & (din >= Dm)
        coreD = cd_ if cd_.sum() >= MIN_CORE_VOX else None      # no TRAIN-operator core: whole-label median (as before)
    ring_img = (~T) & (dout > 1.0) & (dout <= 5.0) & np.isin(L, P.PANC)     # lesion_calib / lesion_signs class operator

    def _render(contrast, lam):
        Lin = base - contrast + lam * dev
        Lx = np.where(T, Lin, Lin[near])
        out = C.copy()
        out[act] = (host_lp + o * (Lx - host_lp) + grain)[act]
        if vhu is not None:
            out[T] = (1 - spill[T]) * out[T] + spill[T] * vhu
        return out, Lin

    def _img_stat(out):
        hu = float(np.median(out[T]))
        if image_stat == 'HU_med': return hu
        return float(np.median(out[ring_img])) - hu if ring_img.sum() >= 10 else None

    best = None
    img_rec = None
    if lams is None:
        lams = (0.0, 0.25) if vol_mm3 >= 5000 else ((0.25, 0.5, 0.75, 1.0) if vol_mm3 < 2000 else (0.0, 0.25, 0.5))
    for lam in lams:
        # forward model: the intrinsic lesion field (o = 1) has median target_core over the lesion; blur sets the image
        contrast = float(np.median(base[T] + lam * dev[T])) - target_core
        Lin = base - contrast + lam * dev
        Lx = np.where(T, Lin, Lin[near])
        out = C.copy()
        out[act] = (host_lp + o * (Lx - host_lp) + grain)[act]
        if vhu is not None:
            out[T] = (1 - spill[T]) * out[T] + spill[T] * vhu
        if coreD is not None:
            # same operator as the TRAIN intrinsic (fieldca.calib.lesion_targets): median of the rendered image over the
            # label voxels at depth >= D equals target_core. out is linear in the contrast there with slope -o (1 - spill).
            gain = o[coreD] * (1 - spill[coreD]) if vhu is not None else o[coreD]
            gain = max(float(np.mean(gain)), 1e-3)
            for _ in range(3):
                err = float(np.median(out[coreD])) - target_core
                if abs(err) < 0.25: break
                contrast += err / gain
                Lin = base - contrast + lam * dev
                Lx = np.where(T, Lin, Lin[near])
                out = C.copy()
                out[act] = (host_lp + o * (Lx - host_lp) + grain)[act]
                if vhu is not None:
                    out[T] = (1 - spill[T]) * out[T] + spill[T] * vhu
        rec_i = None
        if image_target is not None and _img_stat(out) is not None:
            # IMAGE target (plan_c7 image_draw): solve the contrast so that the class-operator statistic of the rendered
            # image equals the TRAIN draw; the intrinsic (whole-label median of the intrinsic field) stays inside the TRAIN
            # class x phase core-HU q5-q95 range (core_range), else clamped and recorded (QC then fails image_target_ok)
            M = float(np.median(base[T] + lam * dev[T]))
            cmin, cmax = (M - core_range[1], M - core_range[0]) if core_range is not None else (-1e4, 1e4)
            sgn = 1.0 if image_stat == 'delta' else -1.0               # d stat / d contrast
            c0, f0 = contrast, _img_stat(out) - float(image_target)
            g0 = max(float(np.median(o[T])), 0.05)
            c1 = float(np.clip(c0 - f0 / (sgn * g0), cmin, cmax))
            for _ in range(8):
                out, Lin = _render(c1, lam); f1 = _img_stat(out) - float(image_target)
                if abs(f1) < 0.25 or c1 == c0: break
                sl_ = (f1 - f0) / (c1 - c0) if abs(c1 - c0) > 1e-6 else sgn * g0
                if not np.isfinite(sl_) or abs(sl_) < 1e-3: sl_ = sgn * g0
                c0, f0 = c1, f1
                c1 = float(np.clip(c1 - f1 / sl_, cmin, cmax))
            contrast = c1
            out, Lin = _render(contrast, lam)
            ach_i = _img_stat(out)
            rec_i = dict(image_target=float(image_target), image_stat=image_stat, image_achieved=ach_i,
                         image_target_reached=bool(abs(ach_i - float(image_target)) <= 1.0),
                         image_contrast_clamped=bool(contrast in (cmin, cmax)), intrinsic_implied_HU=float(M - contrast))
        sdr = float(np.std(out[core])) / max(ring_sd, 1e-3)
        if best is None or abs(sdr - sd_ratio_target) < abs(best[0] - sd_ratio_target):
            img_rec = rec_i
            # achieved intrinsic with the operator the target was set on: TRAIN core operator (image at depth >= D) when
            # the lesion has such a core, else the median of the intrinsic field over the label (previous rule)
            ach = float(np.median(out[coreD])) if coreD is not None else float(np.median(Lin[T]))
            best = (sdr, lam, contrast, out.copy(), ach)
    sdr, lam, contrast, out, intr_achieved = best
    fat_core = T & (o >= 0.9) & (out < min(target_core - 4 * s, -10.0))
    if core_target is None or core_target > -10.0 + 4 * s:
        out[fat_core] = target_core + g[fat_core]
    final = ct.copy(); final[sl] = out
    lap = ndi.convolve(out, k2, mode='nearest')
    cal = dict(ring_HU=ring_hu, core_before=float(np.median(Nf[core])), core_after=float(np.median(out[core])),
               delta_before=ring_hu - float(np.median(Nf[core])), delta_after=ring_hu - float(np.median(out[core])),
               delta_target=(ring_hu - target_core) if core_target is not None else delta_target, core_target=core_target,
               shift_HU=-contrast, refilled_fat_voxels=int(fat_core.sum()),
               intrinsic_raw_HU=intr_raw, intrinsic_target_HU=target_core, intrinsic_clamped=bool(target_core != intr_raw),
               image=img_rec,
               intrinsic_on=('core_depth_D' if coreD is not None else 'whole_label'), intrinsic_core_vox=int(coreD.sum()) if coreD is not None else 0,
               intrinsic_core_image_HU=float(np.median(out[coreD])) if coreD is not None else None,
               intrinsic_range_HU=list(core_range) if core_range is not None else None, intrinsic_achieved_HU=intr_achieved,
               o_core_median=float(np.median(o[core])))
    edge_band = T & (din <= max(sp[0], sp[1]) * 1.01)
    oprof = occupancy_profile(o, T, V, L, din, iin, dout, sp)
    qc = dict(grain_ratio=_C._rsig(lap[core]) / _C._rsig(lap[ring]), sd_ratio=sdr, sd_ratio_target=sd_ratio_target, lambda_difftumor=lam,
              edges=edges, fat_side_share_outer=float(wf[edge_band].mean()),
              max_changed_dist_mm=float(dout[(np.rint(out) != np.rint(C)) & ~T].max()) if ((np.rint(out) != np.rint(C)) & ~T).any() else 0.0,
              inpainted_voxels=int((T & ~tissue).sum()), narrowed_inpainted=int(NR.sum()), highpass_sigma_HU=s,
              low_host_inpainted=int(low_in.sum()),
              o_outer_voxel_median=float(np.median(o[edge_band])), o_min_in_mask=float(o[T].min()),
              psf_sigma_mm=psf_sigma, vessel_HU=vhu, spill_max=float(spill.max()), occupancy_profile=oprof)
    return final, cal, qc


EXTENT_BINS = np.arange(-4.0, 4.01, 0.5)          # fieldca.qc.extent2 bins (same operator as the TRAIN reference)


def outer_depth(sp):
    """Depth of the outermost label voxel layer: in-plane face neighbours of the outside (the C6 edge_band rule). extent2
    defines the outer ring as sd in (-1, 0] mm, which is that same layer for in-plane spacing < 1 mm (every TRAIN
    reference case: a ring needs >= 30 voxels) but is EMPTY for spacing >= 1 mm (first inside voxel centre at sd = -1.0)."""
    return max(float(sp[0]), float(sp[1])) * 1.01


def occupancy_profile(o, T, V, L, din, iin, dout, sp):
    """The render's own intensity field: lesion occupancy o (image = host_lowpass + o * (lesion - host_lowpass) + grain;
    o already contains the edge blur, no PSF is applied after it), i.e. the fraction of the lesion's intended contrast
    present at each voxel. Binned like fieldca.qc.extent2 bins the image: signed distance to the LABEL surface, 0.5 mm
    bins from -4 to +4 mm. Not re-normalised by the core: for the 5-35 ml lesions of the TRAIN reference o in the core
    is ~1, so o equals extent2's core-normalised fill; for tiny lesions the core never reaches full contrast (blur),
    and dividing by it would inflate the outside tail without any change to the label-to-edge relation. o_core is
    recorded. Voxel selection: tumour-pancreas interface when it has >= 30 outer-ring voxels (the extent2 rule), else
    every interface except lesion-vessel (a vessel wall is not a lesion boundary; o = 0 inside vessels by construction).
    o is noise-free, so every non-empty bin is used. Used by qc_c7 for iso lesions and lesions without a pancreas
    interface."""
    sdl = np.where(T, -din, dout)
    pan_out = np.isin(L, P.PANC) & ~T
    opp_pan = np.where(T, pan_out[tuple(iin)], pan_out)
    opp_ves = np.where(T, V[tuple(iin)], V)
    outer = T & (din <= outer_depth(sp))
    if (opp_pan & outer).sum() >= 30:
        sel, kind = opp_pan, 'pancreas_interface'
    else:
        sel, kind = ~opp_ves, 'all_but_vessel'
    core = T & (sdl <= -3.0)
    if core.sum() < 20: core = T & (sdl <= -1.5)
    if core.sum() < 20: core = T & (sdl <= np.median(sdl[T]))
    prof = []
    for a, b in zip(EXTENT_BINS[:-1], EXTENT_BINS[1:]):
        m = sel & (sdl > a) & (sdl <= b)
        prof.append(float(np.median(o[m])) if m.any() else None)
    ring = sel & outer
    return dict(selection=kind, bins_mm=[float(x) for x in (EXTENT_BINS[:-1] + EXTENT_BINS[1:]) / 2], fill=prof,
                fill_outer_ring=float(np.median(o[ring])) if ring.any() else None, n_ring=int(ring.sum()),
                o_core=float(np.median(o[core])), n_core=int(core.sum()))


class DiffTumorSampler:
    """The C6 render-stage DiffTumor sampler (fieldca.render.difftumor.render_cases), same weights, DDIM 50, seed
    sha256('synth_v2|' + case_dir_name), 96 mm crop; returns the candidate in the crop and its affine."""

    def __init__(self, device='cuda'):
        import importlib, torch
        from fieldca.render import difftumor_assets as helper
        helper.verify_source_and_assets()
        sys.path.insert(0, str(helper.SOURCE))
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
        dm = importlib.import_module('ldm.ddpm.diffusion'); ddim = importlib.import_module('ldm.ddpm.ddim')
        net = dm.Unet3D(dim=24, dim_mults=(1, 2, 4, 8), channels=17, out_dim=8).float().to(device)
        self.cpu_path = not helper.is_cuda(device)      # CUDA: unchanged code path; else redirect DiffTumor's hard-coded .cuda()
        if self.cpu_path:
            with helper.build_on(device, dm.VQGAN):
                self.diffusion = dm.GaussianDiffusion(net, image_size=24, num_frames=24, channels=17, timesteps=200, loss_type='l1',
                                                      vqgan_ckpt=str(helper.AE), device=device).float().to(device)
        else:
            self.diffusion = dm.GaussianDiffusion(net, image_size=24, num_frames=24, channels=17, timesteps=200, loss_type='l1',
                                                  vqgan_ckpt=str(helper.AE), device=device).float().to(device)
        ck = torch.load(str(helper.WEIGHT), map_location='cpu', weights_only=False)
        self.diffusion.load_state_dict(ck['ema'], strict=True); del ck
        self.diffusion.eval().requires_grad_(False); self.vq = self.diffusion.vqgan
        self.emin, self.emax = self.vq.codebook.embeddings.min(), self.vq.codebook.embeddings.max()
        self.sampler = ddim.DDIMSampler(self.diffusion, schedule='cosine')
        if self.cpu_path:
            helper.buffers_on(self.sampler, device)
        self.helper, self.device, self.torch = helper, device, torch

    def sample(self, ctimg, tumor, name):
        torch, vq, device = self.torch, self.vq, self.device
        rec = {}
        cropct, cropmask, cropaff = self.helper.prepare_model_crop(ctimg, tumor)
        seed = int.from_bytes(hashlib.sha256(('synth_v2|' + name).encode()).digest()[:4], 'big')
        x = torch.from_numpy(np.clip((cropct + 175) / 425, 0, 1) * 2 - 1)[None, None].permute(0, 1, 4, 2, 3).to(device)
        m = torch.from_numpy(cropmask.astype(np.float32))[None, None].permute(0, 1, 4, 2, 3).to(device)
        with torch.inference_mode():
            zm = vq.encode(x * (1 - m), quantize=False, include_embeddings=True)
            ml = torch.nn.functional.interpolate(m, size=zm.shape[-3:], mode='nearest')
            if not bool(ml.any()):
                ml = (torch.nn.functional.adaptive_max_pool3d(m, zm.shape[-3:]) > 0).float()
                rec['latent_mask'] = 'maxpool_cover_for_small_lesion'
            back = torch.nn.functional.interpolate(ml, size=m.shape[-3:], mode='nearest')
            rec['latent_mask_dice'] = float(2 * (back * m).sum() / (back.sum() + m.sum()))
            cond = torch.cat([2 * (zm - self.emin) / (self.emax - self.emin) - 1, ml * 2 - 1], dim=1)
            if self.cpu_path:
                torch.manual_seed(seed)
            else:
                torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            noise = torch.randn((1, 8, 24, 24, 24), device=device)
            z, _ = self.sampler.sample(S=50, conditioning=cond, batch_size=1, shape=(8, 24, 24, 24), x_T=noise, eta=0.,
                                       verbose=False, log_every_t=1000)
            y = vq.decode((z + 1) / 2 * (self.emax - self.emin) + self.emin, quantize=True)
            cand = ((y[0, 0].permute(1, 2, 0) + 1) / 2 * 425 - 175).cpu().numpy().astype(np.float32)
        rec['seed'] = seed
        if self.cpu_path:
            rec['device'] = str(device)      # CPU render: same weights and seed, different random stream than CUDA
        return cand, cropaff, rec


def render_case(d, sampler, att, edges_override=None, interior='difftumor', field_params=None, interior_train=None,
                intrinsic_on='core', target='image', p5_cal=None):
    """interior: 'difftumor' (C6/C7 DiffTumor deviation; needs sampler), 'field' (fieldca.gen.interior_field; sampler unused) or
    'field_p5' (field + P5 grain, parameters from p5_cal = P5_CAL.json).
    intrinsic_on: 'core' (TRAIN operator, default) or 'whole_label' (renders before 2026-12-03); see compose_c7.
    target: 'image' (default; the slot's image_target, plan_c7.image_draw, when present) or 'intrinsic' (forward model only)."""
    from nibabel.processing import resample_from_to
    d = Path(d); rec = dict(case_dir=str(d), status='RENDER_FAILED')
    try:
        meta = json.loads((d / 'meta_v2.json').read_text()); slot = meta['slot']
        ctimg = nib.load(meta['host_ct']); ct = ctimg.get_fdata(dtype=np.float64)
        lab = np.asarray(nib.load(str(d / 'label_v2.nii.gz')).dataobj).astype(np.int16)
        lab0 = np.asarray(nib.load(meta['host_label']).dataobj).astype(np.int16)
        tumor = lab == P.TUMOUR; vessel = np.isin(lab, P.VASC_PROTECT)
        assert not (tumor & vessel).any()
        sp = tuple(float(x) for x in np.linalg.norm(ctimg.affine[:3, :3], axis=0))
        field_u, field_a = None, 0.0
        if interior in ('field', 'field_p5', 'factorized'):
            from fieldca.gen import interior_field as IF
            field_u, finfo = IF.density(tumor, sp, slot['att_class'], d.name, meta.get('seed_full'), field_params)
            native = np.full(ct.shape, np.nan)
        else:
            cand, cropaff, srec = sampler.sample(ctimg, tumor, d.name)
            rec['difftumor'] = srec
            np.savez_compressed(d / 'difftumor_candidate.npz', cand=cand.astype(np.float16), cropaff=cropaff)
            native = resample_from_to(nib.Nifti1Image(cand, cropaff), (ctimg.shape, ctimg.affine), order=1, cval=np.nan).get_fdata(dtype=np.float64)
        nar = np.zeros(ct.shape, bool)
        if (d / 'narrowed.npz').exists():
            zn = np.load(d / 'narrowed.npz'); nar.flat[zn['idx']] = True
            assert tumor[nar].all()
        ipm = np.zeros(ct.shape, bool)       # no-holes rule: absorbed lumen / non-tissue voxels, filled as tumour tissue
        if (d / 'inpaint.npz').exists():
            zi = np.load(d / 'inpaint.npz'); ipm.flat[zi['idx']] = True
            assert tumor[ipm].all()
        rec['inpaint_vox'] = int(ipm.sum())
        ph = meta['host_phase']; ph = 'Venous' if (ph == 'Delay' and att['rule']['delay_pooled_with_venous']) else ph
        assert ph == slot['phase'], 'host phase %s != slot phase %s' % (ph, slot['phase'])
        st = render_settings(slot['att_class'], att, ph)
        if edges_override is not None:                       # calibration grids only (fieldca.calib.fat_edge_cal)
            st['edges'] = edges_override; st['edge_source'] = 'OVERRIDE %s' % (edges_override,)
        if interior in ('field', 'field_p5', 'factorized'):
            from fieldca.gen import interior_field as IF
            it = interior_train if interior_train is not None else json.loads(_site.inp('interior_train').read_text())
            field_a, a_src = IF.a_target(it, slot['att_class'], ph)
            st['lams'] = (1.0,) if slot['att_class'] == 'cyst' else IF.LAMS_FIELD
            rec['interior'] = dict(model='field', a_HU=field_a, a_source=a_src, **finfo)
            p5, factor = None, None
            if interior == 'factorized':
                zt = np.argwhere(tumor)[:, 2]; kz = int(np.ceil(40 / sp[2]))
                fq, Hq, winfo = IF.wiener_gain(ct, lab0, sp, (max(int(zt.min()) - kz, 0), int(zt.max()) + kz + 1))
                rec['interior'].update(model='factorized', wiener=winfo)
                if fq is None: raise RuntimeError('factorized: no noise / pancreas spectrum %s' % winfo)
                factor = (fq, Hq); st['lams'] = (1.0,)
            if interior == 'field_p5':
                p5, p5_src = IF.p5_params(p5_cal, slot['att_class'], ph)
                st['lams'] = (1.0,)
                rec['interior'].update(model='field_p5', p5=dict(p5, source=p5_src))
        else:
            rec['interior'] = dict(model='difftumor')
        psf, psf_src = host_psf(ct.astype(np.float32), lab0, sp, att, ph)
        final, rec['calibration'], rec['qc'] = compose_c7(
            ct, lab, tumor, vessel, sp, native, slot.get('delta_target'), st['edges'], nar | ipm, st['sd_ratio_target'], st['lams'],
            core_target=slot.get('core_HU_target') if slot['att_class'] == 'cyst' else None, psf_sigma=psf,
            core_range=slot.get('intrinsic_core_HU_range'), field_u=field_u, field_a=field_a, intrinsic_on=intrinsic_on,
            image_target=slot.get('image_target') if target == 'image' else None,
            image_stat='HU_med' if slot['att_class'] == 'cyst' else 'delta', p5=p5 if interior == 'field_p5' else None,
            factor=factor if interior == 'factorized' else None)
        if (d / 'duct_dilated.npz').exists():
            # P7 (fieldca.gen.duct_obstruct): dilated lumen at the drawn TRAIN lumen HU through this scan's PSF; host noise kept;
            # tumour and protected vessel voxels unchanged
            DL = np.zeros(ct.shape, bool); DL.flat[np.load(d / 'duct_dilated.npz')['idx']] = True
            hu = float(meta['duct_obstruction']['lumen_HU'])
            zd = np.argwhere(DL); mm_ = np.ceil(10 / np.asarray(sp)).astype(int)
            lo_ = np.maximum(zd.min(0) - mm_, 0); hi_ = np.minimum(zd.max(0) + 1 + mm_, ct.shape)
            s_ = tuple(slice(int(a), int(b)) for a, b in zip(lo_, hi_))
            ps = float(psf) if psf else 1.0
            Dw = ndi.gaussian_filter(DL[s_].astype(float), [ps / x for x in sp])
            lp = ndi.gaussian_filter(final[s_], [1.0 / x for x in sp])
            lv = float(np.median(lp[DL[s_]]))
            upd = Dw * (hu - lv)
            upd[tumor[s_] | vessel[s_]] = 0.0
            final[s_] = final[s_] + upd
            rec['duct_render'] = dict(lumen_HU=hu, level_before=lv, psf_mm=ps, voxels=int(DL.sum()))
        final = np.rint(final)
        assert np.array_equal(final[vessel], np.rint(ct[vessel])), 'vessel changed'
        img = nib.Nifti1Image(final.astype(np.int16), ctimg.affine, ctimg.header.copy())
        img.set_data_dtype(np.int16); img.header.set_slope_inter(1.0, 0.0); nib.save(img, str(d / 'ct_v2.nii.gz'))
        h = hashlib.sha256(); h.update((d / 'ct_v2.nii.gz').read_bytes())
        rec.update(status='RENDERED', compose=COMPOSE, settings=dict(st, psf_source=psf_src), phase=ph, host_phase_metadata=meta.get('host_phase'),
                   ct_v2_sha256=h.hexdigest(), fat_inside_tumour_label=float((final[tumor] < -30).mean()),
                   tumour_HU_median=float(np.median(final[tumor])), narrowed_HU_median=float(np.median(final[nar])) if nar.any() else None)
    except Exception:
        rec['traceback'] = traceback.format_exc()
    (d / 'render_v2.json').write_text(json.dumps(rec, indent=1, default=float))
    return d.name, rec['status']
